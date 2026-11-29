import os
import time
import json
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_generator import build_dataset_and_demos, EMOTIONS
from src.eeg_pipeline import extract_eeg_features, build_eeg_model
from src.face_pipeline import extract_face_features, build_face_model
from src.audio_pipeline import extract_audio_features, build_audio_model
from src.fusion import late_fusion_predict, build_meta_fusion_model, meta_fusion_predict


def fit_meta_oof(X_e, X_f, X_a, y, skf_folds: int = 5):
    """Fit a stacking meta-classifier on leakage-free out-of-fold modality probabilities."""
    oof_e = cross_val_predict(build_eeg_model(), X_e, y, cv=skf_folds, method="predict_proba", n_jobs=-1)
    oof_f = cross_val_predict(build_face_model(), X_f, y, cv=skf_folds, method="predict_proba", n_jobs=-1)
    oof_a = cross_val_predict(build_audio_model(), X_a, y, cv=skf_folds, method="predict_proba", n_jobs=-1)
    meta_clf = build_meta_fusion_model().fit(np.hstack([oof_e, oof_f, oof_a]), y)
    return meta_clf


def evaluate_combinations(p_eeg, p_face, p_audio, y_true, meta_clf=None):
    """Evaluate 1-, 2-, and 3-modality predictions from probability matrices."""
    p_eeg_face = late_fusion_predict(p_eeg, p_face, p_audio, weights=(0.45, 0.55, 0.0))
    p_eeg_audio = late_fusion_predict(p_eeg, p_face, p_audio, weights=(0.50, 0.0, 0.50))
    p_face_audio = late_fusion_predict(p_eeg, p_face, p_audio, weights=(0.0, 0.55, 0.45))
    p_weighted = late_fusion_predict(p_eeg, p_face, p_audio, weights=(0.30, 0.40, 0.30))

    specs = [
        ("1 Modality", "EEG Only (RF)", p_eeg),
        ("1 Modality", "Facial Only (MLP)", p_face),
        ("1 Modality", "Speech Only (GB)", p_audio),
        ("2 Modalities", "EEG + Facial", p_eeg_face),
        ("2 Modalities", "EEG + Speech", p_eeg_audio),
        ("2 Modalities", "Facial + Speech", p_face_audio),
        ("3 Modalities", "Weighted Fusion", p_weighted),
    ]
    if meta_clf is not None:
        p_meta = meta_fusion_predict(meta_clf, p_eeg, p_face, p_audio)
        specs.append(("3 Modalities", "Meta-Fusion (Stacking)", p_meta))

    results = {}
    for group, label, probs in specs:
        results[label] = {
            "group": group,
            "accuracy": accuracy_score(y_true, np.argmax(probs, axis=1)) * 100.0,
            "probs": probs,
        }
    return results


def run_dropout_stress_tests(eeg_raw_test, face_raw_test, audio_raw_test, p_eeg, p_face, p_audio, y_test, eeg_clf, face_clf, audio_clf, meta_clf):
    """Measure robustness when one entire sensor drops out (blackout/mute/disconnect)."""
    rng = np.random.default_rng(123)

    # 1. EEG disconnected (pure flatline noise)
    eeg_dead = np.array([rng.normal(0, 0.2, size=x.shape) for x in eeg_raw_test])
    p_eeg_dead = eeg_clf.predict_proba(np.array([extract_eeg_features(x) for x in eeg_dead]))

    # 2. Camera occluded / blacked out
    face_dead = np.array([rng.integers(0, 15, size=x.shape, dtype=np.uint8) for x in face_raw_test])
    p_face_dead = face_clf.predict_proba(np.array([extract_face_features(x) for x in face_dead]))

    # 3. Microphone muted / pure static
    audio_dead = np.array([rng.normal(0, 0.005, size=x.shape).astype(np.float32) for x in audio_raw_test])
    p_audio_dead = audio_clf.predict_proba(np.array([extract_audio_features(x) for x in audio_dead]))

    scenarios = [
        ("EEG Disconnected", p_eeg_dead, p_face, p_audio, p_eeg_dead),
        ("Camera Blackout", p_eeg, p_face_dead, p_audio, p_face_dead),
        ("Mic Muted", p_eeg, p_face, p_audio_dead, p_audio_dead),
    ]
    stress_results = []
    for name, pe, pf, pa, p_failed_only in scenarios:
        p_weighted = late_fusion_predict(pe, pf, pa, weights=(0.30, 0.40, 0.30))
        p_meta = meta_fusion_predict(meta_clf, pe, pf, pa)
        stress_results.append({
            "scenario": name,
            "failed_unimodal_acc": round(accuracy_score(y_test, np.argmax(p_failed_only, axis=1)) * 100.0, 2),
            "weighted_fusion_acc": round(accuracy_score(y_test, np.argmax(p_weighted, axis=1)) * 100.0, 2),
            "meta_fusion_acc": round(accuracy_score(y_test, np.argmax(p_meta, axis=1)) * 100.0, 2),
        })
    return stress_results


def benchmark_latency(eeg_raw_test, face_raw_test, audio_raw_test, eeg_clf, face_clf, audio_clf, meta_clf, n_samples: int = 30):
    """Measure average per-sample end-to-end inference time (feature extraction + classification)."""
    t0 = time.perf_counter()
    for i in range(n_samples):
        pe = eeg_clf.predict_proba([extract_eeg_features(eeg_raw_test[i])])[0]
        pf = face_clf.predict_proba([extract_face_features(face_raw_test[i])])[0]
        pa = audio_clf.predict_proba([extract_audio_features(audio_raw_test[i])])[0]
        _ = meta_fusion_predict(meta_clf, pe, pf, pa)
    elapsed_ms = ((time.perf_counter() - t0) / n_samples) * 1000.0
    return round(elapsed_ms, 2)


def main():
    os.makedirs("models", exist_ok=True)
    samples_per_class = 400  # 2,400 synchronized multimodal trials total
    print(f"1. Generating {samples_per_class * len(EMOTIONS)} multimodal trials and unseen demo cases...")
    eeg_raw, face_raw, audio_raw, y = build_dataset_and_demos(samples_per_class=samples_per_class)

    print("2. Extracting modality-specific features...")
    X_eeg = np.array([extract_eeg_features(x) for x in eeg_raw])
    X_face = np.array([extract_face_features(x) for x in face_raw])
    X_audio = np.array([extract_audio_features(x) for x in audio_raw])

    print("3. Running 5-fold stratified cross-validation (with out-of-fold stacking)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    for fold, (tr, va) in enumerate(skf.split(X_eeg, y), start=1):
        m_eeg = build_eeg_model().fit(X_eeg[tr], y[tr])
        m_face = build_face_model().fit(X_face[tr], y[tr])
        m_audio = build_audio_model().fit(X_audio[tr], y[tr])
        m_meta = fit_meta_oof(X_eeg[tr], X_face[tr], X_audio[tr], y[tr], skf_folds=3)

        fold_res = evaluate_combinations(
            m_eeg.predict_proba(X_eeg[va]),
            m_face.predict_proba(X_face[va]),
            m_audio.predict_proba(X_audio[va]),
            y[va],
            meta_clf=m_meta,
        )
        for label, info in fold_res.items():
            cv_scores.setdefault(label, []).append(info["accuracy"])
        print(f"   Fold {fold}/5 complete -> Meta-Fusion: {fold_res['Meta-Fusion (Stacking)']['accuracy']:.2f}%")

    print("4. Training final models on 75% split (2,250 trials) and evaluating on 25% held-out test set (750 trials)...")
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.25, stratify=y, random_state=42)

    eeg_clf = build_eeg_model().fit(X_eeg[train_idx], y[train_idx])
    face_clf = build_face_model().fit(X_face[train_idx], y[train_idx])
    audio_clf = build_audio_model().fit(X_audio[train_idx], y[train_idx])
    meta_clf = fit_meta_oof(X_eeg[train_idx], X_face[train_idx], X_audio[train_idx], y[train_idx], skf_folds=5)

    p_eeg = eeg_clf.predict_proba(X_eeg[test_idx])
    p_face = face_clf.predict_proba(X_face[test_idx])
    p_audio = audio_clf.predict_proba(X_audio[test_idx])

    y_test = y[test_idx]
    test_res = evaluate_combinations(p_eeg, p_face, p_audio, y_test, meta_clf=meta_clf)
    p_best = test_res["Meta-Fusion (Stacking)"]["probs"]

    print("5. Running sensor dropout stress tests and latency benchmark...")
    stress_tests = run_dropout_stress_tests(
        eeg_raw[test_idx], face_raw[test_idx], audio_raw[test_idx],
        p_eeg, p_face, p_audio, y_test,
        eeg_clf, face_clf, audio_clf, meta_clf,
    )
    latency_ms = benchmark_latency(
        eeg_raw[test_idx], face_raw[test_idx], audio_raw[test_idx],
        eeg_clf, face_clf, audio_clf, meta_clf,
    )

    combination_benchmark = []
    for label, info in test_res.items():
        cv_mean = float(np.mean(cv_scores[label]))
        cv_std = float(np.std(cv_scores[label]))
        combination_benchmark.append({
            "group": info["group"],
            "label": label,
            "accuracy": round(info["accuracy"], 2),
            "cv_mean": round(cv_mean, 2),
            "cv_std": round(cv_std, 2),
        })

    metrics = {
        **{item["label"]: item["accuracy"] for item in combination_benchmark},
        "dataset": {
            "total_trials": int(len(y)),
            "train_trials": int(len(train_idx)),
            "test_trials": int(len(test_idx)),
            "cv_folds": 5,
        },
        "combination_benchmark": combination_benchmark,
        "stress_tests": stress_tests,
        "latency_ms_per_sample": latency_ms,
        "confusion_matrix": confusion_matrix(y_test, np.argmax(p_best, axis=1)).tolist(),
        "emotions": EMOTIONS,
    }

    joblib.dump(eeg_clf, "models/eeg_model.joblib")
    joblib.dump(face_clf, "models/face_model.joblib")
    joblib.dump(audio_clf, "models/audio_model.joblib")
    joblib.dump(meta_clf, "models/fusion_meta.joblib")
    with open("models/benchmark_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- Validation Benchmark (750 Held-Out Trials | 5-Fold CV Mean ± Std) ---")
    for item in combination_benchmark:
        print(
            f"[{item['group']}] {item['label']:22s}: "
            f"Test={item['accuracy']:6.2f}% | 5-Fold CV={item['cv_mean']:6.2f}% ± {item['cv_std']:.2f}%"
        )

    print("\n--- Sensor Dropout Stress Tests (750 Held-Out Trials) ---")
    for row in stress_tests:
        print(
            f"{row['scenario']:18s} -> Failed Sensor Only: {row['failed_unimodal_acc']:5.2f}% | "
            f"Weighted Fusion: {row['weighted_fusion_acc']:5.2f}% | Meta-Fusion: {row['meta_fusion_acc']:5.2f}%"
        )
    print(f"\nAvg End-to-End Inference Latency: {latency_ms} ms / 2s multimodal window")

    print("\nClassification Report (Meta-Fusion on 750 Held-Out Trials):")
    print(classification_report(y_test, np.argmax(p_best, axis=1), target_names=EMOTIONS))


if __name__ == "__main__":
    main()
