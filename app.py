import os
import io
import json
import tempfile
import joblib
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from scipy.io import wavfile
import matplotlib.pyplot as plt
import streamlit as st

from src.data_generator import EMOTIONS
from src.eeg_pipeline import extract_eeg_features
from src.face_pipeline import load_face_video, extract_face_features
from src.audio_pipeline import load_wav, extract_audio_features
from src.fusion import late_fusion_predict, meta_fusion_predict

st.set_page_config(page_title="Multimodal Emotion Recognition", layout="wide")

GROUP_COLORS = {
    "1 Modality": "#4c78a8",
    "2 Modalities": "#f58518",
    "3 Modalities": "#54a24b",
}


@st.cache_resource
def load_artifacts():
    eeg_clf = joblib.load("models/eeg_model.joblib")
    face_clf = joblib.load("models/face_model.joblib")
    audio_clf = joblib.load("models/audio_model.joblib")
    meta_clf = joblib.load("models/fusion_meta.joblib") if os.path.exists("models/fusion_meta.joblib") else None
    with open("models/benchmark_metrics.json") as f:
        metrics = json.load(f)
    return eeg_clf, face_clf, audio_clf, meta_clf, metrics


def parse_eeg_csv(source) -> tuple[pd.DataFrame, np.ndarray]:
    """Read a numeric EEG CSV and normalize it to 4 channels for feature extraction."""
    df = pd.read_csv(source).select_dtypes(include=[np.number]).dropna()
    if df.empty:
        raise ValueError("Uploaded EEG CSV contains no numeric rows.")
    values = df.values
    if values.shape[1] < 4:
        pad = np.tile(values[:, -1:], (1, 4 - values.shape[1]))
        values = np.hstack([values, pad])
    elif values.shape[1] > 4:
        values = values[:, :4]
    cols = list(df.columns[:4]) if df.shape[1] >= 4 else ["AF3", "F7", "F8", "AF4"]
    return pd.DataFrame(values, columns=cols), values.T


def load_uploaded_face_media(uploaded_file) -> np.ndarray:
    """Load an uploaded video (.mp4/.avi/.mov) or image (.png/.jpg) as (T, H, W) grayscale frames."""
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext in {".mp4", ".avi", ".mov", ".mkv"}:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        try:
            return load_face_video(tmp_path, target_frames=16)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode uploaded facial image or video.")
    return np.repeat(img[np.newaxis, ...], 16, axis=0)


def sequence_to_gif_bytes(frames: np.ndarray, fps: float = 8.0) -> bytes:
    """Convert a (T, H, W) uint8 sequence into an in-memory looping GIF for browser playback."""
    pil_frames = [Image.fromarray(cv2.resize(f, (192, 192))) for f in frames]
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
    return buf.getvalue()


def apply_sensor_noise(
    eeg_arr: np.ndarray,
    face_seq: np.ndarray,
    audio_arr: np.ndarray,
    eeg_noise: float,
    face_noise: float,
    audio_noise: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply controlled sensor degradation to simulate noisy real-world capture."""
    rng = np.random.default_rng(7)
    if eeg_noise > 0:
        eeg_arr = eeg_arr + rng.normal(0, eeg_noise * 1.15, size=eeg_arr.shape)
    if face_noise > 0:
        k = 3 if face_noise <= 1.2 else 5
        noisy_frames = []
        for f in face_seq:
            blurred = cv2.GaussianBlur(f, (k, k), 0)
            noisy = np.clip(
                blurred.astype(np.float32) + rng.normal(0, face_noise * 8.5, size=f.shape),
                0, 255,
            ).astype(np.uint8)
            noisy_frames.append(noisy)
        face_seq = np.stack(noisy_frames, axis=0)
    if audio_noise > 0:
        audio_arr = audio_arr + rng.normal(0, audio_noise * 0.012, size=audio_arr.shape).astype(np.float32)
    return eeg_arr, face_seq, audio_arr


def plot_combination_chart(labels, values, groups, annotations, title, xlabel):
    colors = [GROUP_COLORS.get(g, "#4c78a8") for g in groups]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 152)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, ann in zip(bars, annotations):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            ann,
            va="center",
            fontsize=8.3,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=group)
        for group, color in GROUP_COLORS.items()
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)
    plt.tight_layout()
    return fig


st.title("Multimodal Emotion Recognition System")
st.caption("Synchronized 2-Second EEG, Continuous Facial Expression Video, and Speech Acoustics")

if not os.path.exists("models/benchmark_metrics.json"):
    st.error("Models not found. Run `python train.py` first to generate sample data and train classifiers.")
    st.stop()

eeg_clf, face_clf, audio_clf, meta_clf, metrics = load_artifacts()

# Sidebar controls
st.sidebar.header("1. Sample or Custom Data")
selected_case = st.sidebar.selectbox("Held-Out Demo Subject", EMOTIONS)

uploaded_eeg = st.sidebar.file_uploader("Upload Custom EEG (.csv)", type=["csv"])
uploaded_face = st.sidebar.file_uploader(
    "Upload Continuous Face Video (.mp4, .avi) or Frame (.png, .jpg)",
    type=["mp4", "avi", "mov", "png", "jpg", "jpeg"],
)
uploaded_audio = st.sidebar.file_uploader("Upload Custom Speech (.wav)", type=["wav"])

st.sidebar.header("2. Sensor Noise Experiment")
eeg_noise_lvl = st.sidebar.slider("EEG Electrode Noise", 0.0, 2.0, 0.0, 0.2)
face_noise_lvl = st.sidebar.slider("Video Blur / Camera Noise", 0.0, 2.0, 0.0, 0.2)
audio_noise_lvl = st.sidebar.slider("Speech Background Noise", 0.0, 2.0, 0.0, 0.2)

st.sidebar.header("3. Fusion Engine")
fusion_mode = st.sidebar.radio(
    "3-Modality Decision Rule",
    ["Learned Meta-Fusion (Stacking)", "Manual Weighted Voting"],
)
w_eeg = st.sidebar.slider("EEG Weight", 0.0, 1.0, 0.30, 0.05)
w_face = st.sidebar.slider("Facial Weight", 0.0, 1.0, 0.40, 0.05)
w_audio = st.sidebar.slider("Speech Weight", 0.0, 1.0, 0.30, 0.05)

case_dir = os.path.join("data", "demo_cases", selected_case.lower())
default_eeg_path = os.path.join(case_dir, "eeg_signal.csv")
default_video_path = os.path.join(case_dir, "face_video.mp4")
default_audio_path = os.path.join(case_dir, "voice_clip.wav")

# Load EEG
try:
    if uploaded_eeg is not None:
        df_eeg, eeg_array = parse_eeg_csv(uploaded_eeg)
        eeg_source_label = f"Custom: {uploaded_eeg.name}"
    else:
        df_eeg, eeg_array = parse_eeg_csv(default_eeg_path)
        eeg_source_label = f"Unseen test sample: {selected_case}"
except Exception as exc:
    st.error(f"EEG input error: {exc}")
    st.stop()

# Load continuous facial expression sequence
try:
    if uploaded_face is not None:
        face_seq = load_uploaded_face_media(uploaded_face)
        face_source_label = f"Custom: {uploaded_face.name}"
    else:
        face_seq = load_face_video(default_video_path, target_frames=16)
        face_source_label = f"Unseen test video: {selected_case}"
except Exception as exc:
    st.error(f"Facial input error: {exc}")
    st.stop()

# Load Speech Audio
try:
    if uploaded_audio is not None:
        audio_bytes = uploaded_audio.getvalue()
        uploaded_audio.seek(0)
        audio_wave, sr = load_wav(uploaded_audio)
        audio_player_input = audio_bytes
        audio_source_label = f"Custom: {uploaded_audio.name}"
    else:
        audio_wave, sr = load_wav(default_audio_path)
        audio_player_input = default_audio_path
        audio_source_label = f"Unseen test clip: {selected_case}"
except Exception as exc:
    st.error(f"Audio input error: {exc}")
    st.stop()

# Apply optional live noise perturbation
eeg_array_eval, face_seq_eval, audio_wave_eval = apply_sensor_noise(
    eeg_array, face_seq, audio_wave, eeg_noise_lvl, face_noise_lvl, audio_noise_lvl
)
df_eeg_eval = pd.DataFrame(eeg_array_eval.T, columns=df_eeg.columns)

# Display the 3 continuous input streams
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. Brainwaves (EEG)")
    st.line_chart(df_eeg_eval.iloc[:256], height=200)
    st.caption(f"{eeg_source_label} | 4 channels @ 128 Hz")

with col2:
    st.subheader("2. Continuous Facial Stream")
    gif_bytes = sequence_to_gif_bytes(face_seq_eval, fps=8.0)
    st.image(gif_bytes, width=200, caption=f"{face_source_label} ({len(face_seq_eval)} frames)")
    key_idx = np.linspace(0, len(face_seq_eval) - 1, 5, dtype=int)
    strip = np.hstack([cv2.resize(face_seq_eval[i], (48, 48)) for i in key_idx])
    st.image(strip, caption="Keyframes (0.0s -> 2.0s)", width="stretch")

with col3:
    st.subheader("3. Speech Audio")
    if audio_noise_lvl == 0:
        st.audio(audio_player_input, format="audio/wav")
    else:
        buf_wav = io.BytesIO()
        wavfile.write(buf_wav, sr, np.int16(np.clip(audio_wave_eval, -1.0, 1.0) * 32767))
        st.audio(buf_wav.getvalue(), format="audio/wav")
    fig_w, ax_w = plt.subplots(figsize=(4, 1.8))
    ax_w.plot(np.linspace(0, len(audio_wave_eval) / sr, len(audio_wave_eval)), audio_wave_eval, linewidth=0.6, color="#2b5c8f")
    ax_w.set_xlabel("Time (s)", fontsize=8)
    ax_w.set_ylabel("Amp", fontsize=8)
    ax_w.tick_params(labelsize=7)
    plt.tight_layout()
    st.pyplot(fig_w)
    plt.close(fig_w)
    st.caption(f"{audio_source_label} | {sr} Hz")

# Run inference across 1, 2, and 3 modality combinations
p_eeg = eeg_clf.predict_proba([extract_eeg_features(eeg_array_eval)])[0]
p_face = face_clf.predict_proba([extract_face_features(face_seq_eval)])[0]
p_audio = audio_clf.predict_proba([extract_audio_features(audio_wave_eval, sr)])[0]

p_eeg_face = late_fusion_predict(p_eeg, p_face, p_audio, weights=(w_eeg, w_face, 0.0))
p_eeg_audio = late_fusion_predict(p_eeg, p_face, p_audio, weights=(w_eeg, 0.0, w_audio))
p_face_audio = late_fusion_predict(p_eeg, p_face, p_audio, weights=(0.0, w_face, w_audio))
p_weighted = late_fusion_predict(p_eeg, p_face, p_audio, weights=(w_eeg, w_face, w_audio))
p_meta = meta_fusion_predict(meta_clf, p_eeg, p_face, p_audio) if meta_clf is not None else p_weighted

p_active = p_meta if fusion_mode.startswith("Learned") else p_weighted

combos = [
    ("1 Modality", "EEG Only", p_eeg),
    ("1 Modality", "Face Video Only", p_face),
    ("1 Modality", "Speech Only", p_audio),
    ("2 Modalities", "EEG + Face", p_eeg_face),
    ("2 Modalities", "EEG + Speech", p_eeg_audio),
    ("2 Modalities", "Face + Speech", p_face_audio),
    ("3 Modalities", "Weighted Fusion", p_weighted),
]
if meta_clf is not None:
    combos.append(("3 Modalities", "Meta-Fusion (Stacking)", p_meta))

combo_rows = []
for group, name, probs in combos:
    pred = EMOTIONS[int(np.argmax(probs))]
    conf = float(np.max(probs)) * 100.0
    combo_rows.append({
        "Modalities": group,
        "Combination": name,
        "Prediction": pred,
        "Confidence (%)": round(conf, 1),
    })

combo_df = pd.DataFrame(combo_rows)
pred_emotion = EMOTIONS[int(np.argmax(p_active))]
confidence = float(np.max(p_active)) * 100.0

st.divider()
st.subheader("Live Confidence Comparison: 1 vs. 2 vs. 3 Modalities")

res_col1, res_col2 = st.columns([1.4, 1.0])

with res_col1:
    fig_combo = plot_combination_chart(
        labels=combo_df["Combination"].tolist(),
        values=combo_df["Confidence (%)"].tolist(),
        groups=combo_df["Modalities"].tolist(),
        annotations=[f"{row['Prediction']} ({row['Confidence (%)']:.1f}%)" for row in combo_rows],
        title="Confidence by Number of Modalities Used (Current Sample)",
        xlabel="Prediction Confidence (%)",
    )
    st.pyplot(fig_combo)
    plt.close(fig_combo)

with res_col2:
    st.metric(label=f"Final 3-Modality Prediction ({fusion_mode.split(' ')[0]})", value=pred_emotion, delta=f"{confidence:.1f}% Confidence")
    st.dataframe(combo_df, hide_index=True, width="stretch")

st.subheader("Per-Emotion Probability Breakdown")
prob_df = pd.DataFrame({
    "EEG": p_eeg,
    "Facial Video": p_face,
    "Speech": p_audio,
    "All 3 Combined": p_active,
}, index=EMOTIONS)
st.bar_chart(prob_df)

st.divider()
dataset_info = metrics.get("dataset", {})
if dataset_info:
    st.subheader(
        f"Validation Benchmark: 1 vs. 2 vs. 3 Modalities "
        f"({dataset_info.get('total_trials', 0)} Trials, {dataset_info.get('cv_folds', 5)}-Fold CV)"
    )
else:
    st.subheader("Validation Benchmark: 1 vs. 2 vs. 3 Modalities Accuracy")
bench_col1, bench_col2 = st.columns([1.3, 1.0])

with bench_col1:
    combo_bench = metrics.get("combination_benchmark")
    if combo_bench:
        annotations = [
            (
                f"{item['accuracy']:.2f}% (CV {item['cv_mean']:.1f}±{item['cv_std']:.1f}%)"
                if "cv_mean" in item
                else f"{item['accuracy']:.2f}%"
            )
            for item in combo_bench
        ]
        fig_bench = plot_combination_chart(
            labels=[item["label"] for item in combo_bench],
            values=[item["accuracy"] for item in combo_bench],
            groups=[item["group"] for item in combo_bench],
            annotations=annotations,
            title="Held-Out Test Accuracy & 5-Fold CV (1 vs. 2 vs. 3 Modalities)",
            xlabel="Accuracy (%)",
        )
        st.pyplot(fig_bench)
        plt.close(fig_bench)

with bench_col2:
    cm = np.array(metrics["confusion_matrix"])
    fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.6))
    ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks(range(len(EMOTIONS)))
    ax_cm.set_yticks(range(len(EMOTIONS)))
    ax_cm.set_xticklabels(EMOTIONS, rotation=35, ha="right", fontsize=8)
    ax_cm.set_yticklabels(EMOTIONS, fontsize=8)
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    ax_cm.set_title("All 3 Combined Confusion Matrix", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

stress_tests = metrics.get("stress_tests")
if stress_tests:
    st.divider()
    st.subheader("Sensor Dropout Stress Tests & Inference Latency")
    s_col1, s_col2 = st.columns([1.4, 1.0])
    with s_col1:
        stress_df = pd.DataFrame(stress_tests)
        fig_st, ax_st = plt.subplots(figsize=(7.2, 3.0))
        x = np.arange(len(stress_df))
        width = 0.25
        ax_st.bar(x - width, stress_df["failed_unimodal_acc"], width, label="Failed Sensor Only", color="#e45756")
        ax_st.bar(x, stress_df["weighted_fusion_acc"], width, label="Weighted Fusion (All 3)", color="#f58518")
        ax_st.bar(x + width, stress_df["meta_fusion_acc"], width, label="Meta-Fusion (All 3)", color="#54a24b")
        ax_st.set_xticks(x)
        ax_st.set_xticklabels(stress_df["scenario"], fontsize=9)
        ax_st.set_ylim(0, 108)
        ax_st.set_ylabel("Accuracy (%)", fontsize=9)
        n_test = metrics.get("dataset", {}).get("test_trials", 600)
        ax_st.set_title(f"Accuracy Under Complete Single-Sensor Dropout ({n_test} Held-Out Trials)", fontsize=10, fontweight="bold")
        ax_st.grid(axis="y", linestyle="--", alpha=0.35)
        ax_st.legend(fontsize=8, loc="upper right")
        for idx_b, row in stress_df.iterrows():
            ax_st.text(idx_b - width, row["failed_unimodal_acc"] + 1.8, f"{row['failed_unimodal_acc']:.1f}%", ha="center", fontsize=7.5)
            ax_st.text(idx_b, row["weighted_fusion_acc"] + 1.8, f"{row['weighted_fusion_acc']:.1f}%", ha="center", fontsize=7.5)
            ax_st.text(idx_b + width, row["meta_fusion_acc"] + 1.8, f"{row['meta_fusion_acc']:.1f}%", ha="center", fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig_st)
        plt.close(fig_st)
    with s_col2:
        latency_ms = metrics.get("latency_ms_per_sample", 0.0)
        st.metric("End-to-End Latency", f"{latency_ms:.1f} ms", "per 2-second multimodal window")
        st.dataframe(
            stress_df.rename(columns={
                "scenario": "Dropout Scenario",
                "failed_unimodal_acc": "Failed Sensor (%)",
                "weighted_fusion_acc": "Weighted Fusion (%)",
                "meta_fusion_acc": "Meta-Fusion (%)",
            }),
            hide_index=True,
            width="stretch",
        )
