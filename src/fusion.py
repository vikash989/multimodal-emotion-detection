import numpy as np
from sklearn.linear_model import LogisticRegression


def late_fusion_predict(
    eeg_probs: np.ndarray,
    face_probs: np.ndarray,
    audio_probs: np.ndarray,
    weights: tuple[float, float, float] = (0.30, 0.40, 0.30)
) -> np.ndarray:
    """Combine modality probability vectors via normalized weighted soft voting."""
    w_eeg, w_face, w_audio = weights
    total_w = w_eeg + w_face + w_audio
    if total_w <= 0:
        return (eeg_probs + face_probs + audio_probs) / 3.0
    fused = (w_eeg * eeg_probs + w_face * face_probs + w_audio * audio_probs) / total_w
    return fused


def build_meta_fusion_model():
    """Create a stacking classifier that learns class-specific modality reliability."""
    return LogisticRegression(C=1.5, max_iter=1000, random_state=42)


def meta_fusion_predict(
    meta_clf,
    eeg_probs: np.ndarray,
    face_probs: np.ndarray,
    audio_probs: np.ndarray,
) -> np.ndarray:
    """Predict fused class probabilities using a trained stacking meta-classifier."""
    is_1d = eeg_probs.ndim == 1
    e = eeg_probs[np.newaxis, :] if is_1d else eeg_probs
    f = face_probs[np.newaxis, :] if is_1d else face_probs
    a = audio_probs[np.newaxis, :] if is_1d else audio_probs
    stacked = np.hstack([e, f, a])
    probs = meta_clf.predict_proba(stacked)
    return probs[0] if is_1d else probs
