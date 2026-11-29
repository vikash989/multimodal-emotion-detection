import os
import wave
import numpy as np
import pandas as pd
import cv2

EMOTIONS = ["Happy", "Sad", "Angry", "Fear", "Relaxed", "Neutral"]

# Emotion profiles grounded in Russell (1980), Davidson / Harmon-Jones FAA, Ekman FACS, and Juslin & Laukka (2003):
# - EEG: Alpha is inversely related to cortical activation; Happy & Angry both trigger left-frontal approach
#   (positive AF4 - AF3 alpha asymmetry) + high Beta, whereas Fear & Sad trigger right-frontal withdrawal.
# - Face: Clearly separates Smile (Happy) and Brow Action Units (Angry vs Fear), while Relaxed/Neutral overlap.
# - Speech: High-arousal (Happy/Angry/Fear) share elevated F0 and fast tempo; low-arousal (Sad/Relaxed) share lower F0.
EMOTION_PROFILES = {
    "Happy":   {"alpha": 0.85, "beta": 1.65, "theta": 0.70, "delta": 0.50, "asym":  0.15, "f0": 210, "rate": 5.8, "smile":  1.00, "brow":  0.20},
    "Sad":     {"alpha": 0.75, "beta": 0.55, "theta": 1.45, "delta": 1.35, "asym": -0.12, "f0": 138, "rate": 2.4, "smile": -0.50, "brow": -0.35},
    "Angry":   {"alpha": 0.75, "beta": 1.80, "theta": 0.80, "delta": 0.55, "asym":  0.10, "f0": 225, "rate": 6.8, "smile": -0.65, "brow": -1.00},
    "Fear":    {"alpha": 0.75, "beta": 1.75, "theta": 0.85, "delta": 0.55, "asym": -0.15, "f0": 238, "rate": 6.3, "smile": -0.25, "brow":  0.95},
    "Relaxed": {"alpha": 1.95, "beta": 0.50, "theta": 1.00, "delta": 0.75, "asym":  0.05, "f0": 150, "rate": 3.1, "smile":  0.06, "brow":  0.02},
    "Neutral": {"alpha": 1.10, "beta": 0.95, "theta": 1.00, "delta": 0.95, "asym":  0.00, "f0": 168, "rate": 4.0, "smile":  0.00, "brow":  0.00},
}


def synthesize_eeg_sample(emotion: str, fs: int = 128, duration: float = 2.0, rng=None) -> np.ndarray:
    """Simulate 4-channel EEG (AF3, F7, F8, AF4) with realistic trial-to-trial band overlap."""
    if rng is None:
        rng = np.random.default_rng()
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    p = EMOTION_PROFILES[emotion]

    # Trial-level physiological variability (creates realistic ambiguity within high-arousal states)
    trial_delta = p["delta"] * np.clip(rng.normal(1.0, 0.26), 0.35, 1.8)
    trial_theta = p["theta"] * np.clip(rng.normal(1.0, 0.26), 0.35, 1.8)
    trial_alpha = p["alpha"] * np.clip(rng.normal(1.0, 0.28), 0.35, 1.8)
    trial_beta  = p["beta"]  * np.clip(rng.normal(1.0, 0.28), 0.35, 1.8)

    channels = []
    for ch in range(4):
        ch_jitter = rng.normal(1.0, 0.14)
        # Subtle frontal alpha asymmetry between left (AF3/F7) and right (F8/AF4)
        asym_shift = (-p["asym"] if ch < 2 else p["asym"]) * rng.normal(1.0, 0.3)
        delta = trial_delta * ch_jitter * np.sin(2 * np.pi * rng.uniform(1.5, 3.5) * t + rng.uniform(0, 6.28))
        theta = trial_theta * ch_jitter * np.sin(2 * np.pi * rng.uniform(4.5, 7.5) * t + rng.uniform(0, 6.28))
        alpha = max(0.1, trial_alpha + asym_shift) * ch_jitter * np.sin(2 * np.pi * rng.uniform(8.5, 12.5) * t + rng.uniform(0, 6.28))
        beta  = trial_beta  * ch_jitter * np.sin(2 * np.pi * rng.uniform(14.0, 28.0) * t + rng.uniform(0, 6.28))
        noise = rng.normal(0, 0.65, size=t.shape)
        channels.append(delta + theta + alpha + beta + noise)

    return np.vstack(channels)  # shape: (4, 256)


def synthesize_face_sequence(emotion: str, n_frames: int = 16, size: int = 96, rng=None) -> np.ndarray:
    """Render a continuous 2-second grayscale facial expression video (T, H, W) with subject variability."""
    if rng is None:
        rng = np.random.default_rng()
    p = EMOTION_PROFILES[emotion]
    cx, cy = size // 2, size // 2

    base_jx = float(rng.integers(-4, 5))
    base_jy = float(rng.integers(-4, 5))
    phase = float(rng.uniform(0, 2 * np.pi))
    blink_frame = int(rng.integers(3, max(4, n_frames - 2)))

    # Subject-level resting morphology & expressiveness (causes Relaxed/Neutral/mild-Sad overlap
    # while keeping overt expressions like Happy smiles distinct)
    expr_scale = float(rng.uniform(0.55, 1.25))
    smile_subj = p["smile"] + float(rng.normal(0.0, 0.22))
    brow_subj = p["brow"] + float(rng.normal(0.0, 0.20))
    eye_subj_offset = float(rng.normal(0.0, 0.65))
    bg_tone = int(rng.integers(185, 230))
    face_tone = int(rng.integers(152, 192))
    apply_soft_focus = rng.random() < 0.35
    frames = []

    for i in range(n_frames):
        progress = i / max(1, n_frames - 1)
        expr_level = 0.25 + 0.75 * np.sin(np.pi * min(1.0, progress * 1.15) * 0.5)
        micro_osc = 0.10 * np.sin(2 * np.pi * 1.5 * progress + phase)
        dyn = np.clip((expr_level + micro_osc) * expr_scale, 0.15, 1.30)

        jitter_x = int(round(base_jx + 1.8 * np.sin(2 * np.pi * progress + phase)))
        jitter_y = int(round(base_jy + 1.2 * np.cos(2 * np.pi * progress + phase)))

        img = np.full((size, size), bg_tone, dtype=np.uint8)

        # Face contour
        cv2.ellipse(img, (cx + jitter_x, cy + jitter_y), (32, 40), 0, 0, 360, face_tone, -1)
        cv2.ellipse(img, (cx + jitter_x, cy + jitter_y), (32, 40), 0, 0, 360, 90, 2)

        # Eyes with natural blink and emotion-specific widening
        base_eye = (4.6 if emotion in ["Fear", "Happy"] else (2.5 if emotion in ["Sad", "Relaxed"] else 2.8)) + eye_subj_offset
        if i == blink_frame:
            eye_open = 1
        else:
            eye_open = max(1, int(round(base_eye * (0.85 + 0.20 * dyn))))

        for dx in (-12, 12):
            ex, ey = cx + dx + jitter_x, cy - 10 + jitter_y
            cv2.ellipse(img, (ex, ey), (6, eye_open), 0, 0, 360, 40, -1)
            brow_offset = int(round(-brow_subj * 4 * dyn))
            cv2.line(img, (ex - 6, ey - 7 + brow_offset), (ex + 6, ey - 7 - brow_offset), 30, 2)

        # Continuous mouth curvature
        mouth_y = cy + 16 + jitter_y
        curve = int(round(smile_subj * 8 * dyn))
        pts = np.array([
            [cx - 13 + jitter_x, mouth_y - curve // 2],
            [cx + jitter_x, mouth_y + curve],
            [cx + 13 + jitter_x, mouth_y - curve // 2],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=False, color=35, thickness=2)

        if apply_soft_focus:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        noise = rng.normal(0, 8.5, size=img.shape)
        frame = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        frames.append(frame)

    return np.stack(frames, axis=0)


def synthesize_audio_wave(emotion: str, sr: int = 16000, duration: float = 2.0, rng=None) -> np.ndarray:
    """Synthesize speech-like waveform with realistic speaker pitch and rate variability."""
    if rng is None:
        rng = np.random.default_rng()
    p = EMOTION_PROFILES[emotion]
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Speaker baseline differences create realistic overlap (e.g. Happy vs Fear vs Angry)
    f0 = p["f0"] * rng.uniform(0.82, 1.18)
    rate = p["rate"] * rng.uniform(0.84, 1.16)
    pitch_contour = f0 * (1.0 + 0.14 * np.sin(2 * np.pi * rate * 0.5 * t))
    phase = 2 * np.pi * np.cumsum(pitch_contour) / sr

    glottal = (
        0.60 * np.sin(phase)
        + 0.28 * np.sin(2 * phase)
        + 0.12 * np.sin(3 * phase)
    )
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * rate * t))
    signal = glottal * envelope + rng.normal(0, 0.08, size=t.shape)
    signal = signal / (np.max(np.abs(signal)) + 1e-6) * 0.85
    return signal.astype(np.float32)


def save_wav(filepath: str, audio: np.ndarray, sr: int = 16000):
    pcm = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    with wave.open(filepath, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def save_face_video(filepath: str, frames: np.ndarray, fps: float = 8.0):
    """Write a (T, H, W) grayscale frame sequence to an MP4 video."""
    h, w = frames.shape[1], frames.shape[2]
    writer = cv2.VideoWriter(filepath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), True)
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()


def build_dataset_and_demos(base_dir: str = "data", samples_per_class: int = 100, seed: int = 42):
    """Generate training arrays and export unseen demo cases to data/demo_cases/."""
    os.makedirs(os.path.join(base_dir, "demo_cases"), exist_ok=True)
    rng = np.random.default_rng(seed)

    eeg_X, face_X, audio_X, labels = [], [], [], []
    for idx, emotion in enumerate(EMOTIONS):
        for _ in range(samples_per_class):
            eeg_X.append(synthesize_eeg_sample(emotion, rng=rng))
            face_X.append(synthesize_face_sequence(emotion, rng=rng))
            audio_X.append(synthesize_audio_wave(emotion, rng=rng))
            labels.append(idx)

    # Export held-out demo cases using a separate RNG seed so they are unseen by the models
    demo_rng = np.random.default_rng(seed + 1001)
    for emotion in EMOTIONS:
        case_dir = os.path.join(base_dir, "demo_cases", emotion.lower())
        os.makedirs(case_dir, exist_ok=True)

        eeg = synthesize_eeg_sample(emotion, rng=demo_rng)
        face_seq = synthesize_face_sequence(emotion, rng=demo_rng)
        audio = synthesize_audio_wave(emotion, rng=demo_rng)

        df_eeg = pd.DataFrame(eeg.T, columns=["AF3", "F7", "F8", "AF4"])
        df_eeg.to_csv(os.path.join(case_dir, "eeg_signal.csv"), index=False)
        save_face_video(os.path.join(case_dir, "face_video.mp4"), face_seq, fps=8.0)
        save_wav(os.path.join(case_dir, "voice_clip.wav"), audio)

    return np.array(eeg_X), np.array(face_X), np.array(audio_X), np.array(labels)
