import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal import correlate
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def load_wav(source) -> tuple[np.ndarray, int]:
    """Load a WAV file path or file-like object as normalized mono float32 audio."""
    sr, data = wavfile.read(source)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    return audio, int(sr)


def extract_audio_features(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract prosodic and spectral features from an audio waveform."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < 64:
        return np.zeros(18, dtype=np.float32)

    audio = audio - np.mean(audio)
    rms = np.sqrt(np.mean(audio ** 2)) + 1e-8
    zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / 2.0

    # Fundamental frequency (F0) via FFT autocorrelation
    corr = correlate(audio, audio, mode="full", method="fft")[len(audio) - 1:]
    min_lag = max(1, int(sr / 350))
    max_lag = min(len(corr) - 1, int(sr / 80))
    if max_lag > min_lag and np.max(corr[min_lag:max_lag]) > 0:
        peak_lag = np.argmax(corr[min_lag:max_lag]) + min_lag
        f0 = sr / float(peak_lag)
    else:
        f0 = 150.0

    # Spectral features
    spectrum = np.abs(rfft(audio * np.hanning(len(audio)))) + 1e-8
    freqs = rfftfreq(len(audio), 1.0 / sr)
    spec_sum = np.sum(spectrum)
    centroid = np.sum(freqs * spectrum) / spec_sum
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / spec_sum)

    # 12 log-spaced sub-band energies
    band_edges = np.geomspace(80, max(160.0, sr / 2), num=13)
    subbands = []
    for i in range(12):
        mask = (freqs >= band_edges[i]) & (freqs < band_edges[i + 1])
        subbands.append(np.log1p(np.mean(spectrum[mask])) if np.any(mask) else 0.0)

    # Speaking rate proxy from envelope modulation
    env = np.abs(audio)
    win = max(1, int(0.025 * sr))
    env_smooth = np.convolve(env, np.ones(win) / float(win), mode="same")
    mod_rate = np.mean(np.abs(np.diff(env_smooth > np.mean(env_smooth))))

    return np.array([rms, zcr, f0, centroid, bandwidth, mod_rate] + subbands, dtype=np.float32)


def build_audio_model():
    return make_pipeline(
        StandardScaler(),
        GradientBoostingClassifier(n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42)
    )
