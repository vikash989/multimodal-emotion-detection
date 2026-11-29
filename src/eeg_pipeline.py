import numpy as np
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
}


def extract_eeg_features(eeg_channels: np.ndarray, fs: int = 128) -> np.ndarray:
    """Compute relative band power and frontal asymmetry from (4, N) EEG array."""
    feats = []
    band_powers = {b: [] for b in BANDS}

    for ch in eeg_channels:
        freqs, psd = welch(ch, fs=fs, nperseg=min(len(ch), 128))
        total_power = np.sum(psd) + 1e-8
        for name, (low, high) in BANDS.items():
            mask = (freqs >= low) & (freqs <= high)
            bp = np.sum(psd[mask]) / total_power
            feats.append(bp)
            band_powers[name].append(bp)
        feats.extend([np.mean(ch), np.std(ch)])

    # Frontal alpha asymmetry (AF4 - AF3) and beta/alpha arousal ratio
    alpha_asym = band_powers["alpha"][3] - band_powers["alpha"][0]
    beta_alpha_ratio = np.mean(band_powers["beta"]) / (np.mean(band_powers["alpha"]) + 1e-6)
    feats.extend([alpha_asym, beta_alpha_ratio])

    return np.array(feats, dtype=np.float32)


def build_eeg_model():
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=42)
    )
