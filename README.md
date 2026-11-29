# Multimodal Emotion Detection

Emotion classification across six target states (`Happy`, `Sad`, `Angry`, `Fear`, `Relaxed`, `Neutral`) using synchronized 2-second EEG signals, continuous facial expression video sequences, and speech audio.

## Objective

Single-modality emotion classifiers struggle with inherent ambiguity: EEG struggles to distinguish emotions sharing similar arousal or motivational direction (e.g., `Happy` vs. `Angry`), facial video struggles on low-expression states (`Relaxed` vs. `Neutral`), and speech prosody overlaps across speakers within high- and low-arousal tiers. This project combines three lightweight unimodal models via weighted late fusion so each modality resolves the blind spots of the others on standard CPU hardware.

## Scientific Basis

- **Affective Space (Russell, 1980)**: Maps emotions across *Valence* (pleasant-unpleasant) and *Arousal* (low-high activation).
- **EEG & Frontal Alpha Asymmetry (Davidson, 2004; Harmon-Jones et al.)**: Alpha power (8-13 Hz) is inversely related to cortical activation. Both `Happy` and `Angry` elicit left-frontal approach activation (`AF4 - AF3` alpha asymmetry) alongside elevated Beta (13-30 Hz), creating natural EEG ambiguity between approach states, whereas `Fear` and `Sad` trigger right-frontal withdrawal and `Relaxed` shows dominant Alpha.
- **Facial Expressions (Ekman & Friesen FACS)**: Overt Action Units cleanly isolate `Happy` (smile) and brow-driven `Angry`/`Fear`, while low-intensity states (`Relaxed` vs. `Neutral`) exhibit natural resting-face overlap.
- **Speech Acoustics (Scherer, 1986/2003; Juslin & Laukka, 2003)**: High-arousal speech (`Angry`, `Fear`, `Happy`) exhibits elevated fundamental frequency (`F0`) and faster speaking rate, while low-arousal speech (`Sad`, `Relaxed`) shows lower `F0` and slower tempo, with natural speaker-to-speaker pitch overlap within each tier.

## Modalities & Models

- **EEG (`src/eeg_pipeline.py`)**: Extracts Delta (1-4 Hz), Theta (4-8 Hz), Alpha (8-13 Hz), and Beta (13-30 Hz) Welch band powers plus frontal alpha asymmetry (`AF4 - AF3`), trained with a Random Forest classifier.
- **Continuous Facial Expressions (`src/face_pipeline.py`)**: Reads 16-frame facial video sequences, extracts per-frame 64x64 Sobel-based HOG descriptors and eye/mouth intensity stats, and aggregates temporal mean, variance, and frame-to-frame velocity for an MLP classifier.
- **Speech Acoustics (`src/audio_pipeline.py`)**: Extracts pitch (`F0` via FFT autocorrelation), RMS energy, zero-crossing rate, spectral centroid/bandwidth, modulation rate, and 12 log-subband energies, trained with Gradient Boosting.
- **Late Fusion (`src/fusion.py`)**: Combines per-class probabilities from all three models using normalized weighted voting.

## Project Structure

```text
multimodal-emotion-detection/
├── data/demo_cases/        # Held-out EEG (.csv), face video (.mp4), and audio (.wav) clips
├── models/                 # Saved .joblib models and benchmark_metrics.json
├── src/
│   ├── data_generator.py
│   ├── eeg_pipeline.py
│   ├── face_pipeline.py
│   ├── audio_pipeline.py
│   └── fusion.py
├── train.py                # Dataset generation, feature extraction, training, evaluation
├── app.py                  # Streamlit dashboard
└── requirements.txt
```

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py
streamlit run app.py
```
