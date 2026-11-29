# Project Guide: Multimodal Emotion Detection Using Brainwave Signals, Facial Expressions, and Speech

This guide explains how the system works in plain language—both the big picture for presenting it and the technical details under the hood.

---

## 1. What Problem Does This Project Solve?

**Project Title:** *Multimodal Emotion Detection Using Brainwave Signals, Facial Expressions, and Speech with Machine Learning and Deep Learning*

Humans rarely express emotions through only one channel, and every single sensor has blind spots:
- **Brainwaves (EEG)** pick up internal arousal and relaxation well, but struggle to tell apart emotions that share high energy and approach drive (like **Happy** vs. **Angry**).
- **Facial expressions (Video)** spot overt expressions like a **Happy** smile or **Angry** brow immediately, but struggle when someone has a calm resting face (**Relaxed** vs. **Neutral**).
- **Voice (Speech)** separates high-energy from low-energy speech, but speaker differences in natural pitch cause overlap within each tier (**Angry** vs. **Fear** vs. **Happy**, or **Sad** vs. **Relaxed**).

**Main Objective:** Test whether combining all three sources (**EEG + Continuous Facial Video + Speech**) produces noticeably higher accuracy and reliability than relying on just 1 or 2 sources alone.

**Target Emotions (6 classes):** `Happy`, `Sad`, `Angry`, `Fear`, `Relaxed`, `Neutral`.

---

## 2. How the System Works (Step-by-Step)

Every sample represents a **synchronized 2.0-second window** across three streams:

```text
  [1] 4-Channel EEG (.csv, 128 Hz)   ──▶ Welch Band Powers + Asymmetry ──▶ Random Forest       ──┐
  [2] Facial Video (.mp4, 16 frames) ──▶ Spatiotemporal HOG + Motion   ──▶ MLP Neural Network  ──┼─▶ Fusion Engine ─▶ Final Emotion
  [3] Speech Audio (.wav, 16 kHz)    ──▶ Pitch (F0) + Spectral Bands   ──▶ Gradient Boosting   ──┘
```

### Modality 1: Brainwaves (`src/eeg_pipeline.py`)
- **Input:** 4 frontal scalp channels (`AF3`, `F7`, `F8`, `AF4`) sampled at `128 Hz` (`256` readings per channel).
- **Feature Extraction (`extract_eeg_features`):**
  - Uses **Welch Power Spectral Density (PSD)** to measure relative signal energy in four standard brainwave bands:
    - **Delta (1–4 Hz)** & **Theta (4–8 Hz):** stronger in low-arousal / withdrawn states like `Sad`.
    - **Alpha (8–13 Hz):** strongest when calm and awake (`Relaxed`); lower alpha means higher cortical activation.
    - **Beta (13–30 Hz):** elevated during active, high-arousal states (`Happy`, `Angry`, `Fear`).
  - Computes **Frontal Alpha Asymmetry (`AF4 - AF3`)** and the **Beta/Alpha arousal ratio**, giving **26 features** per 2-second window.
- **Model:** `StandardScaler` + **Random Forest** (`300` trees, `max_depth=14`).

### Modality 2: Continuous Facial Expressions (`src/face_pipeline.py`)
- **Input:** A **16-frame (`8 fps`) continuous grayscale video** (`face_video.mp4` or uploaded `.mp4`/`.avi`/`.mov`/`.png`/`.jpg`) capturing expression onset, eye blinks, brow movement, and mouth curvature over 2 seconds.
- **Feature Extraction (`extract_face_features`):**
  - Resizes each frame to `64×64` and computes Sobel-based **Histogram of Oriented Gradients (HOG)** (`8×8` cells, `2×2` L2-normalized blocks, `9` orientation bins = `1,764` edge/shape features per frame) plus `5` eye/mouth region intensity statistics.
  - Summarizes how the face looks *and moves* over time using the temporal **mean**, **standard deviation**, **frame-to-frame velocity**, and **pixel motion** across all 16 frames (`3,544` features total).
- **Model:** `StandardScaler` + **Multi-Layer Perceptron (MLP) Neural Network** (`(128, 64)` hidden layers with L2 regularization and early stopping).

### Modality 3: Speech Acoustics (`src/audio_pipeline.py`)
- **Input:** `16 kHz` speech audio clip (`.wav`, mono or stereo).
- **Feature Extraction (`extract_audio_features`):**
  - **Fundamental Frequency (`F0` / Pitch):** estimated via FFT autocorrelation.
  - **Speaking Rate Proxy:** envelope modulation rate across the 2-second clip.
  - **Loudness & Roughness:** RMS energy and zero-crossing rate.
  - **Spectral Shape:** spectral centroid, spectral bandwidth, and `12` log-spaced frequency sub-band energies (`18` features total).
- **Model:** `StandardScaler` + **Gradient Boosting** (`220` trees, `learning_rate=0.06`).

### Combining Predictions: Late Fusion (`src/fusion.py`)
Each classifier outputs 6 probabilities (one per emotion). The fusion layer combines those 18 numbers in two ways:
1. **Manual Weighted Voting (`late_fusion_predict`):** Averages the three probability vectors using adjustable weights (default `0.30 × EEG + 0.40 × Face + 0.30 × Speech`).
2. **Learned Meta-Fusion (`build_meta_fusion_model`):** A `LogisticRegression` stacking classifier trained on leakage-free 5-fold out-of-fold probabilities. Instead of treating all modalities equally for every emotion, it learns *which sensor is most trustworthy for each emotion* (for example, trusting Face for `Happy` smiles and EEG for `Relaxed` alpha waves).

---

## 3. Scientific Rationale Behind the Modeling

The synthetic dataset profiles (`src/data_generator.py`) are grounded in published affective science findings so the modalities exhibit realistic strengths and blind spots:
- **Circumplex Model of Affect (Russell, 1980):** Emotions vary along two axes—*Valence* (pleasant vs. unpleasant) and *Arousal* (calm vs. activated).
- **Frontal Alpha Asymmetry (Davidson, 2004; Harmon-Jones et al.):** Alpha power is inversely proportional to brain activation. Both `Happy` (positive approach) and `Angry` (negative approach) trigger left-frontal activation (`AF4 - AF3` asymmetry) alongside high Beta, explaining why EEG alone confuses `Happy` and `Angry`, whereas `Fear` and `Sad` show right-frontal withdrawal.
- **Facial Action Units (Ekman & Friesen FACS):** Overt mouth and brow movements strongly separate `Happy`, `Angry`, and `Fear`, while low-intensity states (`Relaxed` vs. `Neutral`) overlap visually.
- **Vocal Emotion Acoustics (Scherer, 1986/2003; Juslin & Laukka, 2003):** High-arousal emotions (`Angry`, `Fear`, `Happy`) raise `F0` and speech tempo, while low-arousal emotions (`Sad`, `Relaxed`) lower `F0` and slow tempo, with speaker-to-speaker pitch overlap within each tier.

---

## 4. Measured Experimental Results

Trained on **2,400 multimodal trials** (`400` per emotion: `1,800` train / `600` held-out test) and validated with **5-fold stratified cross-validation**:

| Setup | Held-Out Test (600 Trials) | 5-Fold CV (Mean ± Std) |
| :--- | :---: | :---: |
| **1 Modality — Speech Only (GB)** | `70.67%` | `71.46% ± 1.94%` |
| **1 Modality — Facial Only (MLP)** | `75.17%` | `73.46% ± 2.18%` |
| **1 Modality — EEG Only (RF)** | `81.83%` | `81.04% ± 1.13%` |
| **2 Modalities — EEG + Speech** | `87.17%` | `88.58% ± 1.64%` |
| **2 Modalities — EEG + Facial** | `88.83%` | `86.25% ± 2.49%` |
| **2 Modalities — Facial + Speech** | `89.33%` | `87.04% ± 2.87%` |
| **3 Modalities — Weighted Fusion** | `96.17%` | `95.50% ± 1.04%` |
| **3 Modalities — Meta-Fusion (Stacking)** | **`98.83%`** | **`98.58% ± 0.61%`** |

### Sensor Dropout Stress Tests (600 Held-Out Trials)
What happens when an entire sensor fails completely?
- **EEG Disconnected:** EEG alone drops to `14.67%`, while **Meta-Fusion holds at `92.00%`**.
- **Camera Blackout:** Face alone drops to `16.67%`, while **Meta-Fusion holds at `63.17%`**.
- **Mic Muted:** Speech alone drops to `16.67%`, while **Meta-Fusion holds at `88.00%`**.
- **Processing Speed:** **`89.38 ms`** average end-to-end inference latency per 2-second window on CPU.

---

## 5. How to Present It Live (3-Minute Demo Script)

1. **Open the Dashboard:** Run `.venv/bin/streamlit run app.py --server.port 8502` and open `http://localhost:8502`.
2. **Show the 3 Synchronized Inputs:** Point out the 4-channel EEG waveforms, looping 16-frame facial expression video (with `0.0s -> 2.0s` keyframe strip), and playable `.wav` speech waveform.
3. **Demonstrate Complementarity on `Angry` (or `Sad`):**
   - Switch **Held-Out Demo Subject** to **`Angry`**.
   - Show the **Live Confidence Comparison (1 vs. 2 vs. 3 Modalities)** chart: individually, EEG guesses `Happy (50%)`, Face guesses `Sad (82%)`, and Speech guesses `Fear (74%)`—yet **Meta-Fusion predicts `Angry` at `92%` confidence** by combining evidence across all three probability distributions.
4. **Show the Noise Experiment:** Drag **Speech Background Noise** or **EEG Electrode Noise** up to `1.4–2.0` in the sidebar to watch that single sensor fail while the 3-modality prediction stays stable.
5. **Finish on the Benchmark & Stress Tests:** Scroll down to show the **1 → 2 → 3 modality accuracy climb (`70–81%` → `87–89%` → `98.83%`)** and the **Sensor Dropout** chart.

---

## 6. Common Questions & Honest Answers (Q&A Prep)

- **Why use scikit-learn (Random Forest, MLP, Gradient Boosting) instead of TensorFlow/PyTorch?**  
  Lightweight classical ML + MLP runs in `< 90 ms` on any laptop CPU with no GPU, minimal disk footprint (~`21 MB` for all models), and fast retraining (`train.py`).
- **Why not test directly on a live webcam/EEG headset?**  
  The pipeline uses real feature extractors (`Welch PSD`, `HOG`, `F0`/spectral bands) and accepts custom `.csv`, `.mp4`, and `.wav` uploads in the sidebar, while the built-in training generator produces physiologically modeled signals so anyone can reproduce the full benchmark without lab hardware. For clinical or real-human deployment, `train.py` can be pointed at labeled datasets such as **DEAP/SEED** (EEG), **RAVDESS/FER-2013** (face video), and **RAVDESS/TESS** (speech).
