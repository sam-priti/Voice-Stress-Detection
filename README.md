# 🎙️ Voice-Based Stress Detection Using MFCC + Time-Series Features

> A complete audio ML pipeline achieving **98.3% accuracy** for automatic stress detection from speech using MFCC features, pitch analysis, and machine learning classifiers.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [Pipeline](#pipeline)
- [Features Extracted](#features-extracted)
- [Dataset](#dataset)
- [Setup](#setup)
- [Usage](#usage)
- [References](#references)

---

## Overview

This project implements a complete, reproducible pipeline for **non-invasive, audio-only stress detection** from speech recordings. It uses the RAVDESS emotional speech corpus to classify speech as:

- 🟢 **Non-Stressed** — Neutral / Calm speech
- 🔴 **Stressed** — Angry / Fearful / Disgust speech

Key insight: Stressed speech shows a **116% increase in mean fundamental frequency** (F0: 127.9 Hz → 276.7 Hz) and **~3× higher waveform amplitude** compared to neutral speech.

```
Raw Audio (.wav)
      ↓
Pre-processing (Pre-emphasis, Framing, Windowing)
      ↓
Feature Extraction (250-dimensional vector)
  ├── MFCC (40) + Delta + Delta-Delta
  ├── Zero-Crossing Rate
  ├── Spectral Centroid
  ├── Frame Energy
  └── Pitch / F0 (PYIN)
      ↓
ML Classification (SVM / Random Forest / KNN)
      ↓
Stress / Non-Stressed Prediction
```

---

## Key Results

| Classifier | Accuracy | Precision | Recall | F1-Score | Train Time |
|-----------|----------|-----------|--------|----------|------------|
| **SVM (RBF)** | **98.0%** | 98.0% | 98.0% | 98.0% | **0.1s** ⚡ |
| Random Forest | 98.3% | 98.4% | 98.3% | 98.3% | 4.9s |
| KNN (k=7) | 94.2% | 94.3% | 94.2% | 94.2% | <0.1s |

> ✅ Only **7 misclassifications** out of 346 test samples (3 FP + 4 FN)

> ⚡ **SVM recommended for real-time deployment** — matches RF accuracy at 49× faster training

### Confusion Matrix (SVM)
|  | Predicted: Neutral | Predicted: Stressed |
|--|--|--|
| **Actual: Neutral** | 112 ✅ | 3 ❌ |
| **Actual: Stressed** | 4 ❌ | 227 ✅ |

---

## Pipeline

### 1. Signal Preprocessing
- Loaded at unified **16,000 Hz** sampling rate via `librosa`
- Silence trimmed at **30 dB** threshold
- **Pre-emphasis filter** (α = 0.97) applied
- Framed with **512-sample frames**, 160-sample hop (~68% overlap)
- **Hamming window** to reduce spectral leakage

### 2. Feature Extraction (250-D vector)

| Feature Group | Dims | Stress Relevance |
|--------------|------|-----------------|
| MFCC (1–40) Mean + Std | 80 | Vocal tract shape |
| Delta MFCC Mean + Std | 80 | Spectral dynamics |
| Delta-Delta MFCC Mean + Std | 80 | Spectral acceleration |
| Zero-Crossing Rate | 2 | Voicing disruption |
| Spectral Centroid | 2 | Brightness shift |
| Frame Energy (log) | 2 | Respiratory variability |
| Pitch / F0 (PYIN) | 4 | F0 elevation & jitter |
| **TOTAL** | **250** | |

### 3. Time-Series Analysis
- MFCC heatmaps reveal stressed speech has **dramatically wider dynamic range**
- Pitch contour confirms **erratic F0 trajectory** in stressed speech
- Neutral speech = stationary time series; Stressed speech = non-stationary with structural breaks

---

## Dataset

**RAVDESS** — Ryerson Audio-Visual Database of Emotional Speech and Song

| Property | Value |
|----------|-------|
| Actors | 24 (12M, 12F) |
| Sample Rate | 16,000 Hz |
| Total Samples | 1,728 |
| Train/Test Split | 80/20 stratified |
| Non-Stressed (class 0) | 576 (Neutral + Calm) |
| Stressed (class 1) | 1,152 (Angry + Fearful + Disgust) |

> ⚠️ Dataset not included. Download from [Kaggle](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio).

---

## Project Structure

```
Voice-Stress-Detection-MFCC/
├── stress_detection.ipynb   # Main notebook (full pipeline)
├── README.md                # This file
├── requirements.txt         # Dependencies
├── report.pdf               # Full case study report
└── data/                    # Place RAVDESS dataset here (not included)
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/sam-priti/Voice-Stress-Detection-MFCC.git
cd Voice-Stress-Detection-MFCC
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download RAVDESS dataset
Place audio files in the `data/` directory.

### 4. Run
Open `stress_detection.ipynb` in Jupyter or Google Colab and run all cells.

---

## Key Findings

- **Pitch (F0):** Stressed speech shows 116% higher mean F0 (276.7 Hz vs 127.9 Hz)
- **Energy:** Stressed speech has ~3× higher waveform amplitude (±0.10 vs ±0.03)
- **Best Feature:** Energy Mean dominates Random Forest importance ranking
- **Best Classifier:** SVM for real-time use; Random Forest for highest accuracy

---

## References

1. Livingstone & Russo (2018). RAVDESS. *PLoS ONE.*
2. McFee et al. (2015). librosa. *Python in Science Conference.*
3. Pedregosa et al. (2011). Scikit-learn. *JMLR.*
4. Koolagudi & Rao (2012). Emotion recognition from speech. *Int. Journal of Speech Technology.*

---

## Author

**Sampriti Mohanty** | Woxsen University, Hyderabad
Course: Advanced Time Series Analysis (ATSA)
