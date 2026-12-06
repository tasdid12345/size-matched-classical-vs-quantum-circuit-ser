# Supervised classical vs simulated quantum representation for speech emotion recognition

## Motivation
The paper "Representation learning with parameterised quantum circuits for advancing speech emotion recognition" (2025) proposes using parameterised quantum circuits to learn compact representations for speech emotion recognition. This experiment checks whether a classical representation of the same size, trained with supervision, can match or beat a classically simulated circuit representation.

## Question
Can a size-matched, supervised classical 8-dimensional representation beat a simulated parameterised-quantum-circuit representation of the same size at speaker-independent speech emotion recognition on RAVDESS?

## Dataset
RAVDESS speech-only audio (Audio_Speech_Actors_01-24.zip, Zenodo record 1188976). This is not necessarily the paper's own dataset setup. Audio is resampled to 16 kHz and summarised as MFCC and delta mean/std features. Actors 1-18 are used for training and actors 19-24 for testing (8 emotion classes).

## Models
- **Baseline:** standardize, PCA to 8 dimensions, angle encoding, numpy-statevector 8-qubit circuit with fixed random RY/RZ layers and CNOT entanglement, 8 Pauli-Z expectations, then an RBF-SVM tuned with speaker-grouped CV. The baseline is not the paper's exact method.
- **Improved:** standardize, LDA (at most 8 dimensions), then the same CV-tuned RBF-SVM.

Main metric: macro-F1 on held-out actors. Secondary: accuracy and worst-class recall. Seeds 42, 43, 44 are used.

## How to run
```
pip install -r requirements.txt
python analysis.py
```

## Results
Results are written to `results.json` (and a chart to `figures/`).

## Results (latest run)

On RAVDESS speaker-independent emotion recognition (8 classes, six held-out actors), a supervised 7-dimensional LDA representation reached macro-F1 0.49, versus 0.28 (SD 0.04) for a simulated quantum-circuit representation with an SVM head, a large but noisy gain.

| Metric | Value |
|---|---|
| baseline_score | 0.2787 |
| baseline_score_std | 0.03537 |
| baseline_f1 | 0.2787 |
| baseline_accuracy | 0.3 |
| baseline_worst_class_recall | 0.0625 |
| improved_score | 0.494 |
| improved_score_std | 0 |
| improved_f1 | 0.494 |
| improved_accuracy | 0.4917 |
| improved_worst_class_recall | 0.2917 |
| improvement | 0.2153 |

Run on 2026-12-06. Full output: [results.json](results.json) · [run.log](run.log)

Notes: Split is by actor (not stratified by class; classes are near-balanced per actor), so the test set has only 6 speakers and estimates are noisy. LDA and SVM are deterministic, so improved std reflects no randomness; baseline varies with the PCA/circuit seed. The quantum circuit is a classical simulation with a random untrained circuit, not the paper's exact architecture. Silent frames are trimmed with a simple energy threshold. Hyper-parameters (C, gamma) tuned only by 6-fold actor-grouped CV on training actors.

## Reference

This project is motivated by the following paper:

> T Rajapakshe, R Rana, F Riaz, S Khalifa (2025). *Representation learning with parameterised quantum circuits for advancing speech emotion recognition*. Scientific Reports. https://www.nature.com/articles/s41598-025-27871-4

Paper author: Prof. Rajib Rana, University of Southern Queensland (rajib.rana@unisq.edu.au)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
