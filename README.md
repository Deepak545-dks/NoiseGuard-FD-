# NoiseGuard-FD: Noise-Robust Industrial Fault Detection

A machine learning project for **Machine Learning Concepts 1 (CSE 3967)** at
Siksha 'O' Anusandhan (Deemed to be University), Bhubaneswar.

It tests how well six classifiers detect faults in industrial sensor data
(vibration, temperature, pressure) when Gaussian noise of increasing strength
is added to the features.

## Overview
- **Dataset:** Industrial IoT Fault Detection Dataset (Kaggle, 1,000 one-minute records)
- **Task:** Binary classification, Normal (609) vs Faulty (391)
- **Noise levels:** Gaussian noise with σ = 0.0, 0.1, 0.2, 0.3 on standardised features
- **Models:** Logistic Regression, Linear SVM, Polynomial SVM (degree 2 and 3),
  Decision Tree, Random Forest
- **Metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC
- **Experiments:** 6 models × 4 noise levels = 24 runs

## Workflow
Load data → pre-process (binary label, drop timestamp and constant columns) →
stratified 80:20 split → standardise → add Gaussian noise → train 6 models →
evaluate → rank by mean F1 → save the best model (joblib)

## Key Results
| Rank | Model | Mean F1 |
|------|-------|---------|
| 1 | Decision Tree | 0.386 |
| 2 | Random Forest | 0.287 |
| 3 (tie) | Logistic Regression, Linear SVM, Polynomial SVM (deg 2 and 3) | 0.000 |

> **Honest note:** The linear and SVM models predict only the majority class
> (accuracy 0.61, the same as always predicting Normal). The tree models overfit
> (training accuracy 1.0, test about 0.5). All ROC-AUC values are close to 0.5,
> and each sensor's correlation with the label is below 0.03. The features carry
> very little signal, so the Decision Tree is "most robust" only in a relative sense.

## Repository Structure
