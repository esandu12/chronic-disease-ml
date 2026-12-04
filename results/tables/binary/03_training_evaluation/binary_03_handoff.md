# Binary 03 handoff — model training and evaluation (Normal vs Abnormal)

## Protocol
- Raw → `data/processed/binary/` via `src/binary_data.py`: 2,284 exact duplicates removed; split 195,019 / 41,787 / 41,789 (grouped, stratified, seed 42); Abnormal share 62.4%.
- Excluded: team list in `src/preprocessing.py` + `sublabel`. Engineered: 4 row-wise ratios.
- Tuning: grouped stratified 3-fold CV (ROC-AUC) on a 30k training sample; SVM trained on 10k.
- Thresholds chosen on validation (f1_macro); test set used once.
- XGBoost available: True.

## Test results (tuned thresholds)

| Model | Accuracy | Precision | Recall | Specificity | F1 | Macro F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.8785 | 0.8648 | 0.9546 | 0.7519 | 0.9075 | 0.8652 | 0.9368 |
| XGBoost | 0.8783 | 0.8622 | 0.9583 | 0.7454 | 0.9077 | 0.8646 | 0.9374 |
| SVM (RBF) | 0.8733 | 0.8614 | 0.9499 | 0.7459 | 0.9035 | 0.8596 | 0.9103 |
| KNN | 0.8725 | 0.8636 | 0.9450 | 0.7520 | 0.9025 | 0.8592 | 0.9128 |
| Decision Tree | 0.8726 | 0.8601 | 0.9506 | 0.7429 | 0.9031 | 0.8586 | 0.9317 |
| Logistic Regression | 0.7727 | 0.8369 | 0.7899 | 0.7442 | 0.8127 | 0.7618 | 0.8671 |

Selected model (validation macro-F1): **Random Forest**.

## Figures
- `results/figures/binary/03_training_evaluation/03_roc_curves_test.png`
- `results/figures/binary/03_training_evaluation/04_confusion_matrices_test.png`
- `results/figures/binary/03_training_evaluation/03_training_evaluation/models/*_test.png` (per model: CM counts, CM normalised, ROC)
- `results/figures/binary/03_training_evaluation/02_roc_curves_validation.png`, `05_permutation_importance_best.png`

## Limitations
- The binary task merges three diseases; it says nothing about *which* disease.
- Filled-in (group-averaged) columns from the merged sources can still carry disease information indirectly (see data_quality_report.md).
- Predictor-identical rows with conflicting targets exist (label noise); patient independence cannot be verified.