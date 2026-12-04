# Binary 04 handoff — model comparison (Normal vs Abnormal)

Best model (validation macro-F1): **Random Forest**, threshold 0.4703.

## Test results (each model at its validation-tuned threshold)

| Model | Accuracy | Precision | Recall | Specificity | F1 | Macro F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.8782 | 0.8647 | 0.9542 | 0.7518 | 0.9073 | 0.8649 | 0.9372 |
| SVM (RBF) | 0.8733 | 0.8614 | 0.9499 | 0.7459 | 0.9035 | 0.8596 | 0.9103 |
| Decision Tree | 0.8734 | 0.8581 | 0.9553 | 0.7373 | 0.9041 | 0.8590 | 0.9319 |
| KNN | 0.8718 | 0.8634 | 0.9440 | 0.7517 | 0.9019 | 0.8584 | 0.9183 |
| Logistic Regression | 0.7727 | 0.8369 | 0.7899 | 0.7442 | 0.8127 | 0.7618 | 0.8671 |

Not included (not run yet): 03f_xgboost

Figures: `results/figures/binary/04_comparison/` (roc_curves_test, confusion_matrices_test, metrics_by_model_test, permutation_importance_best).
Per-model details: `results/figures/binary/03_models/<model>/`.