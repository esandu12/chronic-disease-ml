# Binary 02 handoff — preprocessing and feature engineering

- Raw rows 280,985 → 2,284 exact duplicates removed → 278,701 rows.
- Target: `label` (Abnormal = 1). Excluded 15 columns (team list + `sublabel`).
- Predictors: 24 original + 4 engineered = 28.
- Grouped split: train 195,019 / validation 41,787 / test 41,789 (Abnormal 62.4% in each).
- Preprocessing: median imputer + RobustScaler (numeric), most-frequent + one-hot (categorical) → 42 model inputs, fitted on training data only.
- Logistic Regression validation: original macro-F1 0.7414 vs engineered 0.7600 (ROC-AUC 0.8508 vs 0.8648).
- Processed files: `data/processed/binary/{cleaned_engineered,train,validation,test}.csv`.
- Next: `notebooks/binary/03_binary_model_training_evaluation.ipynb`.