# Notebooks — run order

Run each folder top to bottom. Every notebook finds the project root by itself (it looks for `src/`),
so you can open it from any folder in VS Code.

## multiclass/ — 8-class target `sublabel`
| # | notebook | saves to |
|---|---|---|
| 01 | `01_dataset_audit_eda.ipynb` | `results/{figures,tables}/multiclass/` |
| 02 | `02_preprocessing_feature_engineering.ipynb` (Step 16 writes the processed CSVs) | `data/processed/multiclass/` |
| 03 | `03_feature_selection.ipynb` — Logistic Regression, KNN | `results/tables/multiclass/` |
| 03b | `03b_feature_selection_baseline_b.ipynb` — Decision Tree, SVM | `results/{figures,tables}/multiclass/` |
| 04 | `04_baselines_imbalance.ipynb` — DT / SVM / RF × 4 imbalance strategies | `results/{figures,tables}/multiclass/` |
| 05 | `05_xgboost_imbalance.ipynb` — XGBoost, same protocol as 04 + comparison with all models | `results/{figures,tables}/multiclass/` (`05_*`, `xgboost_*`) |

## binary/ — Normal (0) vs Abnormal (1), target from `label`
| # | notebook | saves to |
|---|---|---|
| 01 | `01_binary_eda.ipynb` | `results/{figures,tables}/binary/01_eda/` |
| 02 | `02_binary_preprocessing_feature_engineering.ipynb` | `data/processed/binary/`, `results/{figures,tables}/binary/02_preprocessing/` |
| 03a | `03a_logistic_regression.ipynb` | `results/{figures,tables}/binary/03_models/logistic_regression/`, `models/binary/` |
| 03b | `03b_knn.ipynb` | `.../03_models/knn/` |
| 03c | `03c_decision_tree.ipynb` | `.../03_models/decision_tree/` |
| 03d | `03d_random_forest.ipynb` | `.../03_models/random_forest/` |
| 03e | `03e_svm_rbf.ipynb` | `.../03_models/svm_rbf/` |
| 03f | `03f_xgboost.ipynb` | `.../03_models/xgboost/` |
| 04 | `04_model_comparison.ipynb` — reads 03a–03f, combined ROC + confusion matrices, best model | `results/{figures,tables}/binary/04_comparison/`, `models/binary_best_model.joblib` |

Each 03x notebook: model + grid → grouped CV tuning (ROC-AUC) → final fit → threshold chosen on validation →
test metrics, confusion matrix, ROC curve → model-specific plot → saved scores/model.
`03_binary_model_training_evaluation.ipynb` is the older version that runs all six in one notebook
(its outputs are in `.../binary/03_training_evaluation/`). It is optional now.

## Shared code (`src/`)
* `preprocessing.py`, `three_way_split.py`, `feature_engineering.py`, `pipeline.py` — used by both tasks
* `multiclass_data.py` / `binary_data.py` — raw → cleaned + engineered + split → `data/processed/<task>/`
* `imbalance_experiments.py` (+ `"xgboost"`), `xgboost_model.py` — multi-class experiments
* `binary_models.py`, `binary_evaluation.py` — binary models, thresholds, ROC / confusion-matrix plots

`data/processed/` and `models/*.joblib` are git-ignored: run the 02 notebooks once to rebuild them.
