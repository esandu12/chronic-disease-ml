"""EC5203 binary task: the six model pipelines, tuning and decision-threshold selection.

Every model = shared preprocessing (src.pipeline.build_pipeline: median imputer + RobustScaler
for numbers, most-frequent imputer + one-hot for categories) -> classifier. The processed
data already contains the engineered features, so use_engineering=False here.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.pipeline import build_pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:  # keeps the code runnable without xgboost; same algorithm family
    HAS_XGBOOST = False

SEED = 42


def model_specs():
    """name -> (classifier, parameter grid, uses_sample_weight, training-row cap or None)."""
    if HAS_XGBOOST:
        gb = XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=SEED)
        gb_grid = {"n_estimators": [300, 600], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]}
        gb_sw = True
    else:
        gb = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
        gb_grid = {"max_iter": [300, 600], "learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]}
        gb_sw = False
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            {"C": [0.01, 0.1, 1, 10]}, False, None),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [15, 31, 51], "weights": ["uniform", "distance"]}, False, None),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"max_depth": [6, 10, 16, None], "min_samples_leaf": [1, 20, 50]}, False, None),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
            {"max_depth": [20, None], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]},
            False, None),
        # RBF-SVM cost grows ~quadratically with rows: team protocol = stratified 10k training subset
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
            {"C": [0.3, 1, 3, 10], "gamma": ["scale", 0.01]}, False, 10_000),
        "XGBoost" if HAS_XGBOOST else "Gradient Boosting (HistGB)": (gb, gb_grid, gb_sw, None),
    }


def make_pipeline(X_reference, classifier):
    return Pipeline([("preprocessor", build_pipeline(X_reference, use_engineering=False)),
                     ("classifier", classifier)])


def stratified_subset(X, y, n, seed=SEED):
    if n is None or n >= len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


def predictor_groups(X):
    """Identical predictor rows share a group, so CV folds never split them (same rule as the 70/15/15 split)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def tune_and_fit(name, spec, X_train, y_train, tune_rows=30_000, cv_splits=3, verbose=True):
    """Grouped stratified CV grid search (ROC-AUC) on a training subsample, then refit on training data."""
    clf, grid, use_sw, cap = spec
    t0 = time.perf_counter()
    Xt, yt = stratified_subset(X_train, y_train, min(tune_rows, cap or tune_rows))
    pipe = make_pipeline(X_train, clf)
    search = GridSearchCV(
        pipe, {f"classifier__{k}": v for k, v in grid.items()},
        scoring={"roc_auc": "roc_auc", "f1_macro": "f1_macro", "f1": "f1"}, refit=False,
        cv=StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=SEED),
        n_jobs=1 if name in ("KNN", "Random Forest") else -1)
    fit_kw = {"classifier__sample_weight": compute_sample_weight("balanced", yt)} if use_sw else {}
    search.fit(Xt, yt, groups=predictor_groups(Xt), **fit_kw)

    cv = pd.DataFrame(search.cv_results_)
    best_i = int(cv["rank_test_roc_auc"].idxmin())
    best_params = cv.loc[best_i, "params"]

    Xf, yf = stratified_subset(X_train, y_train, cap)
    final = make_pipeline(X_train, clf).set_params(**best_params)
    fit_kw = {"classifier__sample_weight": compute_sample_weight("balanced", yf)} if use_sw else {}
    final.fit(Xf, yf, **fit_kw)
    seconds = time.perf_counter() - t0

    summary = {"Model": name,
               "CV_ROC_AUC": cv.loc[best_i, "mean_test_roc_auc"],
               "CV_ROC_AUC_std": cv.loc[best_i, "std_test_roc_auc"],
               "CV_F1_macro": cv.loc[best_i, "mean_test_f1_macro"],
               "Best_params": {k.replace("classifier__", ""): v for k, v in best_params.items()},
               "Training_rows": len(yf), "Seconds": round(seconds)}
    if verbose:
        print(f"{name:28s} CV ROC-AUC {summary['CV_ROC_AUC']:.4f} ± {summary['CV_ROC_AUC_std']:.4f} | "
              f"CV macro-F1 {summary['CV_F1_macro']:.4f} | {seconds:5.0f}s | {summary['Best_params']}")
    cv_table = cv[[c for c in cv.columns if c.startswith("param_")]
                  + ["mean_test_roc_auc", "std_test_roc_auc", "mean_test_f1_macro", "mean_test_f1"]]
    return final, summary, cv_table.assign(Model=name)


def scores(model, X):
    """Continuous score for the Abnormal class: probability, or SVM decision value."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def default_threshold(model):
    """Cut-off equivalent to model.predict(): 0.5 for probabilities, 0 for SVM decision values."""
    clf = model[-1] if isinstance(model, Pipeline) else model
    return 0.0 if isinstance(clf, SVC) else 0.5


def choose_threshold(y_val, s_val, metric="f1_macro"):
    """Pick the cut-off on VALIDATION scores that maximises macro-F1 (or 'f1' for the Abnormal class)."""
    candidates = np.unique(np.quantile(s_val, np.linspace(0.01, 0.99, 197)))
    avg = "macro" if metric == "f1_macro" else "binary"
    vals = [f1_score(y_val, (s_val >= t).astype(int), average=avg) for t in candidates]
    i = int(np.argmax(vals))
    return float(candidates[i]), float(vals[i])
