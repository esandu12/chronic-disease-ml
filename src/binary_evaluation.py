"""EC5203 binary task: metrics, confusion matrices and ROC curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, auc, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_curve)

from src.binary_data import CLASS_NAMES

COLORS = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#0891b2"]


def binary_metrics(y_true, s, threshold):
    """All headline metrics for one model at one decision threshold."""
    y_pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall (Sensitivity)": recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro"),
        "Macro F1": f1_score(y_true, y_pred, average="macro"),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted"),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "ROC AUC": auc(*roc_curve(y_true, s)[:2]),
        "PR AUC (Avg Precision)": average_precision_score(y_true, s),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def _draw_cm(ax, y_true, y_pred, title, normalize=False):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    shown = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else shown.max())
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum()
            text = f"{pct:.2f}" if normalize else f"{cm[i, j]:,}\n({pct:.1%})"
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color="white" if (pct if normalize else cm[i, j] / cm.max()) > 0.6 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)


def plot_confusion_grid(y_true, score_dict, thresholds, path=None, split_name="Test"):
    """One confusion matrix per model (counts + row %), at each model's chosen threshold."""
    n = len(score_dict)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4 * rows))
    for ax, (name, s) in zip(axes.ravel(), score_dict.items()):
        y_pred = (s >= thresholds[name]).astype(int)
        _draw_cm(ax, y_true, y_pred, f"{name}\nF1 {f1_score(y_true, y_pred):.3f} · "
                                     f"macro-F1 {f1_score(y_true, y_pred, average='macro'):.3f}")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"Confusion matrices — {split_name} set (tuned thresholds)", fontsize=13)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curves(y_true, score_dict, path=None, split_name="Test", best=None):
    """All models' ROC curves on one chart."""
    fig, ax = plt.subplots(figsize=(7, 6.3))
    order = sorted(score_dict, key=lambda n: -auc(*roc_curve(y_true, score_dict[n])[:2]))
    for color, name in zip(COLORS, order):
        fpr, tpr, _ = roc_curve(y_true, score_dict[name])
        ax.plot(fpr, tpr, color=color, lw=2.6 if name == best else 1.6,
                label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1, label="Random guess (AUC = 0.500)")
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(f"ROC curves — {split_name} set (Abnormal = positive)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_model_report(name, y_true, s, threshold, default_thr, path=None, split_name="Test"):
    """Per-model figure: confusion matrix (counts), confusion matrix (normalised), ROC with operating points."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    y_pred = (s >= threshold).astype(int)
    _draw_cm(ax[0], y_true, y_pred, f"Counts (threshold {threshold:.3g})")
    _draw_cm(ax[1], y_true, y_pred, "Normalised by true class (diagonal = recall)", normalize=True)
    fpr, tpr, thr = roc_curve(y_true, s)
    ax[2].plot(fpr, tpr, color=COLORS[0], lw=2, label=f"ROC (AUC = {auc(fpr, tpr):.3f})")
    ax[2].plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1)
    for t, mk, lab in [(threshold, "o", "tuned threshold"), (default_thr, "s", "default threshold")]:
        p = (s >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, p, labels=[0, 1]).ravel()
        ax[2].plot(fp / (fp + tn), tp / (tp + fn), mk, ms=8, label=f"{lab} ({t:.3g})")
    ax[2].set_xlabel("False positive rate")
    ax[2].set_ylabel("True positive rate")
    ax[2].set_title("ROC curve")
    ax[2].legend(loc="lower right", fontsize=9)
    ax[2].grid(alpha=0.3)
    fig.suptitle(f"{name} — {split_name} set", fontsize=13)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_").replace("__", "_")
