from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss, log_loss,
    precision_score, recall_score, f1_score, fbeta_score, confusion_matrix,
)


def expected_calibration_error(y_true, probability, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(y) != len(p):
        raise ValueError("y_true and probability must have the same length")
    bins = pd.qcut(pd.Series(p), q=n_bins, duplicates="drop")
    ece = 0.0
    for label in bins.cat.categories:
        mask = (bins == label).to_numpy()
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def probability_metrics(y_true, probability) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-8, 1 - 1e-8)
    return {
        "Average Precision": float(average_precision_score(y, p)),
        "ROC-AUC": float(roc_auc_score(y, p)),
        "Brier Score": float(brier_score_loss(y, p)),
        "Log Loss": float(log_loss(y, p)),
        "ECE (quantile bins)": expected_calibration_error(y, p),
    }


def classification_metrics(y_true, probability, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Threshold": float(threshold),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "F2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "Flagged Share": float(pred.mean()),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
