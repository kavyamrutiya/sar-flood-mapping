"""
metrics/confusion_metrics.py — Hand-coded confusion-matrix-based metrics.

All metrics are derived directly from TP, FP, FN, TN without any
black-box library call.  Formulas are verified against standard references
(Fawcett 2006, Powers 2011).

Binary convention:  1 = water (positive class), 0 = non-water (negative class)
"""

import numpy as np


def confusion_matrix(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int, int]:
    """
    Compute the four confusion-matrix cells for binary predictions.

    Parameters
    ----------
    pred : binary array (1 = water, 0 = non-water).  May contain 255 (ignore).
    gt   : ground-truth binary array. Pixels with gt == 255 are ignored.

    Returns
    -------
    (TP, FP, FN, TN) as Python ints
    """
    # Ignore no-data pixels (labelled 255 in Sen1Floods11)
    valid   = gt != 255
    p       = pred[valid].astype(bool)
    g       = gt[valid].astype(bool)

    TP = int(np.sum( p &  g))
    FP = int(np.sum( p & ~g))
    FN = int(np.sum(~p &  g))
    TN = int(np.sum(~p & ~g))

    return TP, FP, FN, TN


def precision(TP: int, FP: int) -> float:
    """Precision = TP / (TP + FP).  Fraction of predicted positives that are correct."""
    denom = TP + FP
    return TP / denom if denom > 0 else 0.0


def recall(TP: int, FN: int) -> float:
    """Recall = TP / (TP + FN).  Fraction of actual positives correctly detected."""
    denom = TP + FN
    return TP / denom if denom > 0 else 0.0


def f1_score(prec: float, rec: float) -> float:
    """F1 = 2 * Precision * Recall / (Precision + Recall)."""
    denom = prec + rec
    return 2.0 * prec * rec / denom if denom > 0 else 0.0


def iou(TP: int, FP: int, FN: int) -> float:
    """
    Intersection over Union = TP / (TP + FP + FN).

    TN is excluded: IoU only considers the union of predicted and actual
    positives, not true negatives.
    """
    denom = TP + FP + FN
    return TP / denom if denom > 0 else 0.0


def overall_accuracy(TP: int, FP: int, FN: int, TN: int) -> float:
    """OA = (TP + TN) / (TP + FP + FN + TN)."""
    total = TP + FP + FN + TN
    return (TP + TN) / total if total > 0 else 0.0


def cohen_kappa(TP: int, FP: int, FN: int, TN: int) -> float:
    """
    Cohen's Kappa = (OA - Pe) / (1 - Pe)

    where Pe is the probability of chance agreement:
        Pe = [(TP+FP)(TP+FN) + (TN+FN)(TN+FP)] / N^2
    """
    N     = TP + FP + FN + TN
    if N == 0:
        return 0.0
    oa    = (TP + TN) / N
    pe    = ((TP + FP) * (TP + FN) + (TN + FN) * (TN + FP)) / (N ** 2)
    denom = 1.0 - pe
    return (oa - pe) / denom if denom > 1e-10 else 0.0


def all_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """
    Compute all metrics from raw prediction and ground-truth arrays.

    Returns a dict with keys:
        TP, FP, FN, TN,
        precision, recall, f1, iou, overall_accuracy, kappa,
        confusion_matrix (2×2 list [[TN,FP],[FN,TP]])
    """
    TP, FP, FN, TN = confusion_matrix(pred, gt)
    prec  = precision(TP, FP)
    rec   = recall(TP, FN)
    f1    = f1_score(prec, rec)
    iou_  = iou(TP, FP, FN)
    oa    = overall_accuracy(TP, FP, FN, TN)
    kappa = cohen_kappa(TP, FP, FN, TN)

    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision":        round(prec,  4),
        "recall":           round(rec,   4),
        "f1":               round(f1,    4),
        "iou":              round(iou_,  4),
        "overall_accuracy": round(oa,    4),
        "kappa":            round(kappa, 4),
        # 2×2 confusion matrix: [[TN, FP], [FN, TP]]
        "confusion_matrix": [[TN, FP], [FN, TP]],
    }
