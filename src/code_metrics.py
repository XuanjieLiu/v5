"""Cardinality-aware semantic metrics for [code, label] count tables."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def code_semantics(counts):
    counts = np.asarray(counts)
    if counts.ndim != 2 or min(counts.shape) == 0 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Expected a finite nonnegative [code, label] count matrix")
    n_codes, n_labels = counts.shape
    total = float(counts.sum())
    overcomplete = n_codes > n_labels
    oracle = None
    if not overcomplete:
        rows, cols = linear_sum_assignment(-counts.astype(float))
        oracle = float(counts[rows, cols].sum() / max(total, 1))
    return {
        "n_codes": n_codes, "n_labels": n_labels, "overcomplete": overcomplete,
        "code_purity": float(counts.max(axis=1).sum() / max(total, 1)),
        "oracle_one_to_one_accuracy": oracle,
        "metric_policy": "majority_and_purity" if overcomplete else "majority_purity_and_one_to_one",
    }
