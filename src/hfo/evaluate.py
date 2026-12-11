"""Metrics shared by every model.

Positive class = real HFO (label 1), negative class = artefact (label 0). A score is the model's
confidence that the candidate is a real HFO; a candidate is accepted as HFO when its score is at
least the threshold.

- false-alarm rate (FAR): share of artefacts accepted as HFO
- miss rate: share of real HFOs rejected
- equal error rate (EER): the point of the ROC curve where FAR = miss rate
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def _check(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(f"{len(y_true)} labels but {len(y_score)} scores")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("labels must be 0 (artefact) or 1 (HFO)")
    if not np.isfinite(y_score).all():
        raise ValueError("scores must be finite")
    return y_true, y_score


def roc(y_true, y_score) -> pd.DataFrame:
    """ROC curve: one row per threshold, with FAR, miss rate and true positive rate."""
    y_true, y_score = _check(y_true, y_score)
    far, tpr, thresholds = roc_curve(y_true, y_score)
    return pd.DataFrame({"threshold": thresholds, "far": far, "tpr": tpr, "miss_rate": 1 - tpr})


def auc(y_true, y_score) -> float:
    """Area under the ROC curve; NaN when only one class is present."""
    y_true, y_score = _check(y_true, y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def eer(y_true, y_score) -> tuple[float, float]:
    """Equal error rate and its threshold.

    The EER is read where FAR - miss rate changes sign on the ROC curve, interpolated linearly
    between the two neighbouring points.
    """
    curve = roc(y_true, y_score)
    diff = (curve["far"] - curve["miss_rate"]).to_numpy()
    # the curve starts at (FAR 0, miss 1) and ends at (FAR 1, miss 0), so i >= 1
    i = int(np.argmax(diff >= 0))  # first point with FAR >= miss rate
    d0, d1 = diff[i - 1], diff[i]
    w = 0.0 if d1 == d0 else -d0 / (d1 - d0)
    far = (1 - w) * curve["far"].iloc[i - 1] + w * curve["far"].iloc[i]
    miss = (1 - w) * curve["miss_rate"].iloc[i - 1] + w * curve["miss_rate"].iloc[i]
    return float((far + miss) / 2), float(curve["threshold"].iloc[i])


def choose_threshold(y_true, y_score, miss_rate: float | None = None) -> float:
    """Threshold chosen on validation scores, then applied unchanged to the test set.

    Default: the EER threshold. With ``miss_rate``: the highest threshold whose miss rate is at
    most that value (fewest false alarms for that share of rejected HFOs).
    """
    if miss_rate is None:
        return eer(y_true, y_score)[1]
    if not 0 <= miss_rate <= 1:
        raise ValueError("miss_rate must be between 0 and 1")
    curve = roc(y_true, y_score)
    ok = curve[curve["miss_rate"] <= miss_rate]
    return float(ok["threshold"].iloc[0])


def metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """Threshold-free (AUC, EER) and thresholded metrics for one set of candidates."""
    y_true, y_score = _check(y_true, y_score)
    accepted = y_score >= threshold
    hfo, artefact = y_true == 1, y_true == 0
    n_hfo, n_art = int(hfo.sum()), int(artefact.sum())
    rejected_artefacts = int((~accepted & artefact).sum())
    n_rejected = int((~accepted).sum())

    def rate(k, n):
        return k / n if n else float("nan")

    both = n_hfo > 0 and n_art > 0
    return {
        "n": len(y_true),
        "n_hfo": n_hfo,
        "n_artefact": n_art,
        "auc": auc(y_true, y_score),
        "eer": eer(y_true, y_score)[0] if both else float("nan"),
        "far": rate(int((accepted & artefact).sum()), n_art),
        "miss_rate": rate(int((~accepted & hfo).sum()), n_hfo),
        "accuracy": float(np.mean(accepted == hfo)),
        "artefact_precision": rate(rejected_artefacts, n_rejected),
        "artefact_recall": rate(rejected_artefacts, n_art),
    }


def report(y_true, y_score, patients, threshold: float) -> tuple[dict[str, float], pd.DataFrame]:
    """Metrics on all candidates, and one row per patient.

    Returns ``(overall, per_patient)``. ``overall`` also holds the mean over patients of each
    per-patient metric (``mean_patient_<metric>``), so that patients with many candidates do not
    dominate. Per-patient AUC and EER are NaN for a patient with a single class.
    """
    y_true, y_score = _check(y_true, y_score)
    patients = np.asarray(patients).ravel()
    if patients.shape != y_true.shape:
        raise ValueError(f"{len(y_true)} labels but {len(patients)} patients")

    overall = metrics(y_true, y_score, threshold)
    overall["threshold"] = float(threshold)
    rows = {
        p: metrics(y_true[patients == p], y_score[patients == p], threshold)
        for p in sorted(set(patients.tolist()))
    }
    per_patient = pd.DataFrame.from_dict(rows, orient="index").rename_axis("patient")
    for col in ["auc", "eer", "far", "miss_rate", "accuracy"]:
        overall[f"mean_patient_{col}"] = float(per_patient[col].mean())
    return overall, per_patient


def reference_scores(y_true, kind: str, seed: int = 0) -> np.ndarray:
    """Scores of the reference baselines that every model must beat.

    ``"always_hfo"``: every candidate accepted (about 80 % accuracy on our data).
    ``"random"``: uniform random scores (AUC about 0.5).
    """
    n = len(np.asarray(y_true))
    if kind == "always_hfo":
        return np.ones(n)
    if kind == "random":
        return np.random.default_rng(seed).random(n)
    raise ValueError(f"unknown reference: {kind!r}")
