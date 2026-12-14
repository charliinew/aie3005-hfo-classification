from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hfo import FS
from hfo.data import N_FOLDS, ROOT, TASKS, get_split, select_task
from hfo.evaluate import auc, choose_threshold, eer, reference_scores, report, roc
from hfo.preprocess import BANDS, PROCESSED_DIR, load_processed

RUNS_DIR = ROOT / "runs" / "baseline"
FIG_DIR = ROOT / "docs" / "figures"
POWER_BANDS = {"1-30": (1, 30), "30-80": (30, 80), "80-250": (80, 250), "250-450": (250, 450)}
COLORS = {"hfo": "#257de0", "broad": "#f47230"}


# from H05 estimate_noise_psd, applied to the whole window
def welch_psd(x, fs, nperseg=256):
    f, p = sig.welch(
        x, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend=False, axis=-1
    )
    return f, p


def features(X: np.ndarray, fs: int = FS) -> pd.DataFrame:
    f, p = welch_psd(X, fs)
    inside = (f >= 1) & (f <= 450)
    total = p[:, inside].sum(axis=1)
    cols = {}
    for name, (lo, hi) in POWER_BANDS.items():
        power = p[:, (f >= lo) & (f < hi)].sum(axis=1)
        cols[f"log rel. power {name} Hz"] = np.log10(power / total + 1e-12)
    cols["peak frequency"] = f[inside][p[:, inside].argmax(axis=1)]
    cols["log line length"] = np.log10(np.abs(np.diff(X, axis=1)).sum(axis=1))
    cols["kurtosis"] = kurtosis(X, axis=1)
    return pd.DataFrame(cols)


def model(C: float = 1.0):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    )


def out_of_fold(F: pd.DataFrame, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    scores = np.empty(len(y))
    for k in np.unique(fold):
        held = fold == k
        scores[held] = model().fit(F[~held], y[~held]).predict_proba(F[held])[:, 1]
    return scores


def run(band: str, processed_dir=PROCESSED_DIR, task: str = "artefact") -> dict:
    X, meta = select_task(*load_processed(band, processed_dir), task)
    meta = meta.join(get_split()[["set", "fold"]], on="recording")
    F = features(X)
    y = meta["label"].to_numpy()
    dev = (meta["set"] != "test").to_numpy()
    fold = meta.loc[dev, "fold"].to_numpy(dtype=int)

    oof = out_of_fold(F[dev], y[dev], fold)
    threshold = choose_threshold(y[dev], oof)
    cv = pd.DataFrame(
        {
            k: {"auc": auc(y[dev][m], oof[m]), "eer": eer(y[dev][m], oof[m])[0]}
            for k in range(N_FOLDS)
            for m in [fold == k]
        }
    ).T

    final = model().fit(F[dev], y[dev])
    test_score = final.predict_proba(F[~dev])[:, 1]
    overall, per_patient = report(y[~dev], test_score, meta.loc[~dev, "patient"], threshold)
    coefs = pd.Series(final[-1].coef_[0], index=F.columns)
    return {
        "band": band,
        "cv": cv,
        "threshold": threshold,
        "test": overall,
        "per_patient": per_patient,
        "coefficients": coefs,
        "test_y": y[~dev],
        "test_score": test_score,
        "oof": meta.loc[dev, ["recording", "patient", "label"]].assign(score=oof),
    }


def summary(results: list[dict]) -> pd.DataFrame:
    rows = {}
    for r in results:
        t = r["test"]
        rows[r["band"]] = {
            "cv_auc": r["cv"]["auc"].mean(),
            "cv_auc_std": r["cv"]["auc"].std(),
            "cv_eer": r["cv"]["eer"].mean(),
            "test_auc": t["auc"],
            "test_eer": t["eer"],
            "test_far": t["far"],
            "test_miss_rate": t["miss_rate"],
            "test_accuracy": t["accuracy"],
            "mean_patient_auc": t["mean_patient_auc"],
        }
    y = results[0]["test_y"]
    for kind in ["always_hfo", "random"]:
        s = reference_scores(y, kind)
        rows[kind] = {"test_auc": auc(y, s), "test_accuracy": float(np.mean((s >= 0.5) == y))}
    return pd.DataFrame(rows).T


def plot_roc(results: list[dict], path=FIG_DIR / "baseline_roc.png") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle=":", label="random")
    for r in results:
        curve = roc(r["test_y"], r["test_score"])
        t = r["test"]
        label = f"{r['band']} (AUC {t['auc']:.2f})"
        ax.plot(curve["far"], curve["tpr"], color=COLORS[r["band"]], linewidth=2, label=label)
        ax.plot(t["far"], 1 - t["miss_rate"], "o", color=COLORS[r["band"]], markersize=8)
    ax.set_xlabel("false-alarm rate (artefacts accepted)")
    ax.set_ylabel("1 - miss rate (HFOs accepted)")
    ax.set_title("Baseline, test set (dot: threshold from CV)", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(results: list[dict], path=FIG_DIR / "baseline_coefficients.png") -> None:
    import matplotlib.pyplot as plt

    names = results[0]["coefficients"].index
    y = np.arange(len(names))
    h = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, r in enumerate(results):
        ax.barh(
            y + (i - (len(results) - 1) / 2) * h,
            r["coefficients"][names],
            height=h * 0.9,
            color=COLORS[r["band"]],
            label=r["band"],
        )
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("coefficient on standardised feature (> 0: towards HFO)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save(results: list[dict], table: pd.DataFrame, out_dir=RUNS_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "summary.csv")
    for r in results:
        r["per_patient"].to_csv(out_dir / f"per_patient_{r['band']}.csv")
        r["cv"].to_csv(out_dir / f"cv_{r['band']}.csv")
        info = {k: r[k] for k in ["band", "threshold", "test"]}
        info["coefficients"] = r["coefficients"].to_dict()
        (out_dir / f"results_{r['band']}.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--task", choices=TASKS, default="artefact")
    args = parser.parse_args()

    results = [run(band, args.processed_dir, args.task) for band in BANDS]
    table = summary(results)
    default_dir = (
        RUNS_DIR if args.task == "artefact" else RUNS_DIR.with_name(f"baseline_{args.task}")
    )
    save(results, table, args.out_dir or default_dir)
    if args.task == "artefact":
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_roc(results)
        plot_coefficients(results)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(table)


if __name__ == "__main__":
    main()
