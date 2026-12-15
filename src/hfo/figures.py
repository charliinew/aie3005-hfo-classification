from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hfo import baseline
from hfo.data import ROOT, get_split
from hfo.evaluate import auc, roc
from hfo.preprocess import PROCESSED_DIR, load_processed
from hfo.train import RUNS_DIR

BANDS = ("hfo", "broad")
CNNS = ("cnn1d", "cnn2d_stft", "cnn2d_cwt")
TUNED = {"cnn1d_tuned": "cnn1d_hfo_lr0.003_do0.5_w2"}
NAMES = {
    ("cnn1d", "hfo"): "cnn1d_hfo_lr0.001_do0.3_w1",
    ("cnn2d_cwt", "hfo"): "cnn2d_cwt_hfo_lr0.001_do0.3_w1",
}
LABELS = {
    "baseline": "Baseline (band powers + LR)",
    "cnn1d": "CNN 1D",
    "cnn1d_tuned": "CNN 1D, tuned (#19)",
    "cnn2d_stft": "CNN 2D, STFT",
    "cnn2d_cwt": "CNN 2D, CWT",
}
COLORS = {
    "baseline": "#999999",
    "cnn1d": "#257de0",
    "cnn1d_tuned": "#0b4f9c",
    "cnn2d_stft": "#2ca58d",
    "cnn2d_cwt": "#f47230",
}
FIG_DIR = ROOT / "docs" / "figures"
TABLE_DIR = ROOT / "docs" / "tables"
COLUMNS = ["fold_auc", "oof_auc", "test_auc", "test_eer", "test_far", "test_miss_rate"]


def run_device(cv_dir: Path) -> str | None:
    config = next(cv_dir.glob("*_final_*/config.yaml"), None)
    return yaml.safe_load(config.read_text()).get("device") if config else None


def cv_runs(name: str, runs_dir=RUNS_DIR, device: str | None = None) -> dict[int, Path]:
    pattern = re.compile(rf"^{re.escape(name)}_cv_\d{{8}}-\d{{6}}$")
    found = {}
    for d in sorted(Path(runs_dir).glob(f"{name}_cv_*")):
        if not pattern.match(d.name) or not (d / "summary.json").exists():
            continue
        if device is not None and run_device(d) != device:
            continue
        s = json.loads((d / "summary.json").read_text())
        if "test_ensemble" in s:
            found[s["seed"]] = d
    return dict(sorted(found.items()))


def _std(values) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def cnn_row(runs: dict[int, Path]) -> dict:
    s = [json.loads((d / "summary.json").read_text()) for d in runs.values()]
    folds = [a for x in s for a in x["folds"].values()]
    values = {
        "fold_auc": folds,
        "oof_auc": [x["oof_auc"] for x in s],
        "test_auc": [x["test_ensemble"]["auc"] for x in s],
        "test_eer": [x["test_ensemble"]["eer"] for x in s],
        "test_far": [x["test_ensemble"]["far"] for x in s],
        "test_miss_rate": [x["test_ensemble"]["miss_rate"] for x in s],
    }
    row = {"seeds": len(s)}
    for k, v in values.items():
        row[k], row[f"{k}_std"] = float(np.mean(v)), _std(v)
    return row


def baseline_row(r: dict) -> dict:
    t = r["test"]
    row = {
        "seeds": 1,
        "fold_auc": float(r["cv"]["auc"].mean()),
        "fold_auc_std": _std(r["cv"]["auc"]),
        "oof_auc": auc(r["oof"]["label"], r["oof"]["score"]),
        "test_auc": t["auc"],
        "test_eer": t["eer"],
        "test_far": t["far"],
        "test_miss_rate": t["miss_rate"],
    }
    return row | {f"{k}_std": 0.0 for k in COLUMNS if k != "fold_auc"}


def collect_scores(
    bands=BANDS,
    cnns=CNNS,
    tuned=TUNED,
    names=NAMES,
    device: str | None = "cuda",
    runs_dir=RUNS_DIR,
    processed_dir=PROCESSED_DIR,
) -> tuple[pd.DataFrame, dict]:
    rows, scores = {}, {}
    _, meta = load_processed(bands[0], processed_dir)
    meta = meta.join(get_split()[["set"]], on="recording")
    test_rows = meta.loc[meta["set"] == "test", ["recording", "patient", "label"]]
    for band in bands:
        r = baseline.run(band, processed_dir)
        rows["baseline", band] = baseline_row(r)
        test = test_rows.assign(score=r["test_score"])
        scores["baseline", band] = {"oof": r["oof"], "test": test, "points": [r["test"]]}
    runs_names = {(m, b): names.get((m, b), f"{m}_{b}") for m in cnns for b in bands}
    runs_names |= {(m, "hfo"): name for m, name in tuned.items() if "hfo" in bands}
    for key, name in runs_names.items():
        runs = cv_runs(name, runs_dir, device)
        if not runs:
            continue
        rows[key] = cnn_row(runs)
        oof = [pd.read_csv(d / "scores_oof.csv") for d in runs.values()]
        ens = [pd.read_csv(d / "scores_test_ensemble.csv") for d in runs.values()]
        scores[key] = {
            "oof": oof[0].assign(score=np.mean([o["score"] for o in oof], axis=0)),
            "test": ens[0].assign(score=np.mean([e["score"] for e in ens], axis=0)),
            "points": [
                json.loads((d / "summary.json").read_text())["test_ensemble"] for d in runs.values()
            ],
        }
    table = pd.DataFrame(rows).T
    table.index.names = ["model", "band"]
    order = {v: i for i, v in enumerate([*LABELS, *BANDS])}
    table = table.sort_index(key=lambda idx: idx.map(order))
    return table, scores


def best_bands(table: pd.DataFrame) -> dict[str, str]:
    return {
        model: g["oof_auc"].astype(float).idxmax()[1]
        for model, g in table.groupby(level="model", sort=False)
    }


def markdown(table: pd.DataFrame) -> str:
    head = ["Model", "Band", "Seeds", "Fold AUC", "OOF AUC", "Test AUC", "Test EER", "FAR", "Miss"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (model, band), r in table.iterrows():
        cells = [LABELS.get(model, model), band, str(int(r["seeds"]))]
        for k in COLUMNS:
            value = f"{r[k]:.3f}"
            cells.append(
                f"{value} ± {r[f'{k}_std']:.3f}" if r["seeds"] > 1 or k == "fold_auc" else value
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_roc(scores: dict, bands: dict[str, str], path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, xmax in zip(axes, [1.0, 0.2], strict=True):
        for model, band in bands.items():
            s = scores[model, band]
            curve = roc(s["test"]["label"], s["test"]["score"])
            a = auc(s["test"]["label"], s["test"]["score"])
            ax.plot(
                curve["far"],
                curve["tpr"],
                color=COLORS[model],
                linewidth=1.2,
                label=f"{LABELS[model]}, {band} (AUC {a:.3f})",
            )
            for p in s["points"]:
                ax.plot(p["far"], 1 - p["miss_rate"], "o", color=COLORS[model], markersize=4)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0 if xmax == 1 else 0.8, 1.0)
        ax.set_xlabel("false-alarm rate (artefacts accepted)")
        ax.grid(color="#e5e5e5", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("HFO detection rate")
    axes[0].set_title("Test set, 12 patients", loc="left", fontsize=10)
    axes[1].set_title("Zoom; dots: threshold from out-of-fold scores", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bands(table: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    models = [
        m
        for m in dict.fromkeys(table.index.get_level_values("model"))
        if m in CNNS or m == "baseline"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, metric, title in zip(
        axes,
        ["oof_auc", "test_auc"],
        ["Out-of-fold (17 patients)", "Test (12 patients)"],
        strict=True,
    ):
        for i, model in enumerate(models):
            for j, (band, marker) in enumerate(zip(BANDS, ["o", "s"], strict=True)):
                if (model, band) not in table.index:
                    continue
                r = table.loc[(model, band)]
                ax.errorbar(
                    i + (j - 0.5) * 0.25,
                    r[metric],
                    yerr=r[f"{metric}_std"],
                    marker=marker,
                    color=COLORS[model],
                    mfc="white" if band == "broad" else COLORS[model],
                    capsize=3,
                    linestyle="none",
                    label=band if i == 0 else None,
                )
        ax.set_xticks(
            range(len(models)),
            [LABELS[m].split(" (")[0] for m in models],
            fontsize=8,
        )
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUC (mean ± std over seeds)")
    axes[0].legend(
        frameon=False, fontsize=8, title="band (filled: HFO, open: broad)", title_fontsize=7
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def per_patient(scores: dict, bands: dict[str, str], processed_dir=PROCESSED_DIR) -> pd.DataFrame:
    _, meta = load_processed("hfo", processed_dir)
    meta = meta.join(get_split()[["set"]], on="recording")
    info = meta.groupby("patient").agg(
        group=("group", "first"),
        set=("set", "first"),
        n_artefact=("label", lambda s: int((s == 0).sum())),
    )
    for model, band in bands.items():
        s = pd.concat([scores[model, band]["oof"], scores[model, band]["test"]])
        info[model] = s.groupby("patient").apply(
            lambda g: auc(g["label"], g["score"]), include_groups=False
        )
    info["mean"] = info[list(bands)].mean(axis=1)
    return info.sort_values(["group", "mean"]).drop(columns="mean")


def plot_per_patient(table: pd.DataFrame, bands: dict[str, str], path) -> None:
    import matplotlib.pyplot as plt

    models = list(bands)
    values = table[models].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.2 * len(models) + 3, 0.26 * len(table) + 1))
    im = ax.imshow(values, cmap="viridis", vmin=0.8, vmax=1.0, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=6,
            color="white" if v < 0.93 else "black",
        )
    ax.set_xticks(
        range(len(models)),
        [f"{LABELS[m].split(' (')[0]}, {bands[m]}" for m in models],
        fontsize=7,
        rotation=20,
    )
    rows = [f"{p} ({r.group}, {r.n_artefact} art., {r.set})" for p, r in table.iterrows()]
    ax.set_yticks(range(len(table)), rows, fontsize=6)
    ax.set_title(
        "Patient AUC (CV patients: out-of-fold; test: fold ensemble)", loc="left", fontsize=9
    )
    fig.colorbar(im, ax=ax, fraction=0.04, label="AUC")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=RUNS_DIR)
    parser.add_argument("--processed-dir", default=PROCESSED_DIR)
    parser.add_argument("--fig-dir", default=FIG_DIR)
    parser.add_argument("--table-dir", default=TABLE_DIR)
    args = parser.parse_args()
    fig_dir, table_dir = Path(args.fig_dir), Path(args.table_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    table, scores = collect_scores(runs_dir=args.runs_dir, processed_dir=args.processed_dir)
    table.to_csv(table_dir / "results.csv", float_format="%.4f")
    (table_dir / "results.md").write_text(markdown(table))
    bands = best_bands(table)
    plot_roc(scores, bands, fig_dir / "final_roc.png")
    plot_bands(table, fig_dir / "final_bands.png")
    plot_per_patient(
        per_patient(scores, bands, args.processed_dir), bands, fig_dir / "final_per_patient.png"
    )
    print(markdown(table))
    print(
        "best band per model (out-of-fold AUC): " + ", ".join(f"{m} {b}" for m, b in bands.items())
    )


if __name__ == "__main__":
    main()
