from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hfo.train import DEFAULTS, RUNS_DIR

METRICS = ["auc", "eer", "far", "miss_rate"]


def collect(runs_dir=RUNS_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(runs_dir).glob("*_cv_*/summary.json")):
        final = next(path.parent.glob("*_final_*/config.yaml"), None)
        if final is None:
            continue
        s = json.loads(path.read_text())
        cfg = {**DEFAULTS, **yaml.safe_load(final.read_text())}
        args = cfg["model_args"]
        folds = list(s["folds"].values())
        wall = sum(
            json.loads(m.read_text())["wall_time_s"] for m in path.parent.glob("*/metrics.json")
        )
        row = {
            "run": path.parent.name,
            "name": cfg["name"],
            "task": cfg["task"],
            "model": cfg["model"],
            "input": cfg["input"],
            "band": cfg["band"],
            "lr": cfg["lr"],
            "dropout": args.get("dropout"),
            "channels": "/".join(str(c) for c in np.atleast_1d(args.get("channels", []))),
            "seed": cfg["seed"],
            "subset": cfg.get("subset", 1.0),
            "fold_auc_mean": float(np.mean(folds)),
            "fold_auc_std": float(np.std(folds, ddof=1)),
            "oof_auc": s["oof_auc"],
            "threshold": s["threshold"],
            "final_epochs": s["final_epochs"],
            "device": cfg.get("device"),
            "hours": wall / 3600,
        }
        for key in ["test", "test_ensemble"]:
            for m in METRICS:
                row[f"{key}_{m}"] = s.get(key, {}).get(m, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def by_config(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "model", "input", "band", "lr", "dropout", "channels"]
    full = results[results["subset"] >= 1].drop_duplicates([*keys, "seed"], keep="last")
    return (
        full.groupby(keys, dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            oof_auc=("oof_auc", "mean"),
            oof_auc_std=("oof_auc", "std"),
            fold_auc=("fold_auc_mean", "mean"),
            epochs=("final_epochs", "median"),
        )
        .sort_values("oof_auc", ascending=False)
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir", type=Path, nargs="?", default=RUNS_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    results = collect(args.runs_dir)
    out = args.out or args.runs_dir / "results.csv"
    results.to_csv(out, index=False)
    hours = results.groupby("device")["hours"].sum()
    print(f"{len(results)} cross-validation runs -> {out}")
    print("hours by device: " + ", ".join(f"{d} {h:.2f}" for d, h in hours.items()))
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(by_config(results).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
