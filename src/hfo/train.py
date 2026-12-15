from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from hfo.data import ROOT, get_split, select_task
from hfo.evaluate import auc, choose_threshold, report
from hfo.models import build_model
from hfo.preprocess import PROCESSED_DIR, load_processed
from hfo.tfr import KINDS, load_tfr, normalise_images

RUNS_DIR = ROOT / "runs"
DEFAULTS = {
    "model": "small_cnn1d",
    "input": "wave",
    "model_args": {},
    "band": "hfo",
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-3,
    "patience": 5,
    "max_shift": 0,
    "seed": 0,
    "task": "artefact",
}


def load_config(path) -> dict:
    cfg = {**DEFAULTS, **(yaml.safe_load(Path(path).read_text()) or {})}
    cfg.setdefault("name", Path(path).stem)
    return cfg


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def subset_mask(meta: pd.DataFrame, fraction: float, seed: int = 0) -> np.ndarray:
    keep = np.zeros(len(meta), dtype=bool)
    if fraction >= 1:
        keep[:] = True
        return keep
    rng = np.random.default_rng(seed)
    for idx in meta.groupby(["set", "label"]).indices.values():
        n = max(1, round(len(idx) * fraction))
        keep[rng.choice(idx, n, replace=False)] = True
    return keep


def split_sets(meta: pd.DataFrame, fold: int | None) -> dict[str, np.ndarray]:
    dev = (meta["set"] != "test").to_numpy()
    if fold is None:
        return {"train": dev, "test": ~dev}
    held = (meta["fold"] == fold).fillna(False).to_numpy(dtype=bool)
    return {"train": dev & ~held, "val": held}


def predict(net: nn.Module, X: torch.Tensor, device, batch_size: int = 512) -> torch.Tensor:
    net.eval()
    with torch.no_grad():
        return torch.cat(
            [net(X[i : i + batch_size].to(device))[0].cpu() for i in range(0, len(X), batch_size)]
        )


def embed(net: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    T = torch.from_numpy(X[:, None].astype(np.float32))
    net.eval()
    with torch.no_grad():
        return torch.cat(
            [net(T[i : i + batch_size])[1] for i in range(0, len(T), batch_size)]
        ).numpy()


def load_run(run_dir) -> tuple[nn.Module, dict]:
    cfg = {**DEFAULTS, **yaml.safe_load((Path(run_dir) / "config.yaml").read_text())}
    net = build_model(cfg["model"], **cfg["model_args"])
    net.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return net.eval(), cfg


def train(cfg: dict, X: np.ndarray, y: np.ndarray, sets: dict, device) -> tuple:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    T = torch.from_numpy(X[:, None].astype(np.float32))
    Y = torch.from_numpy(y.astype(np.float32))
    tr = torch.from_numpy(np.flatnonzero(sets["train"]))
    val = sets.get("val")
    n_hfo = int(y[sets["train"]].sum())
    pos_weight = (len(tr) - n_hfo) / max(n_hfo, 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    net = build_model(cfg["model"], **cfg["model_args"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])

    history, best = [], {"auc": -np.inf, "epoch": 0, "state": None}
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        total = 0.0
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), cfg["batch_size"]):
            ix = perm[i : i + cfg["batch_size"]]
            batch = T[ix]
            if cfg["max_shift"]:
                shift = int(rng.integers(-cfg["max_shift"], cfg["max_shift"] + 1))
                batch = torch.roll(batch, shifts=shift, dims=-1)
            logits, _ = net(batch.to(device))
            loss = loss_fn(logits, Y[ix].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        row = {"epoch": epoch, "train_loss": total / len(perm)}
        if val is not None:
            logits = predict(net, T[val], device)
            row["val_loss"] = loss_fn(logits.to(device), Y[val].to(device)).item()
            row["val_auc"] = auc(y[val], logits.numpy())
            if row["val_auc"] > best["auc"]:
                best = {
                    "auc": row["val_auc"],
                    "epoch": epoch,
                    "state": copy.deepcopy(net.state_dict()),
                }
            elif epoch - best["epoch"] >= cfg["patience"]:
                history.append(row)
                break
        history.append(row)
    if best["state"] is not None:
        net.load_state_dict(best["state"])
    best_epoch = best["epoch"] or len(history)
    return net, pd.DataFrame(history), best_epoch


def plot_curves(history: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    has_val = "val_auc" in history
    fig, axes = plt.subplots(
        1, 2 if has_val else 1, figsize=(8 if has_val else 4, 3), squeeze=False
    )
    ax = axes[0, 0]
    ax.plot(history["epoch"], history["train_loss"], color="#257de0", label="train")
    if has_val:
        ax.plot(history["epoch"], history["val_loss"], color="#f47230", label="validation")
        axes[0, 1].plot(history["epoch"], history["val_auc"], color="#f47230")
        axes[0, 1].set_xlabel("epoch")
        axes[0, 1].set_ylabel("validation AUC")
    ax.set_xlabel("epoch")
    ax.set_ylabel("weighted BCE loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_input(cfg: dict, processed_dir=PROCESSED_DIR) -> tuple[np.ndarray, pd.DataFrame]:
    if cfg["input"] == "wave":
        return load_processed(cfg["band"], processed_dir)
    if cfg["input"] in KINDS:
        S, meta, _ = load_tfr(cfg["input"], cfg["band"], processed_dir)
        return normalise_images(S), meta
    raise ValueError(f"input must be 'wave' or one of {KINDS}, not {cfg['input']!r}")


def run(
    cfg: dict,
    fold: int | None = 0,
    subset: float = 1.0,
    threshold: float | None = None,
    out_dir=RUNS_DIR,
    processed_dir=PROCESSED_DIR,
) -> Path:
    X, meta = select_task(*load_input(cfg, processed_dir), cfg["task"])
    meta = meta.join(get_split()[["set", "fold"]], on="recording")
    keep = subset_mask(meta, subset, cfg["seed"])
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    y = meta["label"].to_numpy()
    sets = split_sets(meta, fold)
    device = pick_device()

    start = time.time()
    net, history, best_epoch = train(cfg, X, y, sets, device)
    wall_time = time.time() - start

    name = "final" if fold is None else f"fold{fold}"
    out = Path(out_dir) / f"{cfg['name']}_{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    eval_set = "test" if fold is None else "val"
    m = sets[eval_set]
    T = torch.from_numpy(X[m][:, None].astype(np.float32))
    scores = torch.sigmoid(predict(net, T, device)).numpy()
    if threshold is not None:
        source = "given"
    elif fold is None:
        threshold, source = 0.5, "default 0.5, pass the threshold from the CV folds"
    else:
        threshold, source = choose_threshold(y[m], scores), "EER on this validation fold"
    overall, per_patient = report(y[m], scores, meta.loc[m, "patient"], threshold)

    run_cfg = {**cfg, "fold": fold, "subset": subset, "device": str(device)}
    (out / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    history.to_csv(out / "history.csv", index=False)
    per_patient.to_csv(out / "per_patient.csv")
    meta.loc[m, ["recording", "patient", "label"]].assign(score=scores).to_csv(
        out / f"scores_{eval_set}.csv", index=False
    )
    if fold is not None:
        test = (meta["set"] == "test").to_numpy()
        T = torch.from_numpy(X[test][:, None].astype(np.float32))
        meta.loc[test, ["recording", "patient", "label"]].assign(
            score=torch.sigmoid(predict(net, T, device)).numpy()
        ).to_csv(out / "scores_test.csv", index=False)
    summary = {
        "eval_set": eval_set,
        "n_train": int(sets["train"].sum()),
        "best_epoch": int(best_epoch),
        "wall_time_s": round(wall_time, 1),
        "threshold_source": source,
        "metrics": overall,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(net.state_dict(), out / "best.pt")
    plot_curves(history, out / "curves.png")
    return out


def cv(cfg: dict, subset: float = 1.0, out_dir=RUNS_DIR, processed_dir=PROCESSED_DIR) -> Path:
    out = Path(out_dir) / f"{cfg['name']}_cv_{datetime.now():%Y%m%d-%H%M%S}"
    folds = sorted(int(k) for k in get_split()["fold"].dropna().unique())
    runs = [run(cfg, k, subset, out_dir=out, processed_dir=processed_dir) for k in folds]
    fold_summaries = [json.loads((r / "metrics.json").read_text()) for r in runs]
    oof = pd.concat(pd.read_csv(r / "scores_val.csv") for r in runs)
    threshold = choose_threshold(oof["label"], oof["score"])
    epochs = int(np.median([s["best_epoch"] for s in fold_summaries]))
    final = run({**cfg, "epochs": epochs}, None, subset, threshold, out, processed_dir)
    tests = [pd.read_csv(r / "scores_test.csv") for r in runs]
    ensemble = tests[0].assign(score=np.mean([t["score"].to_numpy() for t in tests], axis=0))
    ens_metrics, ens_per_patient = report(
        ensemble["label"], ensemble["score"], ensemble["patient"], threshold
    )
    summary = {
        "seed": cfg["seed"],
        "folds": {k: s["metrics"]["auc"] for k, s in zip(folds, fold_summaries, strict=True)},
        "oof_auc": auc(oof["label"], oof["score"]),
        "threshold": threshold,
        "final_epochs": epochs,
        "test": json.loads((final / "metrics.json").read_text())["metrics"],
        "test_ensemble": ens_metrics,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    oof.to_csv(out / "scores_oof.csv", index=False)
    ensemble.to_csv(out / "scores_test_ensemble.csv", index=False)
    ens_per_patient.to_csv(out / "per_patient_ensemble.csv")
    return out


def done_seeds(name: str, out_dir=RUNS_DIR) -> set[int]:
    seeds = set()
    for path in Path(out_dir).glob(f"{name}_cv_*/summary.json"):
        summary = json.loads(path.read_text())
        if "test_ensemble" in summary:
            seeds.add(summary["seed"])
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--subset", type=float, default=1.0)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.cv:
        skip = done_seeds(cfg["name"], args.out_dir) if args.resume else set()
        for seed in args.seeds or [cfg["seed"]]:
            if seed in skip:
                print(f"{cfg['name']} seed {seed}: already done, skipped")
                continue
            out = cv({**cfg, "seed": seed}, args.subset, args.out_dir, args.processed_dir)
            summary = json.loads((out / "summary.json").read_text())
            t, e = summary["test"], summary["test_ensemble"]
            folds = ", ".join(f"{a:.3f}" for a in summary["folds"].values())
            print(
                f"{out.name} (seed {seed}): fold AUC {folds}, out-of-fold AUC "
                f"{summary['oof_auc']:.3f}, {summary['final_epochs']} epochs; test AUC "
                f"{t['auc']:.3f}, FAR {t['far']:.3f}, miss {t['miss_rate']:.3f}; fold ensemble "
                f"AUC {e['auc']:.3f}, FAR {e['far']:.3f}, miss {e['miss_rate']:.3f}"
            )
        return
    fold = None if args.final else args.fold
    out = run(cfg, fold, args.subset, args.threshold, args.out_dir, args.processed_dir)
    summary = json.loads((out / "metrics.json").read_text())
    m = summary["metrics"]
    print(
        f"{out.name}: {summary['eval_set']} AUC {m['auc']:.3f}, EER {m['eer']:.3f}, "
        f"best epoch {summary['best_epoch']}, {summary['wall_time_s']} s"
    )


if __name__ == "__main__":
    main()
