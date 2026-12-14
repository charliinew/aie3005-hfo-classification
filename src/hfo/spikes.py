from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
import torch

from hfo.baseline import features
from hfo.baseline import model as baseline_model
from hfo.data import ROOT
from hfo.evaluate import auc
from hfo.preprocess import CROP_SAMPLES, PROCESSED_DIR, bandpass_sos, notch_sos, zscore
from hfo.train import RUNS_DIR, load_config, pick_device, predict, train

FALACH_DIR = ROOT / "data" / "raw" / "falach" / "ieeg_ieds_bids"
CONTACT = re.compile(r"^([RL][A-Z]+?)(\d+)$")


def read_edf(path) -> tuple[np.ndarray, list[str], float]:
    raw = Path(path).read_bytes()
    n_records = int(raw[236:244])
    duration = float(raw[244:252])
    ns = int(raw[252:256])

    def field(offset, width):
        return [
            raw[offset + i * width : offset + (i + 1) * width].decode().strip() for i in range(ns)
        ]

    o = 256
    labels = field(o, 16)
    o += ns * (16 + 80 + 8)
    pmin = np.array(field(o, 8), float)
    pmax = np.array(field(o + ns * 8, 8), float)
    dmin = np.array(field(o + ns * 16, 8), float)
    dmax = np.array(field(o + ns * 24, 8), float)
    o += ns * (32 + 80)
    per_record = np.array(field(o, 8), int)
    header = int(raw[184:192])
    data = np.frombuffer(raw, "<i2", count=n_records * per_record.sum(), offset=header)
    data = data.reshape(n_records, per_record.sum())
    bounds = np.concatenate([[0], np.cumsum(per_record)])
    gain = (pmax - pmin) / (dmax - dmin)
    keep = [i for i in range(ns) if labels[i] != "EDF Annotations"]
    if len({per_record[i] for i in keep}) != 1:
        raise ValueError("channels with different sampling rates are not supported")
    signals = [
        (data[:, bounds[i] : bounds[i + 1]].ravel() - dmin[i]) * gain[i] + pmin[i] for i in keep
    ]
    return np.vstack(signals), [labels[i] for i in keep], per_record[keep[0]] / duration


def edf_path(subject: str, root=FALACH_DIR) -> Path:
    return next(Path(root).glob(f"{subject}/**/{subject}_task-sleep_ieeg.edf"))


def events(subject: str, root=FALACH_DIR) -> pd.DataFrame:
    path = Path(root) / "derivatives" / f"{subject}_task-sleep_events_interpretation.tsv"
    df = pd.read_csv(path, sep="\t")
    df["chans"] = df["chans"].fillna("").str.split()
    return df


def referential(labels: list[str]) -> list[int]:
    return [i for i, label in enumerate(labels) if CONTACT.match(label)]


def subjects(root=FALACH_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(root).glob("derivatives/sub-*_events_interpretation.tsv")):
        subject = path.name.split("_")[0]
        ev = events(subject, root)
        contacts = [int(m.group(2)) for c in ev["chans"].sum() if (m := CONTACT.match(c))]
        rows.append(
            {
                "subject": subject,
                "site": "UCLA" if int(subject[4:]) >= 10 else "TASMC",
                "events": len(ev),
                "max_contact": max(contacts, default=0),
            }
        )
    return pd.DataFrame(rows).set_index("subject")


FULL_MONTAGE = tuple(f"sub-{i}" for i in range(16, 26))
TEST = ("sub-19", "sub-21", "sub-25")
NOTCH_60 = tuple(float(f) for f in range(60, 480, 60))
NEG_PER_POS = 5
GUARD_S = 1.0
OUT_NAME = "falach"


def filter_channels(X: np.ndarray, fs: float) -> np.ndarray:
    sos = np.concatenate([notch_sos(NOTCH_60, fs=fs), bandpass_sos("broad", fs=fs)])
    return sig.sosfiltfilt(sos, X.astype(np.float64), axis=-1)


def windows(subject: str, root=FALACH_DIR, ratio: int = NEG_PER_POS, seed: int = 0):
    X, labels, fs = read_edf(edf_path(subject, root))
    ref = referential(labels)
    names = [labels[i] for i in ref]
    X = filter_channels(X[ref], fs)
    index = {name: i for i, name in enumerate(names)}
    half, n = CROP_SAMPLES // 2, X.shape[1]
    rows, marked = [], {i: [] for i in range(len(names))}
    ev = events(subject, root)
    for t, chans in zip(ev["time_in_sec"], ev["chans"], strict=True):
        c = round(t * fs)
        for ch in chans:
            if ch in index:
                marked[index[ch]].append(c)
                if half <= c <= n - half:
                    rows.append((index[ch], c, 1))
    rng = np.random.default_rng(seed)
    guard = GUARD_S * fs
    n_pos = len(rows)
    while len(rows) < n_pos * (1 + ratio):
        ch, c = int(rng.integers(len(names))), int(rng.integers(half, n - half))
        if all(abs(c - m) >= guard for m in marked[ch]):
            rows.append((ch, c, 0))
    W = np.stack([X[ch, c - half : c + half] for ch, c, _ in rows])
    meta = pd.DataFrame(
        {
            "subject": subject,
            "channel": [names[ch] for ch, _, _ in rows],
            "time_s": [c / fs for _, c, _ in rows],
            "label": [label for _, _, label in rows],
        }
    )
    return zscore(W).astype(np.float32), meta


def build(subjects=FULL_MONTAGE, root=FALACH_DIR, out_dir=PROCESSED_DIR) -> Path:
    parts = [windows(s, root) for s in subjects]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{OUT_NAME}_X.npy", np.concatenate([p[0] for p in parts]))
    pd.concat([p[1] for p in parts], ignore_index=True).to_parquet(
        out_dir / f"{OUT_NAME}_meta.parquet"
    )
    return out_dir


def load(out_dir=PROCESSED_DIR) -> tuple[np.ndarray, pd.DataFrame]:
    out_dir = Path(out_dir)
    meta = pd.read_parquet(out_dir / f"{OUT_NAME}_meta.parquet")
    meta["set"] = np.where(meta["subject"].isin(TEST), "test", "dev")
    return np.load(out_dir / f"{OUT_NAME}_X.npy"), meta


def baseline_scores(X: np.ndarray, meta: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    F = features(X)
    y = meta["label"].to_numpy()
    dev = (meta["set"] == "dev").to_numpy()
    oof = pd.Series(np.nan, index=meta.index)
    for s in meta.loc[dev, "subject"].unique():
        held = (meta["subject"] == s).to_numpy()
        fit = baseline_model().fit(F[dev & ~held], y[dev & ~held])
        oof[held] = fit.predict_proba(F[held])[:, 1]
    test = baseline_model().fit(F[dev], y[dev]).predict_proba(F[~dev])[:, 1]
    return oof[dev], test


def cnn_scores(X: np.ndarray, meta: pd.DataFrame, cfg: dict, device) -> dict:
    y = meta["label"].to_numpy()
    dev = (meta["set"] == "dev").to_numpy()
    T = torch.from_numpy(X[~dev][:, None].astype(np.float32))
    oof = pd.Series(np.nan, index=meta.index)
    fold_test, epochs = [], []
    for s in meta.loc[dev, "subject"].unique():
        held = (meta["subject"] == s).to_numpy()
        net, _, best = train(cfg, X, y, {"train": dev & ~held, "val": held}, device)
        V = torch.from_numpy(X[held][:, None].astype(np.float32))
        oof[held] = torch.sigmoid(predict(net, V, device)).numpy()
        fold_test.append(torch.sigmoid(predict(net, T, device)).numpy())
        epochs.append(best)
    final_cfg = {**cfg, "epochs": int(np.median(epochs))}
    net, _, _ = train(final_cfg, X, y, {"train": dev}, device)
    return {
        "oof": oof[dev],
        "final": torch.sigmoid(predict(net, T, device)).numpy(),
        "ensemble": np.mean(fold_test, axis=0),
        "epochs": final_cfg["epochs"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "cnn1d_broad.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args()

    if args.rebuild or not (args.processed_dir / f"{OUT_NAME}_X.npy").exists():
        build(out_dir=args.processed_dir)
    X, meta = load(args.processed_dir)
    dev = (meta["set"] == "dev").to_numpy()
    y = meta["label"].to_numpy()
    out = args.out_dir / f"{OUT_NAME}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    oof = meta[dev].copy()
    test = meta[~dev].copy()
    oof["baseline"], test["baseline"] = baseline_scores(X, meta)
    cfg = load_config(args.config)
    device = pick_device()
    epochs = {}
    for seed in args.seeds:
        r = cnn_scores(X, meta, {**cfg, "seed": seed}, device)
        oof[f"cnn1d s{seed}"] = r["oof"]
        test[f"cnn1d final s{seed}"] = r["final"]
        test[f"cnn1d ensemble s{seed}"] = r["ensemble"]
        epochs[seed] = r["epochs"]
    oof.to_csv(out / "scores_oof.csv", index=False)
    test.to_csv(out / "scores_test.csv", index=False)
    summary = {
        "windows": {"dev": int(dev.sum()), "test": int((~dev).sum()), "spikes": int(y.sum())},
        "final_epochs": epochs,
        "oof_auc": {c: auc(oof["label"], oof[c]) for c in oof.columns[5:]},
        "test_auc": {c: auc(test["label"], test[c]) for c in test.columns[5:]},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
