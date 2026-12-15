from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

from hfo import WINDOW_SAMPLES

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "omni-ieeg"
SPLIT_FILE = ROOT / "splits" / "ucla_split.json"
ANNOT_DIR = Path("derivatives") / "hfo_annotation"
SPLITS = ("train", "test")
UCLA = re.compile(r"^(Pt\d+_|sub-UCLA\d+_)")
SAME_PATIENT = {f"Pt{i}": f"UCLA0{i}" for i in range(1, 6)}
N_FOLDS = 4
VAL_FOLD = 0
SPLIT_COLUMNS = ["patient", "group", "set", "fold"]

COLUMNS = [
    "recording",
    "patient",
    "group",
    "split",
    "detector",
    "method",
    "artifact",
    "spike",
    "label",
    "invalid",
]


def patient_id(recording: str) -> str:
    m = re.match(r"sub-(UCLA\d+)_", recording)
    if m:
        return m.group(1)
    m = re.match(r"(Pt\d+)_", recording)
    if m:
        return SAME_PATIENT.get(m.group(1), m.group(1))
    raise ValueError(f"not a UCLA recording: {recording}")


def recording_group(recording: str) -> str:
    if recording.startswith("sub-UCLA"):
        return "sleep"
    if "bipolar" in recording:
        return "bipolar"
    if "griddep" in recording:
        return "griddep"
    raise ValueError(f"unknown recording group: {recording}")


def map_labels(artifact, spike) -> tuple[np.ndarray, np.ndarray]:
    artifact = np.asarray(artifact)
    spike = np.asarray(spike)
    label = (artifact == 1).astype(np.int64)
    invalid = (artifact == 0) & (spike == 1)
    return label, invalid


def read_parquet(path: str | Path) -> tuple[np.ndarray, pd.DataFrame]:
    path = Path(path)
    table = pq.read_table(path)
    waves = table.column("hfo_waveforms").combine_chunks()
    if waves.null_count:
        raise ValueError(f"{path.name}: {waves.null_count} empty windows")
    lengths = pc.list_value_length(waves).to_numpy()
    if not np.all(lengths == WINDOW_SAMPLES):
        found = sorted(set(lengths.tolist()))
        raise ValueError(f"{path.name}: windows of {found} samples, expected {WINDOW_SAMPLES}")
    X = waves.flatten().to_numpy().astype(np.float32).reshape(-1, WINDOW_SAMPLES)
    meta = table.drop_columns(["hfo_waveforms"]).to_pandas()
    return X, meta


def load_ucla(
    data_dir: str | Path = DATA_DIR, split: str | None = None
) -> tuple[np.ndarray, pd.DataFrame]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or None, not {split!r}")
    root = Path(data_dir) / ANNOT_DIR
    files = sorted(
        f
        for s in (SPLITS if split is None else (split,))
        for f in (root / s).glob("*.parquet")
        if UCLA.match(f.name)
    )
    if not files:
        raise FileNotFoundError(
            f"no UCLA annotation file in {root}; run python scripts/download_data.py"
        )

    windows, metas = [], []
    for f in files:
        X, meta = read_parquet(f)
        meta["split"] = f.parent.name
        windows.append(X)
        metas.append(meta)
    X = np.concatenate(windows)
    meta = pd.concat(metas, ignore_index=True)

    meta["recording"] = meta["edf_file"].str.removesuffix(".edf")
    meta["patient"] = meta["recording"].map(patient_id)
    meta["group"] = meta["recording"].map(recording_group)
    meta["label"], meta["invalid"] = map_labels(meta["artifact"], meta["spike"])
    return X, meta[COLUMNS]


def make_split(meta: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    both = meta.groupby("patient")["split"].nunique()
    if (both > 1).any():
        raise ValueError(f"patients in both official splits: {sorted(both[both > 1].index)}")

    train = meta[meta["split"] == "train"]
    strata = train["group"] + "_" + train["label"].astype(str)
    cv = StratifiedGroupKFold(n_splits=n_folds)
    fold_of = {}
    for fold, (_, idx) in enumerate(cv.split(train, strata, groups=train["patient"])):
        fold_of.update(dict.fromkeys(train["patient"].iloc[idx], fold))

    split = meta.groupby("recording")[["patient", "group", "split"]].first()
    fold = split["patient"].map(fold_of)
    split["set"] = np.select(
        [split["split"] == "test", fold == VAL_FOLD], ["test", "val"], default="train"
    )
    split["fold"] = fold.astype("Int64")
    split = split.sort_values(["fold", "patient", "recording"], na_position="last")
    return split[SPLIT_COLUMNS]


def save_split(split: pd.DataFrame, path: str | Path = SPLIT_FILE) -> None:
    rows = [
        json.dumps({**r, "fold": None if pd.isna(r["fold"]) else int(r["fold"])})
        for r in split[SPLIT_COLUMNS].reset_index().to_dict("records")
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[\n" + ",\n".join(rows) + "\n]\n")


def get_split(path: str | Path = SPLIT_FILE) -> pd.DataFrame:
    split = pd.DataFrame(json.loads(Path(path).read_text()))
    split["fold"] = split["fold"].astype("Int64")
    return split.set_index("recording")[SPLIT_COLUMNS]


def clean(X: np.ndarray, meta: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    key = pd.Series([hash(w.tobytes()) for w in X], index=meta.index)
    rest = ~((meta["group"] == "sleep") & (meta["detector"] == "mni"))
    labels = meta["label"][rest].groupby(key[rest]).nunique()
    contradictory = key.map(labels).gt(1)
    first = ~key[rest].duplicated().reindex(meta.index, fill_value=True)
    keep = (rest & ~contradictory & first).to_numpy()
    return X[keep], meta[keep].reset_index(drop=True)


TASKS = ("artefact", "spike")


def select_task(X: np.ndarray, meta: pd.DataFrame, task: str) -> tuple[np.ndarray, pd.DataFrame]:
    if task == "artefact":
        return X, meta
    if task == "spike":
        hfo = (meta["label"] == 1).to_numpy()
        return X[hfo], meta[hfo].assign(label=meta.loc[hfo, "spike"]).reset_index(drop=True)
    raise ValueError(f"task must be one of {TASKS}, not {task!r}")
