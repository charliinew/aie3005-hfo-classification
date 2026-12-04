from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hfo import WINDOW_SAMPLES

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "omni-ieeg"
ANNOT_DIR = Path("derivatives") / "hfo_annotation"
SPLITS = ("train", "test")
UCLA = re.compile(r"^(Pt\d+_|sub-UCLA\d+_)")
SAME_PATIENT = {f"Pt{i}": f"UCLA0{i}" for i in range(1, 6)}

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
