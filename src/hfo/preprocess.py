from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig

from hfo import FS, WINDOW_SAMPLES
from hfo.data import DATA_DIR, ROOT, clean, load_ucla

PROCESSED_DIR = ROOT / "data" / "processed"
BANDS = {"hfo": (80.0, 450.0), "broad": (4.0, 450.0)}
NOTCH_HZ = (180.0, 300.0, 420.0)
NOTCH_Q = 30.0
BANDPASS_ORDER = 6
CROP_SAMPLES = FS
CHUNK = 2048


def notch_sos(freqs=NOTCH_HZ, q: float = NOTCH_Q, fs: float = FS) -> np.ndarray:
    sections = [sig.tf2sos(*sig.iirnotch(f, q, fs=fs)) for f in freqs]
    return np.concatenate(sections) if sections else np.empty((0, 6))


def bandpass_sos(band: str, order: int = BANDPASS_ORDER, fs: float = FS) -> np.ndarray:
    if band not in BANDS:
        raise ValueError(f"band must be one of {sorted(BANDS)}, not {band!r}")
    return sig.butter(order, BANDS[band], btype="bandpass", fs=fs, output="sos")


def filter_sos(band: str, notch: bool = True) -> np.ndarray:
    parts = [notch_sos()] if notch else []
    return np.concatenate([*parts, bandpass_sos(band)])


def crop_center(x: np.ndarray, n: int = CROP_SAMPLES) -> np.ndarray:
    total = x.shape[-1]
    if n > total:
        raise ValueError(f"cannot crop {n} samples from windows of {total}")
    start = (total - n) // 2
    return x[..., start : start + n]


def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + eps)


def preprocess(X: np.ndarray, band: str, notch: bool = True, crop: bool = True) -> np.ndarray:
    X = np.asarray(X)
    single = X.ndim == 1
    X = np.atleast_2d(X)
    sos = filter_sos(band, notch=notch)
    n_out = CROP_SAMPLES if crop else X.shape[-1]
    out = np.empty((len(X), n_out), dtype=np.float32)
    for i in range(0, len(X), CHUNK):
        y = sig.sosfiltfilt(sos, X[i : i + CHUNK].astype(np.float64), axis=-1)
        if crop:
            y = crop_center(y)
        out[i : i + CHUNK] = zscore(y)
    return out[0] if single else out


def save_processed(band: str, X: np.ndarray, meta: pd.DataFrame, out_dir=PROCESSED_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"X_{band}.npy"
    np.save(path, X)
    meta.to_parquet(out_dir / "meta.parquet")
    return path


def load_processed(band: str, out_dir=PROCESSED_DIR) -> tuple[np.ndarray, pd.DataFrame]:
    out_dir = Path(out_dir)
    path = out_dir / f"X_{band}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m hfo.preprocess --band {band}")
    X = np.load(path)
    meta = pd.read_parquet(out_dir / "meta.parquet")
    if len(X) != len(meta):
        raise ValueError(f"{path.name}: {len(X)} windows but {len(meta)} metadata rows")
    return X, meta


def plot_response(path=ROOT / "docs" / "figures" / "filters_response.png") -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3))
    for band, color in zip(BANDS, ["#257de0", "#f47230"], strict=True):
        f, h = sig.sosfreqz(filter_sos(band), worN=4096, fs=FS)
        ax.plot(f, 20 * np.log10(np.maximum(np.abs(h) ** 2, 1e-12)), color=color, label=band)
    for f0 in NOTCH_HZ:
        ax.axvline(f0, color="#999999", linewidth=0.6, linestyle=":")
    ax.set_ylim(-80, 5)
    ax.set_xlim(0, FS / 2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("gain (dB, zero-phase)")
    ax.set_title("Notches at 180, 300, 420 Hz and band-pass", loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", choices=sorted(BANDS), required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    X, meta = clean(*load_ucla(args.data_dir))
    if X.shape[1] != WINDOW_SAMPLES:
        raise ValueError(f"expected windows of {WINDOW_SAMPLES} samples, got {X.shape[1]}")
    Xp = preprocess(X, args.band)
    path = save_processed(args.band, Xp, meta, args.out_dir)
    print(f"{args.band}: {Xp.shape} -> {path}")
    if args.plot:
        print(f"filter response -> {plot_response()}")


if __name__ == "__main__":
    main()
