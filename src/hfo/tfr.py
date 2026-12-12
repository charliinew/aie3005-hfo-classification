from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig

from hfo import FS
from hfo.data import ROOT
from hfo.preprocess import BANDS, PROCESSED_DIR, load_processed

FIG_DIR = ROOT / "docs" / "figures"
KINDS = ("stft", "cwt")
STFT_FRAME = 64
STFT_HOP = 8
F_MAX = 450
CWT_FREQS = 32
CWT_F_MIN = 10
N_CYCLES = 6
POOL = 8
CHUNK = 256
FLOOR_DB = -60


# from H05 stft
def stft(x, fs=FS, frame_len=STFT_FRAME, hop=STFT_HOP):
    _, _, Z = sig.stft(
        x,
        fs=fs,
        window="hann",
        nperseg=frame_len,
        noverlap=frame_len - hop,
        boundary="zeros",
        padded=True,
    )
    return Z


def spectrogram(X: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    f = np.fft.rfftfreq(STFT_FRAME, 1 / fs)
    keep = f <= F_MAX
    out = []
    for i in range(0, len(X), CHUNK):
        Z = stft(X[i : i + CHUNK], fs)[:, keep]
        out.append(10 * np.log10(np.abs(Z) ** 2 + 1e-10))
    return f[keep], np.concatenate(out).astype(np.float32)


def cwt_freqs(band: str) -> np.ndarray:
    lo, hi = BANDS[band]
    return np.geomspace(max(lo, CWT_F_MIN), min(hi, F_MAX), CWT_FREQS)


def morlet_bank(freqs: np.ndarray, fs: int = FS, n_cycles: float = N_CYCLES) -> list:
    bank = []
    for f in freqs:
        sigma = n_cycles / (2 * np.pi * f)
        t = np.arange(-3 * sigma, 3 * sigma + 1 / fs, 1 / fs)
        gauss = np.exp(-(t**2) / (2 * sigma**2))
        bank.append(2 * gauss * np.exp(2j * np.pi * f * t) / gauss.sum())
    return bank


def scalogram(X: np.ndarray, band: str, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    freqs = cwt_freqs(band)
    bank = morlet_bank(freqs, fs)
    n = X.shape[-1]
    longest = max(len(w) for w in bank)
    n_fft = int(2 ** np.ceil(np.log2(n + longest - 1)))
    W = np.stack(
        [
            np.fft.fft(w, n_fft) * np.exp(2j * np.pi * np.fft.fftfreq(n_fft) * (len(w) // 2))
            for w in bank
        ]
    ).astype(np.complex64)
    out = []
    for i in range(0, len(X), CHUNK):
        spec = np.fft.fft(X[i : i + CHUNK], n_fft).astype(np.complex64)
        power = np.abs(np.fft.ifft(spec[:, None, :] * W[None], axis=-1)[..., :n]) ** 2
        power = power[..., : n - n % POOL].reshape(*power.shape[:2], -1, POOL).mean(axis=-1)
        out.append(10 * np.log10(power + 1e-10))
    return freqs, np.concatenate(out).astype(np.float32)


def transform(X: np.ndarray, kind: str, band: str, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    if kind == "stft":
        return spectrogram(X, fs)
    if kind == "cwt":
        return scalogram(X, band, fs)
    raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


def normalise_images(S: np.ndarray, floor_db: float = FLOOR_DB) -> np.ndarray:
    S = np.maximum(S.astype(np.float32), floor_db)
    mean = S.mean(axis=(-2, -1), keepdims=True)
    std = S.std(axis=(-2, -1), keepdims=True)
    return (S - mean) / np.where(std > 0, std, 1)


def save_tfr(S: np.ndarray, freqs: np.ndarray, kind: str, band: str, out_dir=PROCESSED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{kind}_{band}.npy", S.astype(np.float16))
    (out_dir / f"{kind}_{band}.json").write_text(json.dumps({"freqs": freqs.tolist()}))


def load_tfr(
    kind: str, band: str, out_dir=PROCESSED_DIR
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    out_dir = Path(out_dir)
    S = np.load(out_dir / f"{kind}_{band}.npy")
    meta = pd.read_parquet(out_dir / "meta.parquet")
    if len(S) != len(meta):
        raise ValueError(f"{kind}_{band}.npy has {len(S)} images, meta.parquet {len(meta)}")
    freqs = np.array(json.loads((out_dir / f"{kind}_{band}.json").read_text())["freqs"])
    return S, meta, freqs


def plot_examples(
    band: str = "hfo", path=FIG_DIR / "tfr_examples.png", processed_dir=PROCESSED_DIR
):
    import matplotlib.pyplot as plt

    X, meta = load_processed(band, processed_dir)
    names = {
        "artefact": meta["label"] == 0,
        "HFO with spike": (meta["label"] == 1) & (meta["spike"] == 1),
    }
    names["HFO without spike"] = (meta["label"] == 1) & (meta["spike"] == 0)
    rng = np.random.default_rng(0)
    picks = {name: rng.choice(np.flatnonzero(m.to_numpy())) for name, m in names.items()}
    rows = [X[k] for k in picks.values()]
    f_s, S = spectrogram(np.stack(rows))
    f_c, C = scalogram(np.stack(rows), band)
    t = np.arange(X.shape[1]) / FS

    fig, axes = plt.subplots(3, len(picks), figsize=(10, 7), sharex=True)
    for j, name in enumerate(picks):
        axes[0, j].plot(t, rows[j], color="#191919", linewidth=0.6)
        axes[0, j].set_title(name, loc="left", fontsize=10)
        axes[0, j].set_yticks([])
        axes[1, j].pcolormesh(
            np.linspace(0, 1, S.shape[-1]), f_s, S[j], shading="auto", cmap="magma"
        )
        axes[2, j].pcolormesh(
            np.linspace(0, 1, C.shape[-1]), f_c, C[j], shading="auto", cmap="magma"
        )
        axes[2, j].set_yscale("log")
        axes[2, j].set_yticks([100, 200, 300, 400], ["100", "200", "300", "400"])
        axes[2, j].minorticks_off()
        axes[2, j].set_xlabel("time (s)")
    axes[0, 0].set_ylabel(f"{band} band\n(z-scored)")
    axes[1, 0].set_ylabel("STFT\nfrequency (Hz)")
    axes[2, 0].set_ylabel("Morlet CWT\nfrequency (Hz)")
    fig.suptitle("One random window per class; colour: log power (dB), scale per image", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--band", choices=list(BANDS), action="append")
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    for band in args.band or list(BANDS):
        X, _ = load_processed(band, args.processed_dir)
        for kind in args.kind or list(KINDS):
            freqs, S = transform(X, kind, band)
            save_tfr(S, freqs, kind, band, args.processed_dir)
            print(f"{kind}_{band}: {S.shape} -> {args.processed_dir / f'{kind}_{band}.npy'}")
    if args.plot:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_examples(processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
