import numpy as np
import pandas as pd
import pytest

from hfo import FS
from hfo.preprocess import CROP_SAMPLES, save_processed
from hfo.tfr import (
    CWT_FREQS,
    POOL,
    STFT_HOP,
    cwt_freqs,
    load_tfr,
    save_tfr,
    scalogram,
    spectrogram,
    transform,
)

T = np.arange(CROP_SAMPLES) / FS


def burst(f, t0):
    return (np.sin(2 * np.pi * f * T) * np.exp(-(((T - t0) / 0.02) ** 2)))[None]


@pytest.mark.parametrize("f, t0", [(120, 0.3), (250, 0.5), (380, 0.7)])
def test_spectrogram_finds_the_burst(f, t0):
    freqs, S = spectrogram(burst(f, t0))
    fi, ti = np.unravel_index(S[0].argmax(), S[0].shape)
    assert abs(freqs[fi] - f) <= 16
    assert abs(ti * STFT_HOP / FS - t0) <= 0.02


@pytest.mark.parametrize("f, t0", [(120, 0.3), (250, 0.5), (380, 0.7)])
def test_scalogram_finds_the_burst(f, t0):
    freqs, C = scalogram(burst(f, t0), "hfo")
    fi, ti = np.unravel_index(C[0].argmax(), C[0].shape)
    assert abs(freqs[fi] / f - 1) < 0.1
    assert abs((ti + 0.5) * POOL / FS - t0) <= 0.02


def test_scalogram_power_of_a_sine():
    freqs, C = scalogram(np.sin(2 * np.pi * 150 * T)[None], "hfo")
    k = np.argmin(np.abs(freqs - 150))
    assert 10 ** (C[0, k, C.shape[-1] // 2] / 10) == pytest.approx(1, abs=0.1)


def test_same_image_size_for_every_window():
    X = np.random.default_rng(0).normal(size=(5, CROP_SAMPLES))
    for kind in ["stft", "cwt"]:
        _, S = transform(X, kind, "hfo")
        assert S.shape[0] == 5 and np.isfinite(S).all()
    assert transform(X, "cwt", "hfo")[1].shape[1:] == (CWT_FREQS, CROP_SAMPLES // POOL)
    with pytest.raises(ValueError):
        transform(X, "wavelet", "hfo")


def test_cwt_frequencies_follow_the_band():
    assert cwt_freqs("hfo")[0] == pytest.approx(80)
    assert cwt_freqs("broad")[0] == pytest.approx(10)
    assert cwt_freqs("hfo")[-1] == pytest.approx(450)


def test_save_and_load(tmp_path):
    X = np.random.default_rng(0).normal(size=(3, CROP_SAMPLES)).astype(np.float32)
    meta = pd.DataFrame({"recording": ["a", "b", "c"], "label": [0, 1, 1]})
    save_processed("hfo", X, meta, tmp_path)
    freqs, S = spectrogram(X)
    save_tfr(S, freqs, "stft", "hfo", tmp_path)
    S2, meta2, freqs2 = load_tfr("stft", "hfo", tmp_path)
    assert S2.dtype == np.float16
    assert np.allclose(S2, S, atol=0.1)
    assert np.allclose(freqs2, freqs)
    pd.testing.assert_frame_equal(meta2, meta)
