import numpy as np
import pandas as pd
import pytest
import scipy.signal as sig

from hfo import FS, WINDOW_SAMPLES
from hfo.preprocess import (
    CROP_SAMPLES,
    crop_center,
    filter_sos,
    load_processed,
    plot_response,
    preprocess,
    save_processed,
    zscore,
)

T = np.arange(WINDOW_SAMPLES) / FS


def sine(f, amp=1.0):
    return amp * np.sin(2 * np.pi * f * T)


def gain(band, f, notch=True):
    """Amplitude at frequency f after the zero-phase cascade, measured on the central 1 s.

    Projection on f only, so that a slow edge transient of the 1 Hz high-pass (broad band) is not
    counted as a gain at f.
    """
    y = crop_center(sig.sosfiltfilt(filter_sos(band, notch=notch), sine(f)))
    t = crop_center(T)
    return 2 * np.abs(np.mean(y * np.exp(-2j * np.pi * f * t)))


@pytest.mark.parametrize("f", [100, 150, 250, 350])
def test_hfo_band_keeps_in_band(f):
    assert gain("hfo", f) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("f", [10, 40, 60])
def test_hfo_band_removes_low_frequencies(f):
    assert gain("hfo", f) < 0.05


@pytest.mark.parametrize("f", [10, 40])
def test_broad_band_keeps_low_frequencies(f):
    assert gain("broad", f) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("band", ["hfo", "broad"])
@pytest.mark.parametrize("f", [180, 300, 420])
def test_notch_removes_mains_harmonics(band, f):
    assert gain(band, f) < 0.05
    assert gain(band, f, notch=False) > 0.9


def test_above_upper_edge_attenuated():
    assert gain("hfo", 490) < 0.5


def test_preprocess_shapes_and_normalisation():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (5, WINDOW_SAMPLES)) * np.array([[1], [10], [100], [1000], [3]])
    Y = preprocess(X, "hfo")
    assert Y.shape == (5, CROP_SAMPLES)
    assert Y.dtype == np.float32
    assert np.allclose(Y.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(Y.std(axis=1), 1, atol=1e-3)
    assert preprocess(X[0], "broad").shape == (CROP_SAMPLES,)
    assert preprocess(X, "hfo", crop=False).shape == (5, WINDOW_SAMPLES)


def test_preprocess_keeps_central_event():
    # 200 Hz burst at the centre of a slow background: kept after the HFO filter
    burst = np.exp(-(((T - 1.0) / 0.01) ** 2)) * sine(200)
    x = burst + sine(5, amp=20)
    y = preprocess(x, "hfo")
    centre = np.abs(y[CROP_SAMPLES // 2 - 20 : CROP_SAMPLES // 2 + 20]).max()
    edges = np.abs(np.r_[y[:200], y[-200:]]).max()
    assert centre > 10 * edges


def test_crop_and_zscore():
    x = np.arange(10.0)
    assert list(crop_center(x, 4)) == [3, 4, 5, 6]
    with pytest.raises(ValueError):
        crop_center(x, 11)
    z = zscore(np.array([[1.0, 2.0, 3.0]]))
    assert np.allclose(z.mean(), 0) and np.allclose(z.std(), 1, atol=1e-6)


def test_unknown_band():
    with pytest.raises(ValueError):
        preprocess(np.zeros(WINDOW_SAMPLES), "gamma")


def test_cache_round_trip(tmp_path):
    X = np.random.default_rng(0).normal(size=(3, CROP_SAMPLES)).astype(np.float32)
    meta = pd.DataFrame({"recording": ["a", "b", "c"], "label": [0, 1, 1]})
    save_processed("hfo", X, meta, tmp_path)
    X2, meta2 = load_processed("hfo", tmp_path)
    assert np.array_equal(X, X2)
    pd.testing.assert_frame_equal(meta, meta2)
    with pytest.raises(FileNotFoundError):
        load_processed("broad", tmp_path)


def test_plot_response(tmp_path):
    assert plot_response(tmp_path / "response.png").exists()
