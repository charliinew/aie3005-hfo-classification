import json

import numpy as np
import pandas as pd
import pytest
import torch

from hfo.contrastive import DEFAULTS, SimCLR, augment, fit, nt_xent, run
from hfo.data import get_split
from hfo.preprocess import CROP_SAMPLES, save_processed


@pytest.fixture
def windows_dir(tmp_path):
    rng = np.random.default_rng(0)
    rows = [(r, p, label) for r, p in get_split()["patient"].items() for label in (0, 1)]
    meta = pd.DataFrame(rows, columns=["recording", "patient", "label"])
    X = rng.normal(0, 1, (len(meta), CROP_SAMPLES)).astype(np.float32)
    save_processed("hfo", X, meta, tmp_path)
    return tmp_path


def small(**kw):
    return {**DEFAULTS, "model_args": {"channels": [4, 8]}, "embedding": 6, "projection": 5, **kw}


def test_augment_keeps_shape_and_changes_windows():
    x = torch.randn(8, 1, 1000)
    a = augment(x, DEFAULTS, torch.Generator().manual_seed(0))
    assert a.shape == x.shape
    assert not torch.allclose(a, x)


def test_nt_xent_low_for_matching_pairs():
    p = torch.randn(16, 5)
    assert nt_xent(p, p, 0.1) < nt_xent(p, torch.randn(16, 5), 0.1)


def test_simclr_outputs_projection_and_embedding():
    proj, z = SimCLR(6, 5, channels=[4, 8])(torch.zeros(3, 1, 1000))
    assert proj.shape == (3, 5) and z.shape == (3, 6)


def test_fit_and_run(windows_dir, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (64, 1000)).astype(np.float32)
    _, history, _ = fit(small(epochs=2, batch_size=16), X[:48], X[48:], "cpu")
    assert len(history) == 2
    out = run(small(epochs=1, batch_size=8), tmp_path / "runs", windows_dir)
    windows = pd.read_csv(out / "windows.csv")
    assert np.load(out / "embedding.npy").shape == (len(windows), 6)
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["n_train"] + summary["n_val"] == (windows["set"] != "test").sum()
