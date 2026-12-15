import json

import numpy as np
import pandas as pd
import pytest
import torch

from hfo.autoencoder import fit, reconstruct, run
from hfo.data import get_split
from hfo.models import build_model
from hfo.preprocess import CROP_SAMPLES, save_processed
from hfo.train import embed


@pytest.fixture
def windows_dir(tmp_path):
    rng = np.random.default_rng(0)
    rows = [(r, p, label) for r, p in get_split()["patient"].items() for label in (0, 1)]
    meta = pd.DataFrame(rows, columns=["recording", "patient", "label"])
    X = rng.normal(0, 1, (len(meta), CROP_SAMPLES)).astype(np.float32)
    save_processed("hfo", X, meta, tmp_path)
    return tmp_path


def test_autoencoder_shapes():
    net = build_model("ae1d", channels=[4, 8], latent=5, length=1000).eval()
    recon, z = net(torch.zeros(3, 1, 1000))
    assert recon.shape == (3, 1, 1000)
    assert z.shape == (3, 5)
    assert embed(net, np.zeros((2, 1000))).shape == (2, 5)


def test_fit_lowers_reconstruction_error():
    rng = np.random.default_rng(0)
    t = np.arange(1000) / 1000
    X = np.sin(2 * np.pi * rng.uniform(5, 20, (64, 1)) * t).astype(np.float32)
    cfg = {
        "model_args": {"channels": [4, 8], "latent": 4},
        "epochs": 15,
        "batch_size": 16,
        "lr": 1e-2,
        "patience": 15,
        "seed": 0,
    }
    net0 = build_model("ae1d", length=1000, **cfg["model_args"])
    before = reconstruct(net0, X, "cpu")[2].mean()
    net, history, _ = fit(cfg, X[:48], X[48:], "cpu")
    after = reconstruct(net, X[48:], "cpu")[2].mean()
    assert after < before
    assert len(history) == 15


def test_run_never_trains_on_test(windows_dir, tmp_path):
    cfg = {"model_args": {"channels": [4], "latent": 3}, "epochs": 2}
    out = run(cfg, tmp_path / "runs", windows_dir)
    summary = json.loads((out / "metrics.json").read_text())
    windows = pd.read_csv(out / "windows.csv")
    assert summary["n_train"] + summary["n_val"] == (windows["set"] != "test").sum()
    assert np.load(out / "latent.npy").shape == (len(windows), 3)
