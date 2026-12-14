import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from hfo.data import get_split
from hfo.models import build_model
from hfo.preprocess import CROP_SAMPLES, save_processed
from hfo.tfr import normalise_images, save_tfr, spectrogram
from hfo.train import (
    DEFAULTS,
    cv,
    embed,
    load_config,
    load_input,
    load_run,
    run,
    split_sets,
    subset_mask,
)


@pytest.fixture
def processed_dir(tmp_path):
    rng = np.random.default_rng(0)
    split = get_split()
    rows = [(r, p, label) for r, p in split["patient"].items() for label in (0, 1) * 6]
    meta = pd.DataFrame(rows, columns=["recording", "patient", "label"])
    t = np.arange(CROP_SAMPLES) / 1000
    burst = np.sin(2 * np.pi * 200 * t) * np.exp(-(((t - 0.5) / 0.02) ** 2))
    X = rng.normal(0, 1, (len(meta), CROP_SAMPLES)) + 4 * meta["label"].to_numpy()[:, None] * burst
    save_processed("hfo", X.astype(np.float32), meta, tmp_path)
    return tmp_path


def small_cfg(**kw):
    return {
        **DEFAULTS,
        "name": "test",
        "epochs": 10,
        "lr": 1e-2,
        "batch_size": 16,
        "model_args": {"channels": 4},
        **kw,
    }


def test_model_output_and_embedding():
    logits, emb = build_model("small_cnn1d", channels=4)(torch.zeros(3, 1, CROP_SAMPLES))
    assert logits.shape == (3,)
    assert emb.shape == (3, 8)
    with pytest.raises(ValueError):
        build_model("unknown")


def test_load_config_fills_defaults(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"epochs": 2}))
    cfg = load_config(path)
    assert cfg["epochs"] == 2
    assert cfg["name"] == "run"
    assert cfg["batch_size"] == DEFAULTS["batch_size"]


def test_split_sets_keeps_folds_apart():
    meta = pd.DataFrame(
        {"set": ["train", "val", "train", "test"], "fold": pd.array([1, 0, 2, pd.NA], "Int64")}
    )
    sets = split_sets(meta, 0)
    assert sets["train"].tolist() == [True, False, True, False]
    assert sets["val"].tolist() == [False, True, False, False]
    final = split_sets(meta, None)
    assert final["train"].tolist() == [True, True, True, False]
    assert final["test"].tolist() == [False, False, False, True]


def test_subset_keeps_every_set_and_class():
    meta = pd.DataFrame({"set": ["train"] * 50 + ["test"] * 50, "label": [0, 1] * 50})
    keep = subset_mask(meta, 0.2)
    assert keep.sum() == 20
    assert meta[keep].groupby(["set", "label"]).size().min() >= 1
    assert subset_mask(meta, 1.0).all()


def test_fold_run_writes_outputs_and_learns(processed_dir, tmp_path):
    out = run(small_cfg(), 0, out_dir=tmp_path / "runs", processed_dir=processed_dir)
    for name in ["config.yaml", "history.csv", "metrics.json", "best.pt", "curves.png"]:
        assert (out / name).exists()
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["eval_set"] == "val"
    assert summary["metrics"]["auc"] > 0.9
    scores = pd.read_csv(out / "scores_val.csv")
    assert set(scores["recording"]) <= set(get_split().query("fold == 0").index)


def test_final_run_evaluates_on_test(processed_dir, tmp_path):
    out = run(
        small_cfg(epochs=2), None, threshold=0.5, out_dir=tmp_path, processed_dir=processed_dir
    )
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["eval_set"] == "test"
    assert summary["threshold_source"] == "given"
    assert len(pd.read_csv(out / "history.csv")) == 2


def test_cnn1d_embed_matches_forward():
    net = build_model("cnn1d", channels=[4, 8], embedding=6).eval()
    x = torch.randn(3, 1, CROP_SAMPLES)
    logits, z = net(x)
    assert logits.shape == (3,)
    assert z.shape == (3, 6)
    assert torch.allclose(net.embed(x), z)


def test_cv_uses_out_of_fold_threshold(processed_dir, tmp_path):
    out = cv(small_cfg(epochs=3), out_dir=tmp_path, processed_dir=processed_dir)
    summary = json.loads((out / "summary.json").read_text())
    assert sorted(summary["folds"]) == ["0", "1", "2", "3"]
    assert 1 <= summary["final_epochs"] <= 3
    oof = pd.read_csv(out / "scores_oof.csv")
    assert len(oof) == (get_split()["set"] != "test").sum() * 12
    final = json.loads(next(out.glob("*_final_*/metrics.json")).read_text())
    assert final["threshold_source"] == "given"
    assert final["metrics"]["threshold"] == pytest.approx(summary["threshold"])


def test_cnn2d_embed_matches_forward():
    net = build_model("cnn2d", channels=[4, 8], embedding=6).eval()
    x = torch.randn(3, 1, 29, 126)
    logits, z = net(x)
    assert logits.shape == (3,)
    assert z.shape == (3, 6)
    assert torch.allclose(net.embed(x), z)


def test_normalise_images_floor_and_scale():
    S = np.array([[[-100.0, -20.0], [0.0, 10.0]]])
    Z = normalise_images(S)
    assert Z.dtype == np.float32
    assert Z.mean() == pytest.approx(0, abs=1e-6)
    assert Z.std() == pytest.approx(1, abs=1e-6)
    assert np.allclose(normalise_images(np.full((1, 2, 2), -100.0)), 0)


def test_image_input_trains(processed_dir, tmp_path):
    from hfo.preprocess import load_processed

    X, _ = load_processed("hfo", processed_dir)
    freqs, S = spectrogram(X)
    save_tfr(S, freqs, "stft", "hfo", processed_dir)
    cfg = small_cfg(model="cnn2d", input="stft", model_args={"channels": [4, 8]})
    images, meta = load_input(cfg, processed_dir)
    assert images.shape == (len(meta), *S.shape[1:])
    out = run(cfg, 0, out_dir=tmp_path, processed_dir=processed_dir)
    assert json.loads((out / "metrics.json").read_text())["metrics"]["auc"] > 0.8
    with pytest.raises(ValueError):
        load_input({**cfg, "input": "image"}, processed_dir)


def test_load_run_and_embed_match_saved_scores(processed_dir, tmp_path):
    out = run(
        small_cfg(epochs=2), None, threshold=0.5, out_dir=tmp_path, processed_dir=processed_dir
    )
    net, cfg = load_run(out)
    X, meta = load_input(cfg, processed_dir)
    test = (meta["recording"].map(get_split()["set"]) == "test").to_numpy()
    z = embed(net, X[test])
    assert z.shape == (test.sum(), 8)
    scores = torch.sigmoid(net.head(torch.from_numpy(z)).squeeze(-1)).detach().numpy()
    saved = pd.read_csv(out / "scores_test.csv")["score"].to_numpy()
    assert np.allclose(scores, saved, atol=1e-4)
