import importlib.util
from pathlib import Path

import yaml

from hfo.aggregate import by_config, collect
from hfo.train import DEFAULTS, cv, done_seeds

ROOT = Path(__file__).resolve().parents[1]


def tiny_cfg(**kw):
    return {
        **DEFAULTS,
        "name": "tiny",
        "epochs": 2,
        "lr": 1e-2,
        "batch_size": 16,
        "model_args": {"channels": 4},
        **kw,
    }


def test_collect_one_row_per_cv_run(processed_dir, tmp_path):
    for seed in (0, 1):
        cv(tiny_cfg(seed=seed), out_dir=tmp_path, processed_dir=processed_dir)
    results = collect(tmp_path)
    assert len(results) == 2
    assert sorted(results["seed"]) == [0, 1]
    assert (results["hours"] >= 0).all()
    assert results[["oof_auc", "test_auc", "test_ensemble_auc"]].notna().all().all()
    table = by_config(results)
    assert len(table) == 1 and table["seeds"].iloc[0] == 2
    assert done_seeds("tiny", tmp_path) == {0, 1}
    assert done_seeds("other", tmp_path) == set()


def test_grid_scales_width_and_names_configs():
    spec = importlib.util.spec_from_file_location("make_grid", ROOT / "scripts" / "make_grid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = yaml.safe_load((ROOT / "configs" / "cnn1d_hfo.yaml").read_text())
    configs = module.grid(base, [1e-3, 3e-3], [0.1], [0.5, 2])
    assert len(configs) == 4
    assert {c["name"] for c in configs} >= {"cnn1d_hfo_lr0.001_do0.1_w0.5"}
    w2 = next(c for c in configs if c["name"].endswith("w2"))
    assert w2["model_args"]["channels"] == [32, 64, 128, 128]
    assert base["model_args"]["channels"] == [16, 32, 64, 64]
