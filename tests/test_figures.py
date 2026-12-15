from hfo.figures import (
    best_bands,
    collect_scores,
    cv_runs,
    markdown,
    plot_bands,
    plot_roc,
    run_device,
)
from hfo.train import DEFAULTS, cv


def tiny_cfg(name, **kw):
    return {
        **DEFAULTS,
        "name": name,
        "epochs": 2,
        "lr": 1e-2,
        "batch_size": 16,
        "model_args": {"channels": 4},
        **kw,
    }


def test_table_and_figures_from_cv_runs(processed_dir, tmp_path):
    runs = tmp_path / "runs"
    for seed in (0, 1):
        cv(tiny_cfg("cnn1d_hfo", seed=seed), out_dir=runs, processed_dir=processed_dir)
    cv(tiny_cfg("cnn1d_hfo_lr0.1"), out_dir=runs, processed_dir=processed_dir)
    assert list(cv_runs("cnn1d_hfo", runs)) == [0, 1]
    device = run_device(cv_runs("cnn1d_hfo", runs)[0])
    assert list(cv_runs("cnn1d_hfo", runs, device)) == [0, 1]
    assert cv_runs("cnn1d_hfo", runs, "other") == {}

    table, scores = collect_scores(
        bands=("hfo",),
        cnns=("cnn1d",),
        tuned={},
        names={},
        device=None,
        runs_dir=runs,
        processed_dir=processed_dir,
    )
    assert list(table.index) == [("baseline", "hfo"), ("cnn1d", "hfo")]
    assert table.loc[("cnn1d", "hfo"), "seeds"] == 2
    assert table["test_auc"].between(0, 1).all()
    assert len(scores["cnn1d", "hfo"]["points"]) == 2
    assert best_bands(table) == {"baseline": "hfo", "cnn1d": "hfo"}
    text = markdown(table)
    assert "CNN 1D" in text and "±" in text

    plot_roc(scores, best_bands(table), tmp_path / "roc.png")
    plot_bands(table, tmp_path / "bands.png")
    assert (tmp_path / "roc.png").stat().st_size > 0
    assert (tmp_path / "bands.png").stat().st_size > 0
