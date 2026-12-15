import numpy as np
import pandas as pd
import pytest

from hfo import WINDOW_SAMPLES
from hfo.data import (
    COLUMNS,
    DATA_DIR,
    N_FOLDS,
    SPLIT_COLUMNS,
    clean,
    get_split,
    load_ucla,
    make_split,
    map_labels,
    patient_id,
    recording_group,
    save_split,
)

PT1 = "Pt1_AR_original_mne_griddep_10min"
UCLA01 = "sub-UCLA01_ses-01_task-sleep_ieeg"
PT38 = "Pt38_VC_bipolar_10min"


def write_parquet(path, edf_file, artifact, spike, n_samples=WINDOW_SAMPLES):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "hfo_waveforms": [np.full(n_samples, i, dtype=float) for i in range(len(artifact))],
            "artifact": artifact,
            "spike": spike,
            "edf_file": edf_file,
            "detector": "ste",
            "method": "seeg",
        }
    ).to_parquet(path)


@pytest.fixture
def data_dir(tmp_path):
    annot = tmp_path / "derivatives" / "hfo_annotation"
    write_parquet(annot / "train" / f"{PT1}.edf.parquet", f"{PT1}.edf", [1, 0, 0], [0, 0, 1])
    write_parquet(annot / "train" / f"{UCLA01}.edf.parquet", f"{UCLA01}.edf", [1, 1], [1, 0])
    write_parquet(annot / "test" / f"{PT38}.edf.parquet", f"{PT38}.edf", [0], [0])
    write_parquet(annot / "test" / "sub-HUP001_x.edf.parquet", "sub-HUP001_x.edf", [1], [0])
    return tmp_path


def test_load_shapes_and_columns(data_dir):
    X, meta = load_ucla(data_dir)
    assert X.shape == (6, WINDOW_SAMPLES)
    assert X.dtype == np.float32
    assert list(meta.columns) == COLUMNS
    assert len(meta) == len(X)
    assert set(meta["recording"]) == {PT1, UCLA01, PT38}


def test_windows_follow_metadata_rows(data_dir):
    X, meta = load_ucla(data_dir)
    for rec in meta["recording"].unique():
        rows = np.flatnonzero(meta["recording"] == rec)
        np.testing.assert_array_equal(X[rows, 0], np.arange(len(rows)))
        np.testing.assert_array_equal(X[rows, -1], np.arange(len(rows)))


def test_labels_and_invalid_flag():
    label, invalid = map_labels([1, 1, 0, 0], [0, 1, 0, 1])
    np.testing.assert_array_equal(label, [1, 1, 0, 0])
    np.testing.assert_array_equal(invalid, [False, False, False, True])


def test_patient_ids():
    assert patient_id(PT1) == patient_id(UCLA01) == "UCLA01"
    assert patient_id("Pt5_DL_original_mne_griddep_10min") == "UCLA05"
    assert patient_id(PT38) == "Pt38"
    assert patient_id("Pt11_MO_bipolar_mne_10min") == "Pt11"
    with pytest.raises(ValueError):
        patient_id("sub-HUP001_ses-01")


def test_recording_groups():
    assert recording_group(PT1) == "griddep"
    assert recording_group(UCLA01) == "sleep"
    assert recording_group(PT38) == "bipolar"


def test_split_filter(data_dir):
    _, meta = load_ucla(data_dir, split="test")
    assert meta["patient"].tolist() == ["Pt38"]
    assert meta["label"].tolist() == [0]
    with pytest.raises(ValueError):
        load_ucla(data_dir, split="val")


def test_label_columns_in_loaded_data(data_dir):
    _, meta = load_ucla(data_dir)
    pt1 = meta[meta["recording"] == PT1]
    assert pt1["label"].tolist() == [1, 0, 0]
    assert pt1["invalid"].tolist() == [False, False, True]
    assert meta.groupby("patient")["recording"].nunique()["UCLA01"] == 2


def test_wrong_window_length(tmp_path):
    path = tmp_path / "derivatives" / "hfo_annotation" / "train" / f"{PT38}.edf.parquet"
    write_parquet(path, f"{PT38}.edf", [1], [0], n_samples=1000)
    with pytest.raises(ValueError, match="expected 2000"):
        load_ucla(tmp_path)


def test_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ucla(tmp_path)


@pytest.mark.skipif(not (DATA_DIR / "derivatives").exists(), reason="UCLA data not downloaded")
def test_real_data_counts():
    X, meta = load_ucla()
    assert X.shape == (27_589, WINDOW_SAMPLES)
    assert meta["recording"].nunique() == 34
    assert meta["patient"].nunique() == 29
    assert (meta["label"] == 0).sum() == 5_549
    assert meta["invalid"].sum() == 15
    assert ((meta["label"] == 1) & (meta["spike"] == 1)).sum() == 15_292
    assert (meta.groupby("patient")["split"].nunique() == 1).all()
    assert np.isfinite(X).all()


def fake_meta():
    rng = np.random.default_rng(0)
    recordings = [(f"Pt{i}_XX_bipolar_10min", "train") for i in range(10, 22)]
    recordings += [(f"Pt{i}_XX_original_mne_griddep_10min", "train") for i in range(2, 5)]
    recordings += [(f"sub-UCLA0{i}_ses-01_task-sleep_ieeg", "train") for i in range(2, 5)]
    recordings += [(PT1, "test"), (UCLA01, "test"), (PT38, "test")]
    rows = []
    for rec, split in recordings:
        labels = (rng.random(rng.integers(20, 80)) < 0.8).astype(int)
        rows += [
            {
                "recording": rec,
                "patient": patient_id(rec),
                "group": recording_group(rec),
                "split": split,
                "label": y,
            }
            for y in labels
        ]
    return pd.DataFrame(rows)


def test_split_keeps_patients_together():
    split = make_split(fake_meta())
    assert (split.groupby("patient")["set"].nunique() == 1).all()
    assert (split.groupby("patient")["fold"].nunique(dropna=False) == 1).all()
    for i in range(2, 5):
        pair = [f"Pt{i}_XX_original_mne_griddep_10min", f"sub-UCLA0{i}_ses-01_task-sleep_ieeg"]
        assert split.loc[pair, "patient"].nunique() == 1


def test_split_keeps_official_test_set():
    meta = fake_meta()
    split = make_split(meta)
    official = meta.groupby("recording")["split"].first()
    assert list(split.columns) == SPLIT_COLUMNS
    assert set(split.index) == set(official.index)
    assert (split["set"] == "test").equals(official.reindex(split.index) == "test")
    assert split.loc[split["set"] == "test", "fold"].isna().all()


def test_folds_cover_train_patients():
    split = make_split(fake_meta())
    rest = split[split["set"] != "test"]
    assert rest["fold"].notna().all()
    assert sorted(rest["fold"].unique()) == list(range(N_FOLDS))
    assert ((rest["set"] == "val") == (rest["fold"] == 0)).all()
    assert set(split["set"]) == {"train", "val", "test"}


def test_patient_in_both_official_splits():
    meta = fake_meta()
    meta.loc[meta["recording"] == UCLA01, "split"] = "train"
    with pytest.raises(ValueError, match="UCLA01"):
        make_split(meta)


def test_save_and_get_split(tmp_path):
    split = make_split(fake_meta())
    save_split(split, tmp_path / "split.json")
    pd.testing.assert_frame_equal(get_split(tmp_path / "split.json"), split)


def test_committed_split_file():
    split = get_split()
    assert len(split) == 34
    assert split["patient"].nunique() == 29
    assert (split.groupby("patient")["set"].nunique() == 1).all()
    assert (split["set"] == "test").sum() == 13
    assert split.loc[split["set"] == "test", "fold"].isna().all()
    rest = split[split["set"] != "test"]
    assert sorted(rest["fold"].unique()) == list(range(N_FOLDS))
    assert ((rest["set"] == "val") == (rest["fold"] == 0)).all()
    assert set(rest.loc[rest["set"] == "val", "group"]) == {"bipolar", "griddep", "sleep"}


@pytest.mark.skipif(not (DATA_DIR / "derivatives").exists(), reason="UCLA data not downloaded")
def test_committed_split_matches_data():
    _, meta = load_ucla()
    split = get_split()
    pd.testing.assert_frame_equal(make_split(meta), split)
    assert (meta["split"] == "test").equals(meta["recording"].map(split["set"]) == "test")


def test_clean():
    X = np.array([[0.0], [0.0], [1.0], [1.0], [2.0], [2.0], [3.0], [3.0]], dtype=np.float32)
    meta = pd.DataFrame(
        {
            "group": [
                "sleep",
                "sleep",
                "bipolar",
                "bipolar",
                "bipolar",
                "bipolar",
                "sleep",
                "sleep",
            ],
            "detector": ["mni", "ste", "ste", "hil", "ste", "mni", "ste", "ste"],
            "label": [1, 0, 1, 1, 1, 0, 1, 1],
        }
    )
    Xc, mc = clean(X, meta)
    assert Xc[:, 0].tolist() == [0.0, 1.0, 3.0]
    assert mc["detector"].tolist() == ["ste", "ste", "ste"]
    assert len(mc) == len(Xc)


def test_select_task_keeps_hfos_and_uses_spike_label():
    from hfo.data import select_task

    X = np.arange(8).reshape(4, 2)
    meta = pd.DataFrame({"label": [0, 1, 1, 0], "spike": [0, 1, 0, 0]})
    Xs, ms = select_task(X, meta, "spike")
    assert Xs.tolist() == [[2, 3], [4, 5]]
    assert ms["label"].tolist() == [1, 0]
    assert select_task(X, meta, "artefact")[1] is meta
    with pytest.raises(ValueError):
        select_task(X, meta, "other")
