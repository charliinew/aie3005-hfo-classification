import numpy as np
import pytest

from hfo.evaluate import auc, choose_threshold, eer, metrics, reference_scores, report, roc

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
PERFECT = np.where(Y == 1, 0.9, 0.1)
INVERTED = 1 - PERFECT


def test_perfect_scores():
    assert auc(Y, PERFECT) == 1.0
    assert eer(Y, PERFECT)[0] == 0.0
    m = metrics(Y, PERFECT, threshold=0.5)
    assert m["far"] == 0.0 and m["miss_rate"] == 0.0 and m["accuracy"] == 1.0
    assert m["artefact_precision"] == 1.0 and m["artefact_recall"] == 1.0


def test_inverted_scores():
    assert auc(Y, INVERTED) == 0.0
    assert eer(Y, INVERTED)[0] == 1.0
    m = metrics(Y, INVERTED, threshold=0.5)
    assert m["far"] == 1.0 and m["miss_rate"] == 1.0 and m["accuracy"] == 0.0


def test_random_scores_near_chance():
    y = np.random.default_rng(1).integers(0, 2, 20_000)
    s = reference_scores(y, "random", seed=2)
    assert auc(y, s) == pytest.approx(0.5, abs=0.02)
    assert eer(y, s)[0] == pytest.approx(0.5, abs=0.02)


def test_always_hfo_reference():
    s = reference_scores(Y, "always_hfo")
    m = metrics(Y, s, threshold=0.5)
    assert m["far"] == 1.0 and m["miss_rate"] == 0.0
    assert m["accuracy"] == pytest.approx(Y.mean())
    assert np.isnan(m["artefact_precision"])  # nothing rejected
    assert auc(Y, s) == 0.5 and eer(Y, s)[0] == 0.5


def test_rates_by_hand():
    # artefacts: 0.2 0.6 | HFOs: 0.4 0.7 0.8 ; threshold 0.5
    y = [0, 0, 1, 1, 1]
    s = [0.2, 0.6, 0.4, 0.7, 0.8]
    m = metrics(y, s, threshold=0.5)
    assert m["far"] == 0.5  # 0.6 accepted
    assert m["miss_rate"] == pytest.approx(1 / 3)  # 0.4 rejected
    assert m["artefact_precision"] == 0.5  # rejected: 0.2 (artefact), 0.4 (HFO)
    assert m["artefact_recall"] == 0.5


def test_eer_point_balances_errors():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(2000), np.ones(2000)].astype(int)
    s = np.r_[rng.normal(0, 1, 2000), rng.normal(1.5, 1, 2000)]
    rate, threshold = eer(y, s)
    m = metrics(y, s, threshold)
    assert m["far"] == pytest.approx(rate, abs=0.01)
    assert m["miss_rate"] == pytest.approx(rate, abs=0.01)


def test_threshold_for_miss_rate():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    s = np.r_[rng.normal(0, 1, 500), rng.normal(1, 1, 500)]
    t = choose_threshold(y, s, miss_rate=0.1)
    assert metrics(y, s, t)["miss_rate"] <= 0.1
    assert choose_threshold(y, s) == eer(y, s)[1]


def test_roc_columns():
    curve = roc(Y, PERFECT)
    assert list(curve.columns) == ["threshold", "far", "tpr", "miss_rate"]
    assert np.allclose(curve["miss_rate"], 1 - curve["tpr"])


def test_report_per_patient():
    y = np.array([0, 1, 1, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.9])
    patients = np.array(["A", "A", "A", "B", "B", "B", "C", "C"])
    overall, per_patient = report(y, s, patients, threshold=0.5)

    assert list(per_patient.index) == ["A", "B", "C"]
    assert per_patient.loc["A", "auc"] == 1.0
    assert per_patient.loc["B", "far"] == 0.5
    assert np.isnan(per_patient.loc["C", "auc"])  # only HFOs
    assert per_patient.loc["C", "miss_rate"] == 0.5
    assert overall["n"] == 8 and overall["threshold"] == 0.5
    assert overall["mean_patient_miss_rate"] == pytest.approx(per_patient["miss_rate"].mean())
    assert overall["mean_patient_auc"] == pytest.approx(per_patient["auc"].mean())


def test_bad_inputs():
    with pytest.raises(ValueError):
        metrics([0, 1], [0.5], threshold=0.5)
    with pytest.raises(ValueError):
        metrics([0, 2], [0.1, 0.5], threshold=0.5)
    with pytest.raises(ValueError):
        report([0, 1], [0.1, 0.5], ["A"], threshold=0.5)
    with pytest.raises(ValueError):
        reference_scores(Y, "oracle")
