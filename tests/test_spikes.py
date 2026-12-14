import numpy as np
import pandas as pd

from hfo.spikes import events, read_edf, referential, windows


def write_edf(path, signals, labels, fs=1000, record_s=1):
    ns, n = signals.shape
    per = fs * record_s
    n_records = n // per

    def pad(values, width):
        return "".join(str(v)[:width].ljust(width) for v in values)

    header = (
        "0".ljust(8)
        + "X".ljust(80)
        + "X".ljust(80)
        + "01.01.85"
        + "00.00.00"
        + str(256 * (ns + 1)).ljust(8)
        + "".ljust(44)
        + str(n_records).ljust(8)
        + str(record_s).ljust(8)
        + str(ns).ljust(4)
        + pad(labels, 16)
        + pad([""] * ns, 80)
        + pad(["uV"] * ns, 8)
        + pad([-3276.8] * ns, 8)
        + pad([3276.7] * ns, 8)
        + pad([-32768] * ns, 8)
        + pad([32767] * ns, 8)
        + pad([""] * ns, 80)
        + pad([per] * ns, 8)
        + pad([""] * ns, 32)
    )
    digital = np.round(signals * 10).astype("<i2")
    records = digital[:, : n_records * per].reshape(ns, n_records, per).transpose(1, 0, 2)
    path.write_bytes(header.encode() + records.tobytes())


def fake_subject(root, subject="sub-01"):
    rng = np.random.default_rng(0)
    signals = rng.normal(0, 20, (3, 20_000))
    t = np.arange(20_000) / 1000
    for centre in (5.0, 12.0):
        signals[0] += 300 * np.exp(-(((t - centre) / 0.02) ** 2))
    folder = root / subject / "ieeg"
    folder.mkdir(parents=True)
    write_edf(folder / f"{subject}_task-sleep_ieeg.edf", signals, ["RA1", "RA2", "RA1-RA3"])
    (root / "derivatives").mkdir()
    pd.DataFrame(
        {"time_in_sec": [5.0, 12.0], "annotation": ["spike", "spike"], "chans": ["RA1", "RA1 RA9"]}
    ).to_csv(
        root / "derivatives" / f"{subject}_task-sleep_events_interpretation.tsv",
        sep="\t",
        index=False,
    )
    return signals


def test_read_edf_round_trip(tmp_path):
    signals = fake_subject(tmp_path)
    X, labels, fs = read_edf(tmp_path / "sub-01" / "ieeg" / "sub-01_task-sleep_ieeg.edf")
    assert fs == 1000 and labels == ["RA1", "RA2", "RA1-RA3"]
    assert np.allclose(X, np.round(signals * 10) / 10, atol=0.11)


def test_referential_and_events(tmp_path):
    fake_subject(tmp_path)
    assert referential(["RA1", "LAH12", "RA1-RA3", "EKG"]) == [0, 1]
    assert events("sub-01", tmp_path)["chans"].tolist() == [["RA1"], ["RA1", "RA9"]]


def test_windows_positives_on_marked_channels_and_negatives_away(tmp_path):
    fake_subject(tmp_path)
    X, meta = windows("sub-01", tmp_path, ratio=3)
    pos = meta[meta["label"] == 1]
    assert len(pos) == 2 and set(pos["channel"]) == {"RA1"}
    assert len(meta) == 8 and X.shape == (8, 1000)
    neg = meta[(meta["label"] == 0) & (meta["channel"] == "RA1")]
    assert all(min(abs(t - 5), abs(t - 12)) >= 1 for t in neg["time_s"])
    assert np.allclose(X.std(axis=1), 1, atol=1e-3)
