import numpy as np
import pandas as pd
import pytest

from hfo.data import get_split
from hfo.preprocess import CROP_SAMPLES, save_processed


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
