import numpy as np
import pandas as pd

from hfo import FS
from hfo.baseline import POWER_BANDS, features, out_of_fold
from hfo.evaluate import auc

T = np.arange(FS) / FS


def test_features_of_a_sine():
    F = features(np.sin(2 * np.pi * 200 * T)[None, :])
    assert F.shape == (1, len(POWER_BANDS) + 3)
    assert abs(F["peak frequency"][0] - 200) < 5
    assert F["log rel. power 80-250 Hz"][0] > -0.05
    assert F["log rel. power 1-30 Hz"][0] < -3
    assert np.isfinite(F.to_numpy()).all()


def test_line_length_grows_with_frequency():
    X = np.vstack([np.sin(2 * np.pi * f * T) for f in (20, 200)])
    ll = features(X)["log line length"]
    assert ll[1] > ll[0] + 0.5


def test_out_of_fold_never_sees_the_held_fold():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    fold = np.repeat(np.arange(4), n // 4)
    F = pd.DataFrame({"a": y + rng.normal(0, 0.5, n), "b": rng.normal(size=n)})
    scores = out_of_fold(F, y, fold)
    assert scores.shape == (n,)
    assert auc(y, scores) > 0.8
    F_noise = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    assert abs(auc(y, out_of_fold(F_noise, y, fold)) - 0.5) < 0.1
