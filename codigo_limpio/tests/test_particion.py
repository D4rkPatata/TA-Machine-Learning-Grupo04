import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from puntualidad.splits import split, FOLDS, FINAL
from puntualidad.config import classify


def _df():
    d = pd.date_range("2025-01-06", "2025-02-01"); wk = ["S1"] * 7 + ["S2"] * 7 + ["S3"] * 7 + ["S4"] * 6
    return pd.DataFrame({"trip": range(len(d)), "date": d, "week": wk, "y": np.arange(len(d), dtype=float), "y_outlier": [False] * (len(d) - 1) + [True]})


def test_particion_temporal_sin_solape():
    df = _df()
    for a, b in list(FOLDS.values()) + [FINAL]:
        tr, te = split(df, a, b)
        assert tr.date.max() < te.date.min() and set(tr.trip).isdisjoint(te.trip)


def test_train_sin_atipicos():
    tr, _ = split(_df(), *FINAL); assert not tr.y_outlier.any()


def test_split_detecta_fuga():
    df = _df(); with_leak = pd.concat([df, df.iloc[[0]].assign(week="S4", trip=999)])      # una fila de enero en la semana de prueba
    with pytest.raises(AssertionError): split(with_leak, *FINAL)


def test_clases():
    assert classify(np.array([-100.0, 0.0, 400.0])).tolist() == [0, 1, 2]
