import numpy as np
import pandas as pd

from eo_yield.features import build_table
from eo_yield.synthetic import make_table
from eo_yield.validate import TrendBaseline, evaluate, metrics, splits


def test_hindcast_never_sees_future():
    df = make_table()
    for fold, tr, te in splits(df, "hindcast"):
        assert df["year"].iloc[tr].max() < int(fold)
        assert (df["year"].iloc[te] == int(fold)).all()


def test_loryo_excludes_region_and_year():
    df = make_table()
    for fold, tr, te in splits(df, "loryo"):
        r, t = fold.split(":")
        assert not (df["region"].iloc[tr] == r).any()
        assert not (df["year"].iloc[tr] == int(t)).any()


def test_transfer_pairs_are_disjoint():
    df = make_table()
    for fold, tr, te in splits(df, "transfer"):
        a, b = fold.split("->")
        assert set(df["country"].iloc[tr]) == {a}
        assert set(df["country"].iloc[te]) == {b}


def test_metrics_perfect_prediction():
    y = np.array([6.0, 7.0, 8.0])
    m = metrics(y, y)
    assert m["rmse"] == 0 and m["r2"] == 1 and m["bias"] == 0


def test_trend_baseline_recovers_slope():
    X = pd.DataFrame({"year": np.arange(2010, 2020)})
    y = 5 + 0.1 * (X["year"].to_numpy() - 2010)
    assert np.allclose(TrendBaseline().fit(X, y).predict(X), y)


def test_models_beat_trend_and_loro_is_optimistic():
    res = evaluate(make_table(), ["loro", "loryo"], n_boot=50)
    s = res.summary.set_index(["scheme", "model"])
    # Features carry real signal in the synthetic data
    assert s.loc[("loryo", "ridge"), "skill_vs_trend"] > 0.2
    # Shared country-year shocks leak into loro, so it must look better than loryo
    assert s.loc[("loro", "ridge"), "rmse"] < s.loc[("loryo", "ridge"), "rmse"]


def test_build_table_respects_issue_date():
    dates = pd.date_range("2020-03-01", "2020-07-31", freq="10D")
    ndvi = pd.DataFrame({"region": "BE21", "date": dates, "ndvi": np.linspace(0.3, 0.8, len(dates))})
    days = pd.date_range("2020-03-01", "2020-07-31", freq="D")
    wx = pd.DataFrame({"region": "BE21", "date": days, "tmax": 20.0, "tmin": 8.0, "tmean": 14.0,
                       "precip": 2.0, "rad": 15.0})
    y = pd.DataFrame({"region": ["BE21"], "country": ["BE"], "year": [2020], "yield_t_ha": [8.5]})
    early = build_table(y, ndvi, wx, issue_mmdd="05-01")
    late = build_table(y, ndvi, wx, issue_mmdd="07-01")
    assert early["gdd"].iloc[0] < late["gdd"].iloc[0]
    assert early["ndvi_max"].iloc[0] < late["ndvi_max"].iloc[0]
