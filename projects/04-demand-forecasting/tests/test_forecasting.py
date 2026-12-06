from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from forecasting.backtest import make_folds, metrics, run_backtest
from forecasting.features import FEATURE_COLUMNS, HORIZON, LAGS, make_features
from forecasting.generate import generate


@pytest.fixture(scope="module")
def data():
    return generate(start="2023-01-01", end="2024-12-31", seed=5)


def test_generator_shape_and_values(data):
    assert data.groupby(["store", "category"]).ngroups == 10
    assert (data["sales"] >= 0).all()
    assert data["date"].nunique() == 731


def test_lags_point_to_the_past(data):
    feats = make_features(data)
    one = feats[(feats["store"] == "S1") & (feats["category"] == "home")].set_index("date")
    day = pd.Timestamp("2024-06-15")
    assert one.loc[day, "lag_7"] == one.loc[day - pd.Timedelta(days=7), "sales"]
    assert one.loc[day, "lag_28"] == one.loc[day - pd.Timedelta(days=28), "sales"]
    assert min(LAGS) >= HORIZON


def test_features_do_not_see_the_future(data):
    """Changing sales after a cutoff must not change any feature up to cutoff + HORIZON."""
    cutoff = pd.Timestamp("2024-06-30")
    tampered = data.copy()
    tampered.loc[tampered["date"] > cutoff, "sales"] = 999_999
    a = make_features(data)
    b = make_features(tampered)
    window = a["date"] <= cutoff + pd.Timedelta(days=HORIZON)
    pd.testing.assert_frame_equal(a.loc[window, FEATURE_COLUMNS], b.loc[window, FEATURE_COLUMNS])


def test_folds_are_consecutive_weeks_ending_at_last_date(data):
    folds = make_folds(data["date"], n_folds=4)
    assert len(folds) == 4
    assert folds[-1][1] == data["date"].max()
    for (s1, e1), (s2, _) in pairwise(folds):
        assert (e1 - s1).days == HORIZON - 1
        assert s2 == e1 + pd.Timedelta(days=1)


def test_metrics_known_values():
    m = metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
    assert m["mae"] == 2.0
    assert m["wape_pct"] == pytest.approx(100 * 4 / 30, abs=0.01)
    assert m["bias_pct"] == 0.0


def test_model_beats_seasonal_naive(data):
    pred, folds = run_backtest(data, n_folds=3)
    assert len(folds) == 3
    model = metrics(pred["sales"].to_numpy(), pred["forecast_model"].to_numpy())
    naive = metrics(pred["sales"].to_numpy(), pred["forecast_naive"].to_numpy())
    assert model["wape_pct"] < naive["wape_pct"]
    assert (pred["forecast_model"] >= 0).all()
