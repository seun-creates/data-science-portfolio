"""Leak-free features for forecasting up to HORIZON days ahead.

Rule: when forecasting day t from information available at the end of day t - HORIZON,
every sales-based feature must use data from day t - HORIZON or earlier. So all lags
are >= HORIZON and rolling windows are computed on the series shifted by HORIZON.
Calendar features and planned promotions are known in advance, so they are safe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 7
LAGS = [7, 14, 21, 28, 364]
ROLLING_WINDOWS = [7, 28]
SERIES_KEYS = ["store", "category"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features to a long table with columns date, store, category, promo, sales."""
    out = df.sort_values([*SERIES_KEYS, "date"]).reset_index(drop=True).copy()
    grouped = out.groupby(SERIES_KEYS, sort=False)["sales"]

    for lag in LAGS:
        out[f"lag_{lag}"] = grouped.shift(lag)
    shifted = grouped.shift(HORIZON)
    for w in ROLLING_WINDOWS:
        out[f"roll_mean_{w}"] = shifted.groupby([out[k] for k in SERIES_KEYS]).transform(
            lambda s, w=w: s.rolling(w, min_periods=w).mean()
        )

    dates = pd.DatetimeIndex(out["date"])
    out["dayofweek"] = dates.dayofweek
    out["month"] = dates.month
    out["doy_sin"] = np.sin(2 * np.pi * dates.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * dates.dayofyear / 365.25)
    # Holiday calendar flags: known in advance, like any store's calendar.
    thanksgiving_week = (dates.month == 11) & (dates.day >= 23) & (dates.day <= 29)
    out["is_black_friday"] = (thanksgiving_week & (dates.dayofweek == 4)).astype(int)
    december = dates.month == 12
    out["is_xmas_run_up"] = (december & (dates.day >= 10) & (dates.day <= 24)).astype(int)
    out["is_xmas_day"] = (december & (dates.day == 25)).astype(int)
    out["series_id"] = (out["store"] + "_" + out["category"]).astype("category").cat.codes
    return out


FEATURE_COLUMNS = [
    *[f"lag_{lag}" for lag in LAGS],
    *[f"roll_mean_{w}" for w in ROLLING_WINDOWS],
    "dayofweek", "month", "doy_sin", "doy_cos",
    "is_black_friday", "is_xmas_run_up", "is_xmas_day", "promo", "series_id",
]  # fmt: skip
