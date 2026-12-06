"""Synthetic daily unit sales for several store x category series.

Each series combines a trend, weekly and yearly seasonality, holiday peaks,
planned promotions and count noise: the patterns reflect real retail demand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STORES = ["S1", "S2", "S3", "S4", "S5"]
CATEGORIES = ["grocery", "home"]
WEEKDAY_EFFECT = np.array([0.90, 0.85, 0.90, 0.95, 1.10, 1.35, 1.20])  # Mon..Sun


def holiday_multiplier(dates: pd.DatetimeIndex) -> np.ndarray:
    mult = np.ones(len(dates))
    for year in sorted(set(dates.year)):
        # Black Friday = the day after the 4th Thursday of November
        nov = pd.date_range(f"{year}-11-01", f"{year}-11-30")
        black_friday = nov[nov.dayofweek == 3][3] + pd.Timedelta(days=1)
        mult[dates == black_friday] *= 2.2
        dec = (dates >= f"{year}-12-10") & (dates <= f"{year}-12-24")
        mult[dec] *= 1.35
        mult[dates == f"{year}-12-25"] *= 0.1  # stores mostly closed
    return mult


def generate(start: str = "2022-01-01", end: str = "2024-12-31", seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    holidays = holiday_multiplier(dates)
    frames = []
    for store in STORES:
        for cat in CATEGORIES:
            base = rng.uniform(40, 120) * (1.6 if cat == "grocery" else 1.0)
            trend = 1 + rng.uniform(-0.05, 0.25) * t / len(t)
            promo = rng.random(len(dates)) < 0.06
            mean = (
                base
                * trend
                * WEEKDAY_EFFECT[dates.dayofweek]
                * (yearly if cat == "home" else 1 + 0.4 * (yearly - 1))
                * holidays
                * np.where(promo, 1.3, 1.0)
            )
            # Negative binomial noise: over-dispersed counts, like real sales.
            sales = rng.negative_binomial(n=20, p=20 / (20 + mean))
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store": store,
                        "category": cat,
                        "promo": promo.astype(int),
                        "sales": sales,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)
