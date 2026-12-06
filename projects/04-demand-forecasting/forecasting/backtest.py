"""Rolling-origin backtest: gradient boosting vs. a seasonal-naive baseline.

Run:  python -m forecasting.backtest --out-dir artifacts/forecasting

For each of the last N weeks: train only on data before that week, forecast the
whole week (7 days ahead), then score. This mimics how the model would really be
used. (retrained weekly -> never seeing the future)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from forecasting.features import FEATURE_COLUMNS, HORIZON, make_features
from forecasting.generate import generate

SEED = 11


def metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """MAE, RMSE, WAPE (total absolute error / total actual) and bias."""
    err = forecast - actual
    return {
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "wape_pct": round(float(100 * np.abs(err).sum() / np.abs(actual).sum()), 2),
        "bias_pct": round(float(100 * err.sum() / actual.sum()), 2),
    }


def make_folds(dates: pd.Series, n_folds: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return (test_start, test_end) for the last n_folds consecutive weeks."""
    last = pd.Timestamp(dates.max())
    folds = []
    for k in range(n_folds, 0, -1):
        start = last - pd.Timedelta(days=HORIZON * k - 1)
        folds.append((start, start + pd.Timedelta(days=HORIZON - 1)))
    return folds


def new_model() -> HistGradientBoostingRegressor:
    # Poisson loss suits non-negative count targets like unit sales.
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
        categorical_features=[FEATURE_COLUMNS.index("series_id")], random_state=SEED,
    )  # fmt: skip


def run_backtest(df: pd.DataFrame, n_folds: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats = make_features(df).dropna(subset=["lag_28", "roll_mean_28"]).reset_index(drop=True)
    preds, fold_rows = [], []
    for i, (start, end) in enumerate(make_folds(feats["date"], n_folds), start=1):
        train = feats[feats["date"] < start]
        test = feats[(feats["date"] >= start) & (feats["date"] <= end)].copy()
        model = new_model().fit(train[FEATURE_COLUMNS], train["sales"])
        test["forecast_model"] = model.predict(test[FEATURE_COLUMNS])
        test["forecast_naive"] = test["lag_7"]  # same weekday last week
        test["fold"] = i
        preds.append(test)
        fold_rows.append(
            {"fold": i, "test_start": start.date().isoformat(),
             "wape_model": metrics(test["sales"], test["forecast_model"])["wape_pct"],
             "wape_naive": metrics(test["sales"], test["forecast_naive"])["wape_pct"]}
        )  # fmt: skip
    return pd.concat(preds, ignore_index=True), pd.DataFrame(fold_rows)


def save_plots(pred: pd.DataFrame, folds: pd.DataFrame, out_dir: Path) -> None:
    one = pred[(pred["store"] == "S1") & (pred["category"] == "grocery")]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(one["date"], one["sales"], color="black", lw=1.5, label="actual")
    ax.plot(one["date"], one["forecast_model"], label="gradient boosting")
    ax.plot(one["date"], one["forecast_naive"], ls="--", alpha=0.7, label="seasonal naive")
    ax.set(title="Store S1 grocery: 7-day-ahead forecasts over the backtest", ylabel="Units")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_vs_actual.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(folds))
    ax.bar(x - 0.2, folds["wape_naive"], width=0.4, label="seasonal naive")
    ax.bar(x + 0.2, folds["wape_model"], width=0.4, label="gradient boosting")
    ax.set_xticks(x, folds["test_start"], rotation=45, ha="right")
    ax.set(title="Error by backtest week (lower is better)", ylabel="WAPE %")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "wape_by_fold.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=12)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = generate(seed=SEED)
    pred, folds = run_backtest(df, n_folds=args.folds)
    summary = {
        "series": int(df.groupby(["store", "category"]).ngroups),
        "days": int(df["date"].nunique()),
        "folds": args.folds,
        "horizon_days": HORIZON,
        "model": metrics(pred["sales"].to_numpy(), pred["forecast_model"].to_numpy()),
        "seasonal_naive": metrics(pred["sales"].to_numpy(), pred["forecast_naive"].to_numpy()),
    }
    summary["wape_improvement_pct"] = round(
        100 * (1 - summary["model"]["wape_pct"] / summary["seasonal_naive"]["wape_pct"]), 1
    )
    (args.out_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
    folds.to_csv(args.out_dir / "backtest_folds.csv", index=False)
    save_plots(pred, folds, args.out_dir)
    print(folds.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
