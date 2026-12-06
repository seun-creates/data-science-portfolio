# 04 · Retail Demand Forecasting

Forecasts daily unit sales 7 days ahead for 10 store × category series, and proves the model is better than a simple baseline using a backtest that never peeks at the future.

## Problem
Stores order stock about a week ahead. Too little means empty shelves; too much means waste. The data (3 years, synthetic) has trend, weekly and yearly seasonality. (Black Friday & Christmas peaks + planned promotions + realistic count noise)

## Approach
- **Leak-free features:** every sales-based feature uses data at least 7 days old
  (lags 7–364, rolling means on the 7-day-shifted series). A test proves that changing
  future sales does not change any feature.
- **Known-in-advance features:** calendar, holiday flags, planned promotions.
- **Model:** gradient boosting with Poisson loss (suits non-negative counts).
- **Rolling-origin backtest:** for each of the last 12 weeks, retrain on everything
  before that week and forecast the whole week, exactly as it would run in production.
- **Baseline:** seasonal naive (same weekday last week). A model that can't beat this
  isn't worth deploying.

## Results (12 weekly folds, Oct–Dec 2024)
| Method | MAE (units) | WAPE | Bias |
| --- | --- | --- | --- |
| Seasonal naive | 33.4 | 32.3% | +1.1% |
| **Gradient boosting** | **22.6** | **21.9%** | −1.7% |

**32% lower error than the baseline**, and better in all 12 weeks.

![Forecast vs actual](../../docs/forecasting/forecast_vs_actual.png)
![WAPE by fold](../../docs/forecasting/wape_by_fold.png)

## Error analysis
- The noise in the data alone implies a WAPE of roughly 19–20%, so 21.9% is close to the best achievable.
- The biggest miss is Christmas Day: stores are nearly closed, but only two past Christmases exist in training. (Fix w/ business rules in production)

## Run it
```bash
make forecast     # from the repo root
pytest projects/04-demand-forecasting -q
```

## Skills shown
time-series feature engineering · data-leakage prevention · rolling-origin backtesting ·
baseline comparison · Poisson regression with gradient boosting · error analysis
