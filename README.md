# Weekly Demand Forecasting for a Beverage Company

Forecasts weekly unit sales 13 weeks ahead for 60 product-market series, tests the forecasts honestly,
measures what a promotion really does, and produces an automatic report for each market team.

![Summary](docs/summary.png)

**The data is synthetic:** 12 products (6 categories) x 5 markets, 156 weeks. Because the true promotion lift (+25%),
seasonality and market growth are built in, the analysis can be checked. No real company data.

## Results

| Model | Error (WAPE), 13 weeks ahead | Bias |
|---|---|---|
| Seasonal naive (same week last year) | 14.3% | -2.8% |
| Holt-Winters (per series) | 12.5% | -0.5% |
| **Gradient boosting (one model, all series)** | **10.1%** | -1.2% |

- Backtest: 4 rolling-origin folds (train up to a week, forecast the next 13, move on). WAPE = total absolute error
  divided by total sales. The gradient boosting model beats the naive baseline in every fold (10.0 to 10.2% vs 13.7 to 14.7%).
- **Promotion effect:** estimated +24.8% (95% CI +23.9% to +25.7%) from a regression with series, week-of-year and
  market-trend controls; the true value built into the data is +25%.
- **Honest limit:** the 10-90% prediction range covers 68% of actual values, not the 80% it should. It is too narrow
  and would need calibrating (for example with conformal prediction) before anyone planned stock on it.
- Seasonality and market growth are in `reports/insights.json` (for example Cider peaks in May, Premium Lager in June).

## How leakage is avoided

Every model blanks out sales after the cutoff before computing anything. The gradient boosting model only uses sales
at least 13 weeks old (lag 13, 26, 52), so a 13-week forecast never needs a number it would not have. A test wrecks
all future sales and checks that the forecast does not change.

## Files

| File | What it does |
|---|---|
| `forecast/generate.py` | Synthetic weekly sales with known truths |
| `forecast/models.py` | Seasonal naive, Holt-Winters, gradient boosting with 10-90% range |
| `forecast/backtest.py` | Rolling-origin backtest: WAPE, bias, interval coverage |
| `forecast/insights.py` | Promotion lift (regression), seasonality, market growth |
| `forecast/report.py` | One Excel file per market: 13-week forecast, range, last accuracy, flag on weak products |
| `forecast/charts.py` | Summary chart |

## Run

```bash
pip install -r requirements.txt
python -m forecast.generate
python -m forecast.backtest      # about 25 seconds
python -m forecast.insights
python -m forecast.report        # reports/markets/forecast_<market>.xlsx
python -m forecast.charts
pytest -q                        # 6 tests
```
