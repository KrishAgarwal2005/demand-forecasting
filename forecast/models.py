"""Forecasting models. Every function takes the full table and a cutoff week and may only use
sales up to the cutoff (later sales are blanked out before anything is computed), so there is no leakage.

- seasonal_naive: same week last year
- holt_winters: exponential smoothing with trend and yearly seasonality, fitted per series
- gbm: one gradient boosting model for all series, using lagged sales (at least 13 weeks back, so a 13-week
  forecast never needs a value it would not have), calendar, promo, price and product/market. It also gives
  a 10%-90% prediction interval through quantile loss.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

HORIZON = 13
FEATURES = ["lag13", "lag26", "lag52", "mean13_16", "week_of_year", "promo", "price_index", "holiday_week",
            "product_code", "market_code"]


def visible(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    d = df.copy()
    d.loc[d.week > cutoff, "units"] = np.nan
    return d


def target_weeks(df, cutoff):
    weeks = sorted(df.week.unique())
    return [w for w in weeks if w > cutoff][:HORIZON]


def seasonal_naive(df, cutoff) -> pd.DataFrame:
    d = visible(df, cutoff).set_index(["series", "week"]).units
    out = df[df.week.isin(target_weeks(df, cutoff))][["series", "week"]].copy()
    last_year = [d.get((s, w - pd.Timedelta(weeks=52)), np.nan) for s, w in zip(out.series, out.week, strict=True)]
    out["forecast"] = last_year
    return out


def holt_winters(df, cutoff) -> pd.DataFrame:
    d = visible(df, cutoff)
    weeks = target_weeks(df, cutoff)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for series, g in d[d.week <= cutoff].groupby("series"):
            y = g.sort_values("week").units.to_numpy(dtype=float)
            fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=52,
                                       initialization_method="estimated").fit()
            rows += [{"series": series, "week": w, "forecast": f}
                     for w, f in zip(weeks, fit.forecast(HORIZON), strict=True)]
    return pd.DataFrame(rows)


def _features(df, cutoff) -> pd.DataFrame:
    d = visible(df, cutoff).sort_values(["series", "week"]).reset_index(drop=True)
    g = d.groupby("series").units
    d["lag13"], d["lag26"], d["lag52"] = g.shift(13), g.shift(26), g.shift(52)
    d["mean13_16"] = g.transform(lambda s: s.shift(13).rolling(4).mean())
    d["week_of_year"] = d.week.dt.isocalendar().week.astype(int).clip(upper=52)
    d["product_code"] = d["product"].astype("category").cat.codes
    d["market_code"] = d["market"].astype("category").cat.codes
    return d


def gbm(df, cutoff, quantiles=(0.1, 0.9)) -> pd.DataFrame:
    d = _features(df, cutoff)
    train = d[(d.week <= cutoff)].dropna(subset=FEATURES + ["units"])
    weeks = target_weeks(df, cutoff)
    test = d[d.week.isin(weeks)]
    cat = [FEATURES.index("product_code"), FEATURES.index("market_code")]
    y = np.log1p(train.units)

    def fit(**kw):
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                             categorical_features=cat, random_state=0, **kw).fit(train[FEATURES], y)

    out = test[["series", "week"]].copy()
    out["forecast"] = np.expm1(fit().predict(test[FEATURES]))
    lo, hi = quantiles
    out["lo"] = np.expm1(fit(loss="quantile", quantile=lo).predict(test[FEATURES]))
    out["hi"] = np.expm1(fit(loss="quantile", quantile=hi).predict(test[FEATURES]))
    return out


MODELS = {"Seasonal naive": seasonal_naive, "Holt-Winters": holt_winters, "Gradient boosting": gbm}
