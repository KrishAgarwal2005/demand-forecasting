"""Business questions answered from the sales history (not the forecast):

1. Promotion effect: regression of log(units) on promo, controlling for each series, the week of the year
   (which also absorbs holiday weeks) and each market's trend. exp(coefficient) - 1 is the % lift,
   with a 95% confidence interval.
2. Seasonality: which weeks / categories peak.
3. Market growth: yearly growth by market.

Run:  python -m forecast.insights --data data --out reports
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def promo_effect(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["log_units"] = np.log(d.units)
    d["woy"] = d.week.dt.isocalendar().week.astype(int).clip(upper=52)
    d["t"] = (d.week - d.week.min()).dt.days / 365
    m = smf.ols("log_units ~ promo + C(series) + C(woy) + C(market):t", data=d).fit(cov_type="HC1")
    b, (lo, hi) = m.params["promo"], m.conf_int().loc["promo"]
    return {"lift_pct": round(100 * (np.exp(b) - 1), 1), "ci95_pct": [round(100 * (np.exp(lo) - 1), 1),
                                                                   round(100 * (np.exp(hi) - 1), 1)]}


def seasonality(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["woy"] = d.week.dt.isocalendar().week.astype(int).clip(upper=52)
    d["month"] = d.week.dt.month
    idx = d.groupby(["category", "month"]).units.mean().unstack()
    idx = idx.div(idx.mean(axis=1), axis=0)
    return {c: {"peak_month": int(idx.loc[c].idxmax()), "peak_index": round(float(idx.loc[c].max()), 2),
                "low_index": round(float(idx.loc[c].min()), 2)} for c in idx.index}


def market_growth(df: pd.DataFrame) -> dict:
    y = df.assign(year=df.week.dt.year).groupby(["market", "year"]).units.sum().unstack()
    return {m: round(float((y.loc[m, 2025] / y.loc[m, 2024] - 1) * 100), 1) for m in y.index}


def run(data: str, out: str) -> dict:
    df = pd.read_csv(Path(data) / "weekly_sales.csv", parse_dates=["week"])
    res = {"promo_effect": promo_effect(df), "seasonality": seasonality(df),
           "market_growth_2025_vs_2024_pct": market_growth(df)}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "insights.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))


if __name__ == "__main__":
    main()
