"""Rolling-origin backtest: train up to a cutoff, forecast the next 13 weeks, move the cutoff on, repeat.

Metrics (computed over all series and weeks of a fold, then averaged over folds):
- WAPE  = sum |forecast - actual| / sum actual   (error as a share of volume; the usual planning metric)
- Bias  = sum (forecast - actual) / sum actual   (positive = over-forecasting)
- Interval coverage for the 10%-90% band (should be about 80%)

Run:  python -m forecast.backtest --data data --out reports
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .models import HORIZON, MODELS

CUTOFF_WEEKS = [104, 117, 130, 143]  # four origins; 143 + 13 = the last 156 weeks


def metrics(fc: pd.DataFrame, actual: pd.DataFrame) -> dict:
    m = fc.merge(actual[["series", "week", "units"]], on=["series", "week"]).dropna(subset=["forecast"])
    err = m.forecast - m.units
    out = {"wape": float(err.abs().sum() / m.units.sum()), "bias": float(err.sum() / m.units.sum())}
    if "lo" in m:
        out["coverage_80"] = float(((m.units >= m.lo) & (m.units <= m.hi)).mean())
    return out


def run(data: str, out: str) -> dict:
    df = pd.read_csv(Path(data) / "weekly_sales.csv", parse_dates=["week"])
    weeks = sorted(df.week.unique())
    folds = {name: [] for name in MODELS}
    detail = []
    for c in CUTOFF_WEEKS:
        cutoff = weeks[c - 1]
        for name, fn in MODELS.items():
            fc = fn(df, cutoff)
            m = metrics(fc, df)
            folds[name].append(m)
            detail.append(fc.assign(model=name, cutoff=cutoff))
    summary = {}
    for name, ms in folds.items():
        summary[name] = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
        summary[name]["wape_by_fold"] = [round(m["wape"], 4) for m in ms]
    results = {"horizon_weeks": HORIZON, "folds": len(CUTOFF_WEEKS), "series": int(df.series.nunique()),
               "models": summary}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "backtest.json").write_text(json.dumps(results, indent=2))
    pd.concat(detail).to_csv(o / "backtest_forecasts.csv", index=False)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))


if __name__ == "__main__":
    main()
