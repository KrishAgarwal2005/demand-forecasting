"""Automated market report: one Excel file per market with the next 13 weeks of forecasts (with a
10%-90% range), last-backtest accuracy per product, and a flag on products whose forecast is unreliable.

Run:  python -m forecast.report --data data --out reports/markets
"""

import argparse
from pathlib import Path

import pandas as pd

from .models import gbm

WAPE_FLAG = 0.15


def build(data: str, out: str, cutoff_week: int = 143) -> list[str]:
    df = pd.read_csv(Path(data) / "weekly_sales.csv", parse_dates=["week"])
    weeks = sorted(df.week.unique())
    back = gbm(df, weeks[cutoff_week - 14])  # one fold earlier: forecast vs what really happened
    actual = df[["series", "week", "units"]]
    b = back.merge(actual, on=["series", "week"])
    acc = b.assign(err=(b.forecast - b.units).abs()).groupby("series").agg(err=("err", "sum"), units=("units", "sum"))
    acc["wape"] = acc.err / acc.units
    future = gbm(df, weeks[cutoff_week - 1])
    future["product"] = future.series.str.split(" \\| ").str[0]
    future["market"] = future.series.str.split(" \\| ").str[1]
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    files = []
    for market, g in future.groupby("market"):
        tab = g.groupby("product")[["forecast", "lo", "hi"]].sum().round(0).astype(int)
        tab["last_backtest_wape"] = [acc.loc[f"{p} | {market}", "wape"] for p in tab.index]
        tab["flag"] = tab.last_backtest_wape.map(lambda w: "check with market team" if w > WAPE_FLAG else "ok")
        tab["last_backtest_wape"] = tab.last_backtest_wape.round(3)
        weekly = g.pivot_table(index="week", columns="product", values="forecast").round(0)
        path = o / f"forecast_{market}.xlsx"
        with pd.ExcelWriter(path) as xl:
            tab.reset_index().to_excel(xl, sheet_name="13-week summary", index=False)
            weekly.reset_index().to_excel(xl, sheet_name="Weekly forecast", index=False)
        files.append(str(path))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/markets")
    args = ap.parse_args()
    print("\n".join(build(args.data, args.out)))


if __name__ == "__main__":
    main()
