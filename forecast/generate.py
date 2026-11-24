"""Synthetic weekly sales for a beverage company (no real company data).

12 products x 5 markets = 60 series, 156 weeks (3 years). Built-in truths, so the analysis can be checked:
- yearly seasonality (strong for beer and cider, mild for non-alcoholic), a December bump and a few event weeks
- each market grows or shrinks at its own rate
- a promotion (about 12% of weeks per series) lifts sales by a true +25%
- random noise of about 10% per week

Run:  python -m forecast.generate --out data --seed 11
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TRUE_PROMO_LIFT = 0.25
CATEGORIES = {"Premium Lager": 0.28, "Mainstream Lager": 0.22, "Craft Ale": 0.18, "Cider": 0.30,
              "Light Beer": 0.20, "Non-Alcoholic Beer": 0.08}
MARKETS = {"North": 0.06, "South": 0.02, "East": -0.03, "West": 0.09, "Central": 0.0}  # yearly growth
WEEKS = 156


def make(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=WEEKS, freq="W-MON")
    woy = dates.isocalendar().week.to_numpy().clip(max=52)
    rows = []
    products = [(f"{cat} {size}", cat) for cat in CATEGORIES for size in ("330ml", "500ml")]
    for product, cat in products:
        phase = rng.uniform(8, 14)
        for market, growth in MARKETS.items():
            base = rng.lognormal(np.log(900), 0.5)
            t = np.arange(WEEKS) / 52
            season = 1 + CATEGORIES[cat] * np.sin(2 * np.pi * (woy - phase) / 52)
            holiday = np.where(np.isin(woy, [51, 52]), 1.18, 1.0) * np.where(np.isin(woy, [14, 27, 36]), 1.08, 1.0)
            promo = rng.random(WEEKS) < 0.12
            sales = (base * (1 + growth) ** t * season * holiday * np.where(promo, 1 + TRUE_PROMO_LIFT, 1.0)
                     * np.exp(rng.normal(0, 0.10, WEEKS)))
            rows.append(pd.DataFrame({"week": dates, "product": product, "category": cat, "market": market,
                                      "promo": promo.astype(int), "price_index": np.where(promo, 0.85, 1.0),
                                      "holiday_week": np.isin(woy, [51, 52, 14, 27, 36]).astype(int),
                                      "units": np.round(sales).astype(int)}))
    df = pd.concat(rows, ignore_index=True)
    df["series"] = df["product"] + " | " + df["market"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = make(args.seed)
    df.to_csv(out / "weekly_sales.csv", index=False)
    print(f"{df.series.nunique()} series, {len(df):,} rows, {df.week.min().date()} to {df.week.max().date()}")


if __name__ == "__main__":
    main()
