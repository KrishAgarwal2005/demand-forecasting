"""Summary chart -> docs/summary.png.  Run: python -m forecast.charts"""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GREY, LIGHT, BLUE = "#8a8f98", "#b9c4d0", "#2e74b5"


def main(data="data", reports="reports", out="docs/summary.png"):
    bt = json.loads((Path(reports) / "backtest.json").read_text())["models"]
    ins = json.loads((Path(reports) / "insights.json").read_text())
    df = pd.read_csv(Path(data) / "weekly_sales.csv", parse_dates=["week"])
    fc = pd.read_csv(Path(reports) / "backtest_forecasts.csv", parse_dates=["week", "cutoff"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    names = list(bt)
    bars = axes[0].bar(names, [100 * bt[n]["wape"] for n in names], color=[LIGHT, GREY, BLUE])
    for b, n in zip(bars, names, strict=True):
        label = f"{100 * bt[n]['wape']:.1f}%"
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), label, ha="center", va="bottom")
    axes[0].set_title("Forecast error (WAPE), 13 weeks ahead\nlower is better, 4 backtest folds", fontsize=10)
    axes[0].tick_params(axis="x", labelsize=8)
    last = fc.cutoff.max()
    g = fc[(fc.model == "Gradient boosting") & (fc.cutoff == last)].groupby("week")[["forecast", "lo", "hi"]].sum()
    actual = df.groupby("week").units.sum()
    axes[1].plot(actual.index, actual / 1000, color=GREY, lw=1.2, label="Actual")
    axes[1].plot(g.index, g.forecast / 1000, color=BLUE, lw=2, label="Forecast")
    axes[1].fill_between(g.index, g.lo / 1000, g.hi / 1000, color=BLUE, alpha=0.2, label="10-90% range")
    axes[1].set_xlim(last - pd.Timedelta(weeks=40), g.index.max())
    axes[1].set_title("Total units ('000), last fold", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    p = ins["promo_effect"]
    err = [[p["lift_pct"] - p["ci95_pct"][0]], [p["ci95_pct"][1] - p["lift_pct"]]]
    axes[2].errorbar([0], [p["lift_pct"]], yerr=err, fmt="o", color=BLUE, capsize=6)
    axes[2].axhline(25, color=GREY, ls="--", lw=1)
    axes[2].text(0.06, 25.15, "true effect built into the data: +25%", fontsize=8, color=GREY)
    axes[2].set_xlim(-0.5, 0.9)
    axes[2].set_ylim(20, 30)
    axes[2].set_xticks([])
    axes[2].set_title("Promotion lift estimated from sales (%)\nwith 95% confidence interval", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main()
