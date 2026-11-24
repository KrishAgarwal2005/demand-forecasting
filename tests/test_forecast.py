import numpy as np
import pandas as pd
import pytest

from forecast.backtest import metrics
from forecast.generate import TRUE_PROMO_LIFT, make
from forecast.insights import promo_effect
from forecast.models import HORIZON, gbm, seasonal_naive, visible


@pytest.fixture(scope="module")
def df():
    return make(seed=5)


def test_data_shape(df):
    assert df.series.nunique() == 60 and df.week.nunique() == 156
    assert (df.units > 0).all()


def test_promo_effect_is_recovered(df):
    est = promo_effect(df)
    assert abs(est["lift_pct"] - 100 * TRUE_PROMO_LIFT) < 3
    assert est["ci95_pct"][0] < est["lift_pct"] < est["ci95_pct"][1]


def test_visible_hides_the_future(df):
    cutoff = sorted(df.week.unique())[103]
    v = visible(df, cutoff)
    assert v[v.week > cutoff].units.isna().all() and v[v.week <= cutoff].units.notna().all()


def test_gbm_does_not_use_future_sales(df):
    weeks = sorted(df.week.unique())
    cutoff = weeks[103]
    changed = df.copy()
    changed.loc[changed.week > cutoff, "units"] = 1  # wreck every future value
    a = gbm(df, cutoff).sort_values(["series", "week"]).forecast.to_numpy()
    b = gbm(changed, cutoff).sort_values(["series", "week"]).forecast.to_numpy()
    assert np.allclose(a, b)


def test_forecast_covers_13_weeks_per_series(df):
    cutoff = sorted(df.week.unique())[103]
    fc = seasonal_naive(df, cutoff)
    assert fc.groupby("series").size().eq(HORIZON).all()


def test_metrics_wape_and_bias():
    actual = pd.DataFrame({"series": ["a", "a"], "week": [1, 2], "units": [100, 100]})
    fc = pd.DataFrame({"series": ["a", "a"], "week": [1, 2], "forecast": [110, 90]})
    m = metrics(fc, actual)
    assert m["wape"] == pytest.approx(0.10) and m["bias"] == pytest.approx(0.0)
