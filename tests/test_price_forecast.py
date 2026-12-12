"""The day-ahead price forecast must not read the day it forecasts.

An offer for delivery day D is due before the day-ahead market closes at 10:00 on
D-1, when D-1 has not settled either. A forecast that touched either day would
report the value of a decision no participant could make, and the leak would be
invisible in the output, because a leaked forecast looks like a good one.
"""

import datetime as dt

import numpy as np
import pytest

from encore.data import price_forecast as pf
from encore.data.loaders import ERCOT

# These tests read the public ERCOT price record, which is not redistributed with
# the code; without it they are skipped (data/README.md says where it comes from).
pytestmark = pytest.mark.skipif(
    not (ERCOT / "as_mcpc_2023_2024.csv").exists(),
    reason="needs the ERCOT price record under data/ercot/")


def _shift(date: str, days: int) -> str:
    return (dt.date.fromisoformat(date) + dt.timedelta(days=days)).isoformat()


DATE = "2024-08-14"


def test_window_excludes_the_delivery_day_and_the_day_before():
    """The newest day the forecast may read is D-2."""
    tbl = pf._capacity_table()
    seen = []
    for lag in range(0, 5):
        d = _shift(DATE, -lag)
        m = tbl["date"] == d
        seen.append((lag, bool(m.any())))
    assert all(present for _, present in seen), "test dates missing from the archive"

    # Perturbing D or D-1 must not move the forecast; perturbing D-2 must.
    base = pf.forecast_day_prices(DATE)["pi_cap_hourly"]
    for lag, should_move in ((0, False), (1, False), (2, True)):
        pf._capacity_table.cache_clear()
        t = pf._capacity_table()
        t.loc[t["date"] == _shift(DATE, -lag), "price"] = 9999.0
        got = pf._climatology(t, DATE, pf.WINDOW_DAYS, pf.STATISTIC)
        moved = not np.allclose(got, base)
        assert moved == should_move, (
            f"lag {lag}: forecast {'moved' if moved else 'did not move'} when it "
            f"{'should' if should_move else 'must not'}")
    pf._capacity_table.cache_clear()


def test_forecast_is_a_function_of_the_date_alone():
    """Two calls for the same day agree, and different days generally differ."""
    a = pf.forecast_day_prices(DATE)["pi_cap_hourly"]
    b = pf.forecast_day_prices(DATE)["pi_cap_hourly"]
    assert np.array_equal(a, b)
    c = pf.forecast_day_prices(_shift(DATE, 40))["pi_cap_hourly"]
    assert not np.allclose(a, c)


def test_shapes_and_finiteness():
    for d in (DATE, "2024-01-15", "2024-10-16"):
        f = pf.forecast_day_prices(d)
        for k in ("pi_cap_hourly", "rtm_hourly"):
            v = np.asarray(f[k])
            assert v.shape == (24,)
            assert np.isfinite(v).all()


def test_perfect_mode_returns_the_realized_day():
    """The comparison arm must be the realization itself, not a smoothing of it."""
    from encore.data.loaders import load_day_prices
    r = load_day_prices(DATE)
    got = pf.offering_prices(DATE, r, mode="perfect")
    assert np.array_equal(got["pi_cap_hourly"], np.asarray(r["pi_cap_hourly"], float))
    assert got["rtm_hourly"] == pytest.approx(
        np.asarray(r["rtm_15min"], float).reshape(24, 4).mean(axis=1))


def test_unknown_mode_is_an_error():
    from encore.data.loaders import load_day_prices
    with pytest.raises(ValueError):
        pf.offering_prices(DATE, load_day_prices(DATE), mode="oracle")


def test_the_forecast_is_not_the_realization():
    """A capacity forecast that matched the scarcity day would be a leak.

    ERCOT capacity prices are extremely right-skewed. The trailing median is
    bounded by the recent typical level, so on a scarcity day it must sit far
    below what the day actually cleared.
    """
    from encore.data.loaders import load_day_prices
    scarcity = "2024-01-16"
    r = np.asarray(load_day_prices(scarcity)["pi_cap_hourly"], float)
    f = np.asarray(pf.forecast_day_prices(scarcity)["pi_cap_hourly"], float)
    assert r.max() > 10.0 * f.max(), (
        f"forecast peak {f.max():.1f} is not far below the realized peak "
        f"{r.max():.1f}; the window may be leaking")
