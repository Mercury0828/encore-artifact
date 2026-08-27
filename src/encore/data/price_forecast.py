"""Day-ahead price forecasts issued before the day-ahead market closes.

Why this module exists
----------------------
A day-ahead offer for delivery day D is submitted before the ERCOT day-ahead
market closes at 10:00 on D-1. The prices that settle that offer are not known
then. Evaluating the offering rule against the realized capacity and real-time
prices of D therefore measures a decision no participant could have made, and
the market value it reports is an upper bound rather than a result.

This module supplies the prices the rule is allowed to see. The forecast is
built the same way the workload forecast is: an hour-of-day climatology over a
trailing window, fit only on days the issuer had already observed. Nothing here
reads day D, and nothing reads D-1 either, because the settlement data for D-1
is not published before the D-1 morning deadline.

    pihat_cap[h] = trailing hour-of-day statistic of ECRS clearing prices
    pihat_rt[h]  = trailing hour-of-day statistic of real-time energy prices

The statistic is the trailing hour-of-day mean, over a window of fourteen days.
Both were chosen on 2023 alone, before the first replay week, so the evaluation
year is never consulted. Two criteria decided it. The offering objective is
linear in the capacity price, so the plug-in the rule needs is an estimate of the
mean and not of the typical value: on 2023 the trailing mean reproduces the
realized hourly mean to within half a percent at every window up to ninety days,
while the trailing median sits between two and six times too low and leaves a
rule fed by it offering into no hour at all. Among the unbiased candidates the
shortest window ranks the hours of a day best, capturing 94.3 percent of the
revenue of the six richest hours against 89.7 percent at ninety days, because a
short window follows the seasonal and scarcity regime the coming day belongs to.

Carrying the memory of a recent scarcity event forward is a property of this
forecast, not a defect of it. A participant that has just seen a week of
scarcity does raise what it expects tomorrow to pay.

What separates the two price streams in the offering rule
---------------------------------------------------------
The capacity price selects hours and sets the offer value. The real-time pair
prices the energy the activation shifts. Both are forecast here, and both are
settled at the realized prices by `market.settlement`, so a day on which the
forecast missed the scarcity hour is a day on which the offer sits in the wrong
hour and earns what that hour actually paid.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np
import pandas as pd

from .loaders import ERCOT, PRICE_SCALE

# Days between the forecast issue and the delivery day. An offer for D is due at
# 10:00 on D-1, before D-1 has settled, so the newest fully observed day is D-2.
ISSUE_LAG_DAYS = 2
WINDOW_DAYS = 14
STATISTIC = "mean"


@lru_cache(maxsize=1)
def _capacity_table() -> pd.DataFrame:
    """Hourly ECRS clearing prices, indexed by (date, hour). RRS before ECRS existed."""
    df = pd.read_csv(ERCOT / "as_mcpc_2023_2024.csv")
    df["date"] = pd.to_datetime(df["Delivery Date"]).dt.strftime("%Y-%m-%d")
    df["hour"] = df["Hour Ending"].str.slice(0, 2).astype(int) - 1
    price = df["ECRS"].astype(float)
    df["price"] = price.where(price.notna(),
                              df["RRS"].astype(float)) * PRICE_SCALE
    return df[["date", "hour", "price"]].dropna()


@lru_cache(maxsize=1)
def _realtime_table() -> pd.DataFrame:
    """Hourly means of the 15-minute real-time prices, indexed by (date, hour)."""
    df = pd.read_csv(ERCOT / "rtm_spp_hb_houston_2023_2024.csv")
    t = pd.to_datetime(df["Interval Start"], utc=True).dt.tz_convert("US/Central")
    df["date"] = t.dt.strftime("%Y-%m-%d")
    df["hour"] = t.dt.hour
    g = df.groupby(["date", "hour"], as_index=False)["SPP"].mean()
    g["SPP"] = g["SPP"] * PRICE_SCALE
    return g.rename(columns={"SPP": "price"})


def _climatology(table: pd.DataFrame, date: str, window_days: int,
                 statistic: str) -> np.ndarray:
    """Hour-of-day statistic over the observed window ending ISSUE_LAG_DAYS before `date`.

    Returns 24 values. An hour with no observation in the window falls back to
    the window's overall statistic, and an empty window falls back to zero, which
    is the price of information the issuer does not have.
    """
    end = dt.date.fromisoformat(date) - dt.timedelta(days=ISSUE_LAG_DAYS)
    start = end - dt.timedelta(days=window_days - 1)
    m = ((table["date"] >= start.isoformat()) & (table["date"] <= end.isoformat()))
    w = table[m]
    if w.empty:
        return np.zeros(24)
    agg = w.groupby("hour")["price"].median() if statistic == "median" \
        else w.groupby("hour")["price"].mean()
    overall = float(agg.median() if statistic == "median" else agg.mean())
    return np.array([float(agg.get(h, overall)) for h in range(24)])


def forecast_day_prices(date: str, window_days: int = WINDOW_DAYS,
                        statistic: str = STATISTIC) -> dict:
    """Prices the day-ahead offering rule is allowed to see for delivery day `date`.

    Keys mirror `loaders.load_day_prices`, so the offering rule reads the same
    field names whether it is given the forecast or the realization:
      'pi_cap_hourly' (24,)  forecast capacity clearing price   [$/MW-h]
      'rtm_hourly'    (24,)  forecast real-time energy price    [$/MWh]
    """
    return {"pi_cap_hourly": _climatology(_capacity_table(), date, window_days,
                                          statistic),
            "rtm_hourly": _climatology(_realtime_table(), date, window_days,
                                       statistic)}


def offering_prices(date: str, realized: dict, mode: str = "causal") -> dict:
    """The price stream the offering rule uses, in the requested information mode.

    mode="causal"   the trailing climatology above, which is what a participant
                    holds at the deadline;
    mode="perfect"  the realized prices of the delivery day, which measures the
                    envelope against a decision no participant could make and is
                    reported as the value of perfect price information.

    Settlement always uses `realized`, in both modes. The forecast decides which
    hours carry an obligation and how deep it is; the market pays what the hour
    actually cleared at.
    """
    if mode == "perfect":
        rtm_h = np.asarray(realized["rtm_15min"], dtype=float).reshape(24, 4).mean(axis=1)
        return {"pi_cap_hourly": np.asarray(realized["pi_cap_hourly"], dtype=float),
                "rtm_hourly": rtm_h}
    if mode != "causal":
        raise ValueError(f"unknown price information mode {mode!r}")
    return forecast_day_prices(date)
