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

from .loaders import ERAS, ERCOT, PRICE_SCALE


def _eras_for(date: str) -> tuple:
    """The data eras a forecast for `date` may read.

    A 2023-2024 delivery date reads only the submission's files, exactly as before
    the later era was added; a later date also reads the 2023-2024 file, because
    its trailing window can reach back across the year boundary.
    """
    return (ERAS[0],) if date < "2025-01-01" else ERAS


def _read_eras(stem: str, eras: tuple) -> pd.DataFrame:
    """One table over the given eras, oldest first, submission rows unchanged."""
    frames = [pd.read_csv(ERCOT / f"{stem}_{e}.csv") for e in eras
              if (ERCOT / f"{stem}_{e}.csv").exists()]
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

# Days between the forecast issue and the delivery day. An offer for D is due at
# 10:00 on D-1, before D-1 has settled, so the newest fully observed day is D-2.
ISSUE_LAG_DAYS = 2
WINDOW_DAYS = 14
STATISTIC = "mean"


@lru_cache(maxsize=2)
def _capacity_table(eras: tuple = ERAS[:1]) -> pd.DataFrame:
    """Hourly ECRS clearing prices, indexed by (date, hour). RRS before ECRS existed."""
    df = _read_eras("as_mcpc", eras)
    df["date"] = pd.to_datetime(df["Delivery Date"]).dt.strftime("%Y-%m-%d")
    df["hour"] = df["Hour Ending"].str.slice(0, 2).astype(int) - 1
    price = df["ECRS"].astype(float)
    df["price"] = price.where(price.notna(),
                              df["RRS"].astype(float)) * PRICE_SCALE
    return df[["date", "hour", "price"]].dropna()


@lru_cache(maxsize=2)
def _realtime_table(eras: tuple = ERAS[:1]) -> pd.DataFrame:
    """Hourly means of the 15-minute real-time prices, indexed by (date, hour)."""
    df = _read_eras("rtm_spp_hb_houston", eras)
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
    eras = _eras_for(date)
    return {"pi_cap_hourly": _climatology(_capacity_table(eras), date, window_days,
                                          statistic),
            "rtm_hourly": _climatology(_realtime_table(eras), date, window_days,
                                       statistic)}


@lru_cache(maxsize=2)
def _dayahead_energy_table(eras: tuple = ERAS[:1]) -> pd.DataFrame:
    """Hourly day-ahead settlement point prices, indexed by (date, hour)."""
    df = _read_eras("dam_spp_hb_houston", eras)
    t = pd.to_datetime(df["Interval Start"], utc=True).dt.tz_convert("US/Central")
    df["date"] = t.dt.strftime("%Y-%m-%d")
    df["hour"] = t.dt.hour
    g = df.groupby(["date", "hour"], as_index=False)["SPP"].mean()
    g["SPP"] = g["SPP"] * PRICE_SCALE
    return g.rename(columns={"SPP": "price"})


def _previous_day(table: pd.DataFrame, date: str, fallback: np.ndarray) -> np.ndarray:
    """The 24 hourly values of the day before `date`; hours without one keep `fallback`."""
    prev = (dt.date.fromisoformat(date) - dt.timedelta(days=1)).isoformat()
    w = table[table["date"] == prev].groupby("hour")["price"].mean()
    return np.array([float(w.get(h, fallback[h])) for h in range(24)])


# Multiplicative forecast errors of the price-forecast ladder (revision E4). The
# factor is log-normal with mean one and the stated standard deviation, drawn per
# hour and per price stream from a generator fixed by the delivery date, so every
# replay seed sees the same forecast, as it does in the other modes.
NOISE_MODES = {"noise10": 0.10, "noise25": 0.25, "noise50": 0.50}


def _noisy(values: np.ndarray, date: str, stream: str, sigma: float) -> np.ndarray:
    from ..utils.stats import stable_seed
    s = float(np.sqrt(np.log1p(sigma ** 2)))
    rng = np.random.default_rng(stable_seed("price_noise", date, stream, sigma))
    z = rng.standard_normal(len(values))
    return np.asarray(values, dtype=float) * np.exp(s * z - 0.5 * s * s)


def offering_prices(date: str, realized: dict, mode: str = "causal") -> dict:
    """The price stream the offering rule uses, in the requested information mode.

    mode="causal"   the trailing climatology above, which is what a participant
                    holds at the deadline;
    mode="perfect"  the realized prices of the delivery day, which measures the
                    envelope against a decision no participant could make and is
                    reported as the value of perfect price information;
    mode="noise10" / "noise25" / "noise50"
                    the realized prices times a mean-one log-normal error with a
                    standard deviation of 10, 25 or 50 percent, per hour and per
                    stream (the error scenarios of the forecast ladder);
    mode="persist"  persistence: the previous day's day-ahead clearing prices
                    (capacity MCPC and energy SPP), which are published before the
                    offer deadline at 10:00 on the day before delivery.

    Settlement always uses `realized`, in every mode. The forecast decides which
    hours carry an obligation and how deep it is; the market pays what the hour
    actually cleared at.
    """
    if mode == "perfect" or mode in NOISE_MODES:
        rtm_h = np.asarray(realized["rtm_15min"], dtype=float).reshape(24, 4).mean(axis=1)
        cap = np.asarray(realized["pi_cap_hourly"], dtype=float)
        if mode == "perfect":
            return {"pi_cap_hourly": cap, "rtm_hourly": rtm_h}
        sigma = NOISE_MODES[mode]
        return {"pi_cap_hourly": _noisy(cap, date, "cap", sigma),
                "rtm_hourly": _noisy(rtm_h, date, "rt", sigma)}
    if mode == "persist":
        clim = forecast_day_prices(date)
        eras = _eras_for(date)
        return {"pi_cap_hourly": _previous_day(_capacity_table(eras), date,
                                               clim["pi_cap_hourly"]),
                "rtm_hourly": _previous_day(_dayahead_energy_table(eras), date,
                                            clim["rtm_hourly"])}
    if mode != "causal":
        raise ValueError(f"unknown price information mode {mode!r}")
    return forecast_day_prices(date)
