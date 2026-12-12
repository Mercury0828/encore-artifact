"""Revision R1.2a — Fig. B, one week of the measured inputs the replay reads.

(a) IT heat load of the hall over seven held-out days of the PAI 2020 trace,
    reconstructed from the measured GPU utilization and scaled to 1 MW, with the
    day-ahead job-aware forecast the offering reads (both exported by
    build_jobaware_forecast.py on one time axis);
(b) the hall's outdoor dew point at Houston (KIAH ASOS) and the archived
    24-hour-ahead forecast, 12-18 August 2024 (the humid case-study week);
(c) the ERCOT day-ahead ECRS clearing price over the same week.

Output: paper_apen/figs/inputs_week.{pdf,png} and the plotted series as CSV in
results/revision_r1/figs/.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from encore.utils.plotting import use_style  # noqa: E402

TRACE = REPO / "data" / "traces" / "alibaba2020"
SERIES = REPO / "results" / "revision_r1" / "figs" / "jobaware_series_5min.csv"
WEATHER = REPO / "data" / "weather" / "kiah_dew_forecast_2024.csv"
ASD = REPO / "data" / "ercot" / "as_mcpc_2023_2024.csv"
OUT_FIG = REPO / "paper_apen" / "figs" / "inputs_week"
OUT_CSV = REPO / "results" / "revision_r1" / "figs"
DAYS = list(range(31, 38))                 # seven held-out (evaluation-block) days
WEEK = ("2024-08-12", "2024-08-18")        # the humid case-study week


def heat_week():
    # The hall load and the day-ahead forecast on the forecast builder's own time
    # axis (ENCORE_JOBAWARE_SERIES export of build_jobaware_forecast.py). Their
    # difference reproduces the residuals the replay reads to 2e-10 W, and the
    # forecast is constant within each hour. (An earlier version paired the
    # residual archive with the untrimmed hall profile, whose day index is offset
    # and whose load is built differently; per-comment review R1 of R1.2a.)
    s = pd.read_csv(SERIES)
    s = s[s["day"].isin(DAYS)].sort_values("t_s")
    return pd.DataFrame({"day": s["day"], "t_h": (s["t_s"] - DAYS[0] * 86400) / 3600.0,
                         "load_kW": s["load_kW"], "forecast_kW": s["forecast_kW"]})


def dew_week():
    w = pd.read_csv(WEATHER, parse_dates=["time"])
    w["local"] = w["time"].dt.tz_convert("US/Central")
    w = w[(w["local"].dt.strftime("%Y-%m-%d") >= WEEK[0])
          & (w["local"].dt.strftime("%Y-%m-%d") <= WEEK[1])]
    t0 = pd.Timestamp(WEEK[0], tz="US/Central")
    w = w.assign(t_h=(w["local"] - t0).dt.total_seconds() / 3600.0)
    return w[["t_h", "dew_obs_C", "dew_fc_day1_C"]]


def price_week():
    a = pd.read_csv(ASD)
    a["date"] = pd.to_datetime(a["Delivery Date"]).dt.strftime("%Y-%m-%d")
    a = a[(a["date"] >= WEEK[0]) & (a["date"] <= WEEK[1])].copy()
    a["hour"] = a["Hour Ending"].str.slice(0, 2).astype(int) - 1
    day0 = pd.Timestamp(WEEK[0])
    a["t_h"] = (pd.to_datetime(a["date"]) - day0).dt.days * 24 + a["hour"]
    return a.sort_values("t_h")[["t_h", "ECRS"]]


def main():
    use_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7})
    hw, dw, pw = heat_week(), dew_week(), price_week()
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    hw.to_csv(OUT_CSV / "inputs_week_heat.csv", index=False)
    dw.to_csv(OUT_CSV / "inputs_week_dew.csv", index=False)
    pw.to_csv(OUT_CSV / "inputs_week_ecrs.csv", index=False)

    plt.rcParams.update({"xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.grid": False})
    fig, ax = plt.subplots(3, 1, figsize=(137 / 25.4, 4.6), constrained_layout=True)
    leg = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False,
               borderaxespad=0.1, handlelength=1.8)
    ax[0].plot(hw["t_h"], hw["load_kW"], color="0.15", lw=0.8, label="from measured GPU use", zorder=2)
    ax[0].plot(hw["t_h"], hw["forecast_kW"], color="#1f77b4", lw=1.0, ls=(0, (5, 2)), drawstyle="steps-post",
               label="day-ahead forecast", zorder=3)
    ax[0].set_ylabel("heat load (kW)")
    ax[0].set_xlabel("held-out PAI 2020 days (1 MW hall), hours")
    ax[0].legend(**leg)
    ax[0].set_title("(a) workload", loc="left", fontsize=8)

    ax[1].plot(dw["t_h"], dw["dew_obs_C"], color="0.15", lw=0.8, label="observed", zorder=2)
    ax[1].plot(dw["t_h"], dw["dew_fc_day1_C"], color="#d62728", lw=1.0, ls=(0, (5, 2)),
               label="24-h forecast", zorder=3)
    ax[1].axhline(8.0, color="0.45", lw=0.8, ls=":", label="hall setpoint")
    ax[1].set_ylabel("dew point (°C)")
    ax[1].set_ylim(4, None)
    ax[1].legend(**leg)
    ax[1].set_title("(b) weather, Houston", loc="left", fontsize=8)
    ax[1].tick_params(labelbottom=False)

    ax[2].step(pw["t_h"], pw["ECRS"], where="post", color="#2ca02c", lw=1.0)
    ax[2].set_ylabel("price ($/MW-h)")
    ax[2].set_xlabel("hours from 12 Aug 2024, 00:00")
    ax[2].set_title("(c) day-ahead ECRS clearing price", loc="left", fontsize=8)
    for a in ax:
        a.set_xlim(0, 168)
        a.set_xticks(range(0, 169, 24))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG.with_suffix(".pdf"))
    fig.savefig(OUT_FIG.with_suffix(".png"), dpi=300)
    print("written", OUT_FIG, len(hw), len(dw), len(pw))


if __name__ == "__main__":
    main()
