"""Revision r1 (code review R1-04): how much the dew-point forecast changes when it
must be issued before the offer deadline.

    python experiments/rev_dew_lead.py

Fetches Open-Meteo's previous-runs `dew_point_2m_previous_day2` (the value the model
forecast about 48 h earlier, which for every hour of the operating day comes from a
run issued before 10:00 on the day before) at KIAH for the hours of
data/weather/kiah_dew_forecast_2024.csv, joins it with that file's ASOS
observations, and writes data/weather/kiah_dew_forecast_day2_2024.csv and
results/revision_r1/weather_lead/dew_lead_stats.json: the residual standard
deviation, mean absolute error and 95th percentile of |residual| of both products
over the same hours.
"""

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LAT, LON = 29.9844, -95.3414     # KIAH, as in fetch_kiah_weather_2025_2026.py
UA = {"User-Agent": "research-replay/1.0"}


def fetch_chunk(start: str, end: str) -> pd.DataFrame:
    url = ("https://previous-runs-api.open-meteo.com/v1/forecast"
           f"?latitude={LAT}&longitude={LON}"
           "&hourly=dew_point_2m_previous_day2"
           f"&start_date={start}&end_date={end}&timezone=GMT")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    return pd.DataFrame({"time": d["hourly"]["time"],
                         "dew_fc_day2_C": d["hourly"]["dew_point_2m_previous_day2"]})


def main():
    d1 = pd.read_csv(REPO / "data" / "weather" / "kiah_dew_forecast_2024.csv")
    d1["t"] = pd.to_datetime(d1["time"], utc=True)
    chunks = []
    for m in range(1, 13):
        s = pd.Timestamp(2024, m, 1)
        e = (s + pd.offsets.MonthEnd(0))
        chunks.append(fetch_chunk(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
        time.sleep(1.0)
    d2 = pd.concat(chunks, ignore_index=True)
    d2["t"] = pd.to_datetime(d2["time"]).dt.tz_localize("UTC")
    j = d1.merge(d2[["t", "dew_fc_day2_C"]], on="t", how="inner").dropna(
        subset=["dew_fc_day1_C", "dew_fc_day2_C", "dew_obs_C"])
    j["resid2_K"] = j["dew_obs_C"] - j["dew_fc_day2_C"]
    out = REPO / "data" / "weather" / "kiah_dew_forecast_day2_2024.csv"
    j[["time", "dew_fc_day2_C", "dew_obs_C", "resid2_K"]].to_csv(out, index=False)

    def stats(r):
        r = np.asarray(r, dtype=float)
        return {"std_K": float(r.std(ddof=1)), "mae_K": float(np.abs(r).mean()),
                "abs_q95_K": float(np.quantile(np.abs(r), 0.95)), "mean_K": float(r.mean())}
    res = {"hours": int(len(j)), "first": str(j["t"].min()), "last": str(j["t"].max()),
           "day1_previous_day1": stats(j["resid_K"]),
           "day2_previous_day2": stats(j["resid2_K"]),
           "source": "Open-Meteo previous-runs API, dew_point_2m_previous_day2, KIAH",
           "fetched": pd.Timestamp.now(tz="UTC").isoformat()}
    dst = REPO / "results" / "revision_r1" / "weather_lead"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "dew_lead_stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
