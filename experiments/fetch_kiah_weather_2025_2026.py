"""Data acquisition for revision E2 / E3-B — KIAH weather for 2025-2026.

The same two records the submission's 2024 replay reads, for the later era, in
the same schemas (`loaders.load_day_weather` picks them by delivery date):

  data/weather/kiah_asos_2025_2026.csv         station,valid,tmpf,dwpf,relh
      IEM ASOS archive, Houston Intercontinental (IAH), the query of
      `fetch_multiclimate_asos.py`;
  data/weather/kiah_dew_forecast_2025_2026.csv time,dew_fc_day1_C,dew_obs_C,resid_K
      Open-Meteo previous-runs API `dew_point_2m_previous_day1` (the value the
      model forecast about 24 h earlier), joined with the hourly ASOS dew point,
      as `fetch_nwp_dew.py` does for 2024.

Usage: python experiments/fetch_kiah_weather_2025_2026.py
"""

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from encore.utils.provenance import write_manifest  # noqa: E402

OUT = REPO / "data" / "weather"
LAT, LON = 29.9844, -95.3414     # KIAH, as in fetch_nwp_dew.py
UA = {"User-Agent": "encore-research"}
FIRST, LAST = "2025-01-01", "2026-11-30"


def fetch_asos() -> pd.DataFrame:
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
           "?station=IAH&data=tmpf&data=dwpf&data=relh"
           "&year1=2024&month1=12&day1=31&year2=2026&month2=12&day2=2"
           "&tz=UTC&format=onlycomma&latlon=no&missing=empty&trace=empty"
           "&direct=no&report_type=3")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=600) as r:
        return pd.read_csv(io.StringIO(r.read().decode()), parse_dates=["valid"])


def fetch_chunk(start, end) -> pd.DataFrame:
    url = ("https://previous-runs-api.open-meteo.com/v1/forecast"
           f"?latitude={LAT}&longitude={LON}"
           "&hourly=dew_point_2m_previous_day1"
           f"&start_date={start}&end_date={end}&timezone=UTC")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return pd.DataFrame({"time": d["hourly"]["time"],
                         "dew_fc_day1_C": d["hourly"]["dew_point_2m_previous_day1"]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    obs = fetch_asos().dropna(subset=["tmpf", "dwpf"])
    obs_path = OUT / "kiah_asos_2025_2026.csv"
    obs.to_csv(obs_path, index=False, date_format="%Y-%m-%d %H:%M")
    print(f"ASOS: {len(obs)} rows, {obs['valid'].min()} -> {obs['valid'].max()}", flush=True)

    chunks = []
    months = pd.date_range(FIRST, pd.Timestamp(LAST) + pd.Timedelta(days=1), freq="MS")
    for a, b in zip(months[:-1], list(months[1:])):
        end = min((b - pd.Timedelta(days=1)).date(), pd.Timestamp(LAST).date())
        chunks.append(fetch_chunk(a.date(), end))
        print(f"{a.date()}..{end}: {len(chunks[-1])} rows", flush=True)
        time.sleep(1.0)                      # be polite to the free API
    fc = pd.concat(chunks, ignore_index=True)
    fc["time"] = pd.to_datetime(fc["time"], utc=True)
    fc = fc.dropna().set_index("time")
    dew_obs = ((obs.set_index(obs["valid"].dt.tz_localize("UTC"))["dwpf"] - 32) * 5 / 9)
    dew_obs = dew_obs.resample("1h").mean().interpolate()
    df = fc.join(dew_obs.rename("dew_obs_C"), how="inner").dropna()
    df["resid_K"] = df["dew_obs_C"] - df["dew_fc_day1_C"]
    df.to_csv(OUT / "kiah_dew_forecast_2025_2026.csv")
    stats = {"asos_rows": int(len(obs)), "n_hours": int(len(df)),
             "first": str(df.index.min()), "last": str(df.index.max()),
             "resid_std_K": float(df["resid_K"].std()),
             "resid_bias_K": float(df["resid_K"].mean()),
             "resid_q95_K": float(df["resid_K"].quantile(0.95)),
             "resid_q99_K": float(df["resid_K"].quantile(0.99))}
    print(json.dumps(stats, indent=2))
    write_manifest(OUT / "provenance_kiah_weather_2025_2026.json", seed=None,
                   extra={"experiment": "fetch_kiah_weather_2025_2026 (revision E2 / E3-B)",
                          "asos": "IEM ASOS archive, station IAH",
                          "forecast": "open-meteo previous-runs API, dew_point_2m_previous_day1",
                          **stats})


if __name__ == "__main__":
    main()
