"""Data acquisition — day-ahead dew-point forecasts and observations for four climates.

Reviewer #2 asked for the study to run outside a single humid-subtropical site.
This script builds the same real forecast-residual record that
`fetch_nwp_dew.py` builds for Houston, for three further climates that bracket
the range a US data-center operator actually sees.

    IAH  Houston      humid subtropical, the design site
    DEN  Denver       semi-arid continental, cold and dry
    MIA  Miami        tropical monsoon, hot and persistently humid
    PHX  Phoenix      hot desert, extreme dry-bulb with a monsoon season

Two sources are joined per site, both public and both real measurements rather
than models of measurements.

    forecast   Open-Meteo previous-runs API, `dew_point_2m_previous_day1`, the
               value the model issued about 24 h ahead for that hour
    observed   Iowa Environmental Mesonet ASOS archive, hourly `dwpf`

The residual is observed minus forecast, in kelvin, which is what the
condensation floor of the envelope is exposed to. Output per site is
`data/weather/<icao>_dew_forecast_2024.csv` with columns matching the Houston
file, so the loaders read every site through one path.
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import json
import urllib.request

import pandas as pd

from encore.utils.provenance import write_manifest

OUT = REPO / "data" / "weather"

SITES = {
    "kiah": dict(icao="IAH", lat=29.9844, lon=-95.3414,
                 climate="humid subtropical (Cfa)", city="Houston, TX"),
    "kden": dict(icao="DEN", lat=39.8617, lon=-104.6732,
                 climate="semi-arid continental (BSk)", city="Denver, CO"),
    "kmia": dict(icao="MIA", lat=25.7932, lon=-80.2906,
                 climate="tropical monsoon (Am)", city="Miami, FL"),
    "kphx": dict(icao="PHX", lat=33.4342, lon=-112.0116,
                 climate="hot desert (BWh)", city="Phoenix, AZ"),
}

YEAR = 2024
UA = {"User-Agent": "encore-research"}


def get(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_forecast(lat, lon):
    """Day-ahead dew-point forecast for the whole year, one month per request."""
    chunks = []
    months = pd.date_range(f"{YEAR}-01-01", f"{YEAR + 1}-01-01", freq="MS")
    for a, b in zip(months[:-1], months[1:]):
        end = (b - pd.Timedelta(days=1)).date()
        url = ("https://previous-runs-api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               "&hourly=dew_point_2m_previous_day1"
               f"&start_date={a.date()}&end_date={end}&timezone=UTC")
        d = json.loads(get(url))
        chunks.append(pd.DataFrame(
            {"time": d["hourly"]["time"],
             "dew_fc_day1_C": d["hourly"]["dew_point_2m_previous_day1"]}))
        print(f"    forecast {a.date()}..{end}: {len(chunks[-1])} rows", flush=True)
        time.sleep(1.0)                       # be polite to the free API
    fc = pd.concat(chunks, ignore_index=True)
    fc["time"] = pd.to_datetime(fc["time"], utc=True)
    return fc.dropna().set_index("time")


def fetch_observed(icao):
    """Hourly ASOS dew point in Celsius, from the IEM archive."""
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
           f"?station={icao}&data=dwpf&year1={YEAR}&month1=1&day1=1"
           f"&year2={YEAR + 1}&month2=1&day2=2&tz=UTC&format=onlycomma"
           "&latlon=no&missing=empty&trace=empty&direct=no&report_type=3")
    import io
    obs = pd.read_csv(io.StringIO(get(url, timeout=300).decode()),
                      parse_dates=["valid"])
    obs = obs.dropna(subset=["dwpf"])
    dew = (obs.set_index(obs["valid"].dt.tz_localize("UTC"))["dwpf"] - 32) * 5 / 9
    return dew.resample("1h").mean().interpolate(limit=3).rename("dew_obs_C")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, meta in SITES.items():
        print(f"== {key} ({meta['city']}, {meta['climate']})", flush=True)
        fc = fetch_forecast(meta["lat"], meta["lon"])
        obs = fetch_observed(meta["icao"])
        df = fc.join(obs, how="inner").dropna()
        df["resid_K"] = df["dew_obs_C"] - df["dew_fc_day1_C"]
        path = OUT / f"{key}_dew_forecast_{YEAR}.csv"
        df.to_csv(path)
        stats = {"city": meta["city"], "climate": meta["climate"],
                 "n_hours": int(len(df)),
                 "dew_obs_mean_C": round(float(df["dew_obs_C"].mean()), 3),
                 "dew_obs_q95_C": round(float(df["dew_obs_C"].quantile(0.95)), 3),
                 "resid_std_K": round(float(df["resid_K"].std()), 4),
                 "resid_bias_K": round(float(df["resid_K"].mean()), 4),
                 "resid_q95_K": round(float(df["resid_K"].quantile(0.95)), 4),
                 "resid_q99_K": round(float(df["resid_K"].quantile(0.99)), 4)}
        summary[key] = stats
        print(json.dumps(stats, indent=2), flush=True)

    write_manifest(OUT / "provenance_multiclimate_dew.json", seed=None,
                   extra={"experiment": "fetch_multiclimate_dew",
                          "forecast_source": ("open-meteo previous-runs API, "
                                              "dew_point_2m_previous_day1"),
                          "observed_source": "IEM ASOS archive, hourly dwpf",
                          "year": YEAR, "sites": summary})
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
