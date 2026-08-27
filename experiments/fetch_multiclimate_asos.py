"""Data acquisition — hourly ASOS dry-bulb and dew point for the three added climates.

`fetch_multiclimate_dew.py` builds the forecast-residual record. The envelope also
reads the ambient dry bulb, because the condensation floor and the heat-rejection
map both depend on it, so this script pulls the same ASOS fields the Houston file
carries and writes one CSV per site in the identical schema.

    station,valid,tmpf,dwpf,relh
"""

import io
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd

from encore.utils.provenance import write_manifest

OUT = REPO / "data" / "weather"
SITES = {"kden": "DEN", "kmia": "MIA", "kphx": "PHX"}
UA = {"User-Agent": "encore-research"}


def fetch(icao):
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
           f"?station={icao}&data=tmpf&data=dwpf&data=relh"
           "&year1=2024&month1=1&day1=1&year2=2025&month2=1&day2=2"
           "&tz=UTC&format=onlycomma&latlon=no&missing=empty&trace=empty"
           "&direct=no&report_type=3")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        return pd.read_csv(io.StringIO(r.read().decode()), parse_dates=["valid"])


def main():
    stats = {}
    for key, icao in SITES.items():
        df = fetch(icao).dropna(subset=["tmpf", "dwpf"])
        path = OUT / f"{key}_asos_2024.csv"
        df.to_csv(path, index=False)
        stats[key] = {"icao": icao, "n_rows": int(len(df)),
                      "tmpf_mean": round(float(df["tmpf"].mean()), 2),
                      "dwpf_mean": round(float(df["dwpf"].mean()), 2)}
        print(key, stats[key], flush=True)
    write_manifest(OUT / "provenance_multiclimate_asos.json", seed=None,
                   extra={"experiment": "fetch_multiclimate_asos",
                          "source": "IEM ASOS archive", "sites": stats})
    print("written to", OUT)


if __name__ == "__main__":
    main()
