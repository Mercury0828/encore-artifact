"""Revision E3 (R2.2): ERCOT's minimum offer against the replayed hourly offers.

ERCOT's minimum ECRS offer is 0.1 MW per Resource (Protocols 4.4.7.2.1(4); F1.15).
The replay's offers are per MW of IT load, so a facility of S MW reaches the minimum
in an hour when the per-MW offer q (kW per MW) satisfies q * S >= 100 kW.

Reads every offers_hourly file of an E3 run in results/revision_r1/E3/ and writes
e3_minoffer.csv with, per run (period, delivery level, call model; capped and
uncapped runs share their offers):

  offers            positive hourly offers of ENCORE (B4), all seeds and days
  median_kW         median positive offer, kW per MW of IT load
  mw_at_median      IT load that reaches 0.1 MW at the median offer (MW)
  share_below_10MW  share of positive offers that a 10 MW facility could not place
                    (q < 10 kW per MW)
  depth_below_10MW  share of the committed depth those offers carry
"""
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E3 = REPO / "results" / "revision_r1" / "E3"
MIN_KW = 100.0     # 0.1 MW per Resource


def main():
    rows = []
    for f in sorted(E3.glob("offers_hourly_jobaware_eps0*_aci_sel_d60_pa*.csv")):
        sfx = f.name[len("offers_hourly"):-4]
        if "_cap" not in sfx and (E3 / f"offers_hourly{sfx}_cap1p5.csv").exists():
            continue                     # same offers as the capped run
        o = pd.read_csv(f)
        q = o.loc[o.q_B4_kW > 0, "q_B4_kW"]
        if q.empty:
            continue
        rows.append({"period": "B" if "_p2025" in sfx else "A",
                     "eps_d": 0.3 if "eps03" in sfx else 0.1,
                     "calls_model": "Bernoulli p=" + re.search(r"_pa([0-9p]+)", sfx)
                     .group(1).replace("p", ".", 1),
                     "suffix": sfx, "offers": len(q), "median_kW": q.median(),
                     "mw_at_median": MIN_KW / q.median(),
                     "share_below_10MW": float((q < MIN_KW / 10).mean()),
                     "depth_below_10MW": float(q[q < MIN_KW / 10].sum() / q.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(E3 / "e3_minoffer.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(out.drop(columns=["suffix"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
