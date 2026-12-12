"""Revision E3 (R2.2): the response-band shares pooled over the rows of a period.

Reads results/revision_r1/E3/e3_summary.csv (rev_E3_summary.py) and writes
e3_pooled.csv with, per period and deployment, over the Bernoulli-call rows of both
delivery levels:

  calls_read     calls with a pre-call reading (calls at midnight left out)
  band_pass      of them, calls inside ERCOT's response band
  band_share     band_pass / calls_read
  band_min, band_max   the per-row range
  misses, miss_off_premise, miss_outside_set, miss_cut_held, miss_other,
  miss_on_premise_short, miss_on_premise_delivered
                 the calls outside the band and their splits (rev_E3_summary.py)

A row's band share is over its calls with a pre-call reading, so its passes are
recovered as share x (calls - calls_no_precall) and rounded to an integer.
"""
from pathlib import Path

import numpy as np
import pandas as pd

E3 = Path(__file__).resolve().parents[1] / "results" / "revision_r1" / "E3"


def main():
    s = pd.read_csv(E3 / "e3_summary.csv")
    s = s[s.calls_model.str.startswith("Bernoulli")].copy()
    s["calls_read"] = s.calls - s.calls_no_precall
    s["band_pass"] = np.rint(s.ercot_pass_band * s.calls_read).astype(int)
    rows = []
    for (period, dep), g in s.groupby([s.period.str[0], "deployment"]):
        r = {"period": period, "deployment": dep, "rows": len(g),
             "calls_read": int(g.calls_read.sum()), "band_pass": int(g.band_pass.sum()),
             "band_min": g.ercot_pass_band.min(), "band_max": g.ercot_pass_band.max()}
        r["band_share"] = r["band_pass"] / r["calls_read"]
        r["misses"] = r["calls_read"] - r["band_pass"]
        for c in ("miss_off_premise", "miss_outside_set", "miss_cut_held", "miss_other",
                  "miss_on_premise_short", "miss_on_premise_delivered"):
            r[c] = int(g[c].sum()) if c in g and g[c].notna().all() else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    cap = out[out.deployment != "uncapped"]
    if len(cap) == 2:                    # both periods collected: the two together
        tot = {"period": "A+B", "deployment": cap.deployment.iloc[0], "rows": int(cap.rows.sum())}
        for c in ("calls_read", "band_pass", "misses", "miss_off_premise", "miss_outside_set",
                  "miss_cut_held", "miss_other", "miss_on_premise_short",
                  "miss_on_premise_delivered"):
            tot[c] = cap[c].sum()
        tot["band_share"] = tot["band_pass"] / tot["calls_read"]
        tot["band_min"], tot["band_max"] = cap.band_min.min(), cap.band_max.max()
        out = pd.concat([out, pd.DataFrame([tot])], ignore_index=True)
    out.to_csv(E3 / "e3_pooled.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
