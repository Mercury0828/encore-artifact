"""Revision E1/E2 (R2.4): the break-even of Section 6.3 on the full-year replays.

Not a registered E1/E2 output: computed on 2026-12-11 after the registered outputs
(rev_E12_summary.py), from the same frozen ledgers, so that the full-year paragraph
can answer R2.4's question about the stability of the results across market
conditions with the comparison the paper makes at ten weeks. No new simulation.

For each year and for B2 and B3 against ENCORE (B4), exactly as
rev_E5_breakeven.py does on the ten weeks:
    value gain  = mean paired value difference (arm - B4), $/MW-day
    break-even  = value gain / difference in violating day-seed rate,
                  $ per violating day per MW of IT load
with the week-cluster percentile bootstrap of phase25_paired_ci (whole market
weeks resampled, same number of draws and generator seed).

Output: results/revision_r1/E1/e12_breakeven.csv
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phase25_paired_ci import SEED, paired_differences  # noqa: E402
from rev_E5_breakeven import ci, week_boot  # noqa: E402

RUNS = {2024: REPO / "results/revision_r1/E1/metrics_20seed_jobaware_eps03_aci_sel_yr.csv",
        2025: REPO / "results/revision_r1/E2/metrics_20seed_jobaware_eps03_aci_sel_yr2025.csv"}
REF = "B4"


def main():
    rows = []
    for year, path in RUNS.items():
        df = pd.read_csv(path)
        mv = paired_differences(df, "market_value_usd")
        viol = paired_differences(df.assign(v=(df["T_viol_K"] > 1e-9).astype(float)), "v")
        assert (viol[["week", "date", "seed"]].values == mv[["week", "date", "seed"]].values).all()
        weeks = mv["week"].to_numpy()
        rng = np.random.default_rng(SEED)
        for arm in ("B2", "B3"):
            dmv = (mv[arm] - mv[REF]).to_numpy(float)
            dv = (viol[arm] - viol[REF]).to_numpy(float)
            b_mv = week_boot(weeks, lambda ix: dmv[ix].mean(), rng)
            b_day = week_boot(weeks, lambda ix: dmv[ix].mean() / dv[ix].mean(), rng)
            rows.append({"year": year, "comparison": f"{arm} vs {REF}", "n_day_seeds": int(dmv.size),
                         "value_gain_usd_per_MW_day": dmv.mean(), "value_gain_ci": ci(b_mv),
                         "violating_day_seeds_arm": int(viol[arm].sum()),
                         "violating_day_seeds_ref": int(viol[REF].sum()),
                         "breakeven_usd_per_violating_day": dmv.mean() / dv.mean(),
                         "breakeven_usd_per_violating_day_ci": ci(b_day)})
    out = pd.DataFrame(rows)
    out.to_csv(REPO / "results/revision_r1/E1/e12_breakeven.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
