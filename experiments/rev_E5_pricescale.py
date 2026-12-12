"""Revision E5 add-on (R2.3, per-comment review R1 item 1): the break-even cost of
a violating day at each level of the price-scale sweep (Supplementary Table
`tab:pricescale`). No new simulation.

Since the E8 amendment of 2026-12-12 (owner D22) the sweep is read at 20 seeds,
from the 20-seed scaled replays and, at scale 1, the full headline ledger, so the
scale-1 row reproduces the headline break-evens ($42.58 against B2, $13.60
against B3); the check below fails otherwise. `ENCORE_PXS_SEEDS=5` reproduces the
earlier five-seed reading (output suffix `_s5`), described next.

The break-even is the E5 statistic (experiments/rev_E5_breakeven.py): the mean
paired value difference of the arm over ENCORE divided by the difference in
violating day-seed rate, with the same week-cluster percentile bootstrap. The
design level (scale 1) of the sweep is the 20-seed ledger's seeds 0-4, the
population of the sweep's design row ($7.49/day, 122 kW-h/day); the check below
fails if the subset does not reproduce that row.

Output: results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phase25_paired_ci import SEED, paired_differences  # noqa: E402
from rev_E5_breakeven import REF, ci, week_boot  # noqa: E402
from encore.utils.provenance import write_manifest  # noqa: E402

SRC = REPO / "results" / "phase6"
OUT = REPO / "results" / "revision_r1" / "E5"
SFX = "_jobaware_eps03_aci_sel"
N_SEEDS = int(os.environ.get("ENCORE_PXS_SEEDS", "20"))
if N_SEEDS == 20:
    LEDGERS = {0.25: f"metrics_20seed{SFX}_px0p25.csv",
               0.5: f"metrics_20seed{SFX}_px0p5.csv",
               1.0: f"metrics_20seed{SFX}.csv",
               2.0: f"metrics_20seed{SFX}_px2.csv",
               4.0: f"metrics_20seed{SFX}_px4.csv"}
    DESIGN_MV, N_PAIRS, TAG = 7.452, 1400, ""
elif N_SEEDS == 5:
    LEDGERS = {0.25: f"metrics_20seed{SFX}_px0p25_s5.csv",
               0.5: f"metrics_20seed{SFX}_px0p5_s5.csv",
               1.0: f"metrics_20seed{SFX}.csv",            # seeds 0-4 taken below
               2.0: f"metrics_20seed{SFX}_px2_s5.csv",
               4.0: f"metrics_20seed{SFX}_px4_s5.csv"}
    DESIGN_MV, N_PAIRS, TAG = 7.49, 350, "_s5"
else:
    raise SystemExit("ENCORE_PXS_SEEDS must be 20 or 5")


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for scale, name in LEDGERS.items():
        df = pd.read_csv(SRC / name)
        df = df[df["seed"] < N_SEEDS]
        mv = paired_differences(df, "market_value_usd")
        viol = paired_differences(df.assign(v=(df["T_viol_K"] > 1e-9).astype(float)), "v")
        assert (viol[["week", "date", "seed"]].values == mv[["week", "date", "seed"]].values).all()
        if len(mv) != N_PAIRS:
            raise SystemExit(f"{name}: expected {N_PAIRS} paired day-seeds, found {len(mv)}")
        if scale == 1.0 and abs(mv[REF].mean() - DESIGN_MV) > 0.005:
            raise SystemExit(f"scale 1 gives B4 {mv[REF].mean():.3f}, not {DESIGN_MV}")
        weeks = mv["week"].to_numpy()
        for arm in ("B2", "B3"):
            dmv = (mv[arm] - mv[REF]).to_numpy(float)
            dv = (viol[arm] - viol[REF]).to_numpy(float)
            b = week_boot(weeks, lambda ix: dmv[ix].mean() / dv[ix].mean(), rng)
            rows.append({"price_scale": scale, "comparison": f"{arm} vs {REF}",
                         "n_day_seeds": int(dmv.size), "b4_value": float(mv[REF].mean()),
                         "value_gain_usd_per_MW_day": float(dmv.mean()),
                         "violating_day_seeds_arm": int(viol[arm].sum()),
                         "violating_day_seeds_ref": int(viol[REF].sum()),
                         "breakeven_usd_per_violating_day": float(dmv.mean() / dv.mean()),
                         "breakeven_ci": ci(b)})
    res = pd.DataFrame(rows)
    if N_SEEDS == 20:
        # The scale-1 row is the headline comparison itself.
        head = pd.read_csv(OUT / f"breakeven{SFX}.csv").set_index("comparison")
        for arm in ("B2", "B3"):
            got = res.query(f"price_scale == 1.0 and comparison == '{arm} vs {REF}'")
            want = head.loc[f"{arm} vs {REF}", "breakeven_usd_per_violating_day"]
            if abs(float(got["breakeven_usd_per_violating_day"].iloc[0]) - float(want)) > 1e-9:
                raise SystemExit(f"scale 1 does not reproduce the headline {arm} break-even")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"breakeven_pricescale{SFX}{TAG}.csv", index=False)
    write_manifest(OUT / f"provenance_breakeven_pricescale{SFX}{TAG}.json", seed=SEED, extra={
        "experiment": "rev_E5_pricescale (R2.3 per-comment review R1 item 1; E8 amendment 2026-12-12)",
        "ledgers": {str(k): v for k, v in LEDGERS.items()},
        "seeds_per_level": N_SEEDS})
    with pd.option_context("display.width", 200):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
