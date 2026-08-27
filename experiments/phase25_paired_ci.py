"""Phase 25 — paired intervals for the comparisons the paper actually makes.

Every participant of a seed faces the same disturbances and the same activation
calls, so the replay is a matched design and the comparison between two arms is a
comparison of differences within a day-seed. Reporting each arm's own standard
deviation across day-seeds throws that away, because most of that spread is the
day, which both arms share.

This reads the per-day-seed ledger the headline replay already wrote and reports,
for each arm against ENCORE, the mean paired difference in market value with a
bootstrap interval. The resample is over market weeks, which is the unit that
carries the price stream, so an interval is not narrowed by treating the seven
days of one week as seven independent observations.

Outputs: results/phase25/paired_mv.csv, provenance_paired.json
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase25"
SRC = REPO / "results" / "phase6"
SEED = 20260610
N_BOOT = 10000
REFERENCE = "B4"


def suffix() -> str:
    s = f"_jobaware_eps03_{p5.CALIB}"
    if p5.GAMMA_SEL > 0:
        s += "_sel"
    return s


def paired_differences(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """One row per (week, date, seed) with every arm's value in its own column."""
    wide = df.pivot_table(index=["week", "date", "seed"], columns="controller",
                          values=col)
    return wide.dropna(axis=0, how="any").reset_index()


def cluster_boot(diff: np.ndarray, weeks: np.ndarray, rng, n=N_BOOT):
    """Percentile interval, resampling whole weeks with replacement."""
    keys = np.unique(weeks)
    by_week = [diff[weeks == k] for k in keys]
    means = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        means[b] = np.concatenate([by_week[i] for i in pick]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = SRC / f"metrics_20seed{suffix()}.csv"
    if not src.exists():
        raise SystemExit(f"{src} is missing; run the headline replay first")
    df = pd.read_csv(src)
    # B7 and B8 are written by a separate runner and carry the shorter tag.
    b78 = SRC / f"mainline_b7b8_{p5.CALIB}{'_sel' if p5.GAMMA_SEL > 0 else ''}.csv"
    if b78.exists():
        extra = pd.read_csv(b78)
        extra = extra[extra.variant.isin(["single005", "ctxfree"])].copy()
        extra["controller"] = extra.variant.map({"single005": "B7",
                                                 "ctxfree": "B8"})
        extra = extra.rename(columns={"mv": "market_value_usd"})
        df = pd.concat([df, extra[["week", "date", "seed", "controller",
                                   "market_value_usd"]]], ignore_index=True)

    wide = paired_differences(df, "market_value_usd")
    rng = np.random.default_rng(SEED)
    arms = [c for c in wide.columns
            if c not in ("week", "date", "seed") and c != REFERENCE]
    rows = []
    for arm in sorted(arms):
        d = (wide[REFERENCE] - wide[arm]).to_numpy(dtype=float)
        lo, hi = cluster_boot(d, wide["week"].to_numpy(), rng)
        rows.append({"arm": arm, "n_day_seeds": int(d.size),
                     "mean_diff_usd": float(d.mean()),
                     "ci_lo": lo, "ci_hi": hi,
                     "unpaired_std_ref": float(wide[REFERENCE].std()),
                     "unpaired_std_arm": float(wide[arm].std()),
                     "paired_std": float(d.std()),
                     "excludes_zero": bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / f"paired_mv{suffix()}.csv", index=False)
    print(out.to_string(index=False))
    write_manifest(OUT / f"provenance_paired{suffix()}.json", seed=SEED,
                   extra={"experiment": "phase25_paired_ci",
                          "reference": REFERENCE, "n_boot": N_BOOT,
                          "cluster": "market week", "metric": "market_value_usd"})


if __name__ == "__main__":
    main()
