"""Phase 22 — the design point on a price axis.

The replay is priced with ERCOT 2024, a year that carried real scarcity. A reader
is entitled to ask how much of the reported value is the method and how much is
that year, and the honest answer is a sweep rather than an argument.

`ENCORE_PRICE_SCALE` multiplies every market price the study touches, forecast
and settled alike, so the offering rule and the settlement see one market and not
two. Each scale is a full ten-week replay produced by `phase6_F2_table.py`, whose
outputs carry the scale in their names; this script collects them.

What the sweep separates
------------------------
The certificate is a property of the plant, the forecast, and the two risk
budgets. It does not read a price anywhere, so raising or lowering the price
level must leave it intact while changing how deep the rule chooses to go. Those
are different columns here: the clean-in-box and in-safe-box counts on one side,
the committed depth and the beyond-domain excursion on the other.

    for k in 0.25 0.5 2 4; do
        ENCORE_PRICE_SCALE=$k ENCORE_CONFIGS=jobaware_eps03 \
            python experiments/phase6_F2_table.py
    done
    python experiments/phase22_price_scale.py

The reported table reads twenty seeds per level (revision r1, owner D22, E8
amendment 2026-12-12). `ENCORE_PXS_SEEDS=5` with the five-seed replays
(`ENCORE_SEEDS=5`) reproduces the submitted five-seed table, written with an
`_s5` suffix.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json
import os
import re

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase22"
SRC = REPO / "results" / "phase6"
SEED = 20260610
SCARCITY_WEEK = "w03-jan-scarcity"
# Seeds per row. Twenty since the revision: the R2.3 break-even per price level
# is read beside the 20-seed design comparison, and at five seeds the order of
# ENCORE and the scenario box at scale 1 is the reverse of the 20-seed order.
# ENCORE_PXS_SEEDS=5 reproduces the submitted five-seed table.
N_SEEDS = int(os.environ.get("ENCORE_PXS_SEEDS", "20"))
TAG = "" if N_SEEDS == 20 else f"_s{N_SEEDS}"


def _scale_of(name: str) -> float:
    """The price scale a phase6 output carries in its name, 1.0 if unmarked."""
    # The scale ends at the next tag or at the extension: the five-seed replays
    # carry `_px0p25_s5`, the 20-seed ones end in `_px0p25.json`.
    m = re.search(r"_px(\d+(?:p\d+)?)(?=[_.])", name)
    return float(m.group(1).replace("p", ".")) if m else 1.0


def collect() -> pd.DataFrame:
    """One row per price scale, from the phase6 outputs on disk.

    The unscaled point is the design point itself. It is taken at the same seed
    count as the scaled ones so the row is comparable, which means reading the
    per-seed metrics rather than the aggregated table.
    """
    suffix = f"_jobaware_eps03_{p5.CALIB}"
    if p5.GAMMA_SEL > 0:
        suffix += "_sel"
    rows = []
    for cert in sorted(SRC.glob(f"certificate_validity{suffix}*.json")):
        if "perfectpx" in cert.name:
            continue
        # Week-limited smoke runs carry `_w<n>`. They cover a prefix of the
        # replay, so their rows are not comparable with a full ten weeks and
        # would sit in this table looking as though they were.
        if re.search(r"_w\d+(?:\.|_|$)", cert.name):
            continue
        # Only the price may differ from the design point. Anything else in the
        # tail of the name is a different construction, and reading it as the
        # unscaled point would put two experiments in one column. A new knob
        # that reaches the filename has to be added here on purpose.
        tail = cert.name[len(f"certificate_validity{suffix}"):-len(".json")]
        # `_s5` is the seed count the scaled replays run at, and it is the only
        # seed marker this table accepts. Stripping `_s\d+` instead let a
        # four-seed smoke run, `_s4`, through as the unscaled design point, and
        # because it carries no `_s5` it was also counted as a twenty-seed run
        # and sorted last, so it displaced the design point in the reported row.
        if re.sub(r"_px[0-9p]+|_s5", "", tail):
            print(f"  skipping {cert.name}: differs from the design point in "
                  f"something other than price", flush=True)
            continue
        scale = _scale_of(cert.name)
        seeds = 5 if "_s5" in cert.name else 20
        # A row is read at N_SEEDS seeds, so a run with fewer cannot fill it. The
        # five-seed reading keeps the submitted table's sources: the five-seed
        # scaled replays and seeds 0-4 of the 20-seed design point.
        if seeds < N_SEEDS or (N_SEEDS == 5 and seeds == 20
                               and _scale_of(cert.name) != 1.0):
            continue
        met = SRC / cert.name.replace("certificate_validity", "metrics_20seed") \
                             .replace(".json", ".csv")
        if not met.exists():
            continue
        m = pd.read_csv(met)
        # Every column comes from the same seeds. The design point is replayed at
        # twenty and the scaled points at five, so mixing the aggregated
        # certificate with a five-seed money column would put twenty seeds of
        # counts beside five seeds of revenue in one row.
        b4 = m[(m.controller == "B4") & (m.seed < N_SEEDS)]
        if not len(b4):
            continue
        obl_f = SRC / cert.name.replace("certificate_validity", "obligations")                                .replace(".json", ".csv")
        if not obl_f.exists():
            continue
        o = pd.read_csv(obl_f)
        o = o[o.seed < N_SEEDS]
        per_week = b4.groupby("week")["market_value_usd"].mean()
        rows.append({
            "price_scale": scale,
            "seeds_used": int(b4["seed"].nunique()),
            "seeds_run": seeds,
            "mv_tenweek_usd_day": float(b4["market_value_usd"].mean()),
            "mv_scarcity_usd_day": float(per_week.get(SCARCITY_WEEK, np.nan)),
            "committed_kW_day": float(b4["sum_q_kW"].mean()),
            "n_obligations": int(len(o)),
            "n_failures": int(o["failed"].sum()),
            "fail_clean_in_box": int((o["cause"] == "clean_in_box").sum()),
            "safety_episodes": int(b4["n_safety_episodes"].sum()),
            "episodes_in_safe_box": int(b4["n_safety_episodes_in_safe_box"].sum()),
            "episode_max_K": float(b4["safety_episode_max_K"].max()),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # One row per scale. Where both a full and a short run exist, the one with
    # more seeds is the reported replay.
    df = (df.sort_values(["price_scale", "seeds_run"])
            .groupby("price_scale", as_index=False).last())
    return df.sort_values("price_scale").reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    if df.empty:
        raise SystemExit("no scaled phase6 outputs found; run the sweep first")
    df.to_csv(OUT / f"price_scale_{p5.CALIB}_sel{TAG}.csv", index=False)
    print(df.to_string(index=False,
                       float_format=lambda v: f"{v:.2f}"))

    # The certificate reads no price, so no price level may break it. The depth
    # and the exposure are expected to move, and are reported rather than gated.
    assert int(df["fail_clean_in_box"].sum()) == 0, (
        "a clean in-box delivery failure appeared at some price level: the "
        "certificate is supposed to be independent of the price process")
    assert int(df["episodes_in_safe_box"].sum()) == 0, (
        "an in-safe-box excursion appeared at some price level")
    lo, hi = df.iloc[0], df.iloc[-1]
    print(f"\nacross a {hi['price_scale'] / lo['price_scale']:.0f}-fold price range "
          f"the committed depth moves from {lo['committed_kW_day']:.0f} to "
          f"{hi['committed_kW_day']:.0f} kW/day and the deepest beyond-domain "
          f"excursion from {lo['episode_max_K']:.2f} to {hi['episode_max_K']:.2f} K, "
          f"with no certificate break at any point")

    write_manifest(OUT / f"provenance_price_scale_{p5.CALIB}{TAG}.json", seed=SEED,
                   extra={"experiment": "phase22_price_scale",
                          "seeds_per_row": N_SEEDS,
                          "scales": df["price_scale"].tolist(),
                          "rows": df.to_dict(orient="records")})


if __name__ == "__main__":
    main()
