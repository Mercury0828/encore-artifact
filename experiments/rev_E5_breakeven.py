"""Revision E5 (R2.3, R2.7) — when the certified offer is worth more, from the frozen logs.

Pre-registration: results/revision_r1/E5/JUDGMENT.md. No new simulation: this
reads the per-day-seed ledger of the headline replay (Table 7), which E0
regenerated bit-for-bit, and answers two questions.

1. Against the uncertified envelope B2 and the scenario-based envelope B3, which
   earn more but violate the hotspot limit more often: how large must the cost of
   a violating day be for ENCORE (B4) to be the better offer?
       c* = mean paired value difference / difference in violating day-seed rate
   ($ per violating day per MW of IT load). A second reading divides by the
   difference in the summed daily maximum excursion ($ per kelvin-day).
2. Against workload curtailment B6, whose value depends on the opportunity cost c
   it assigns to curtailed computation: above which c is ENCORE worth more? B6's
   day is closed-form given its prices, its forecast and the replay's calls, so it
   is recomputed exactly for every c on a grid (`portfolio.curtailment_day`), with
   the calls regenerated from the replay's own generator.

Intervals: the week-cluster percentile bootstrap of §6.3
(`experiments/phase25_paired_ci.py`: whole market weeks resampled, same number
of draws and generator seed), applied to each ratio and to each crossing.

Outputs: results/revision_r1/E5/breakeven{SUFFIX}.csv, b6_value_vs_cost{SUFFIX}.csv,
provenance_breakeven{SUFFIX}.json
"""

import sys
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import phase5_weeks as p5  # noqa: E402
from phase25_paired_ci import N_BOOT, SEED, paired_differences, suffix  # noqa: E402
from encore.data.loaders import load_day_prices  # noqa: E402
from encore.data.price_forecast import offering_prices  # noqa: E402
from encore.market.portfolio import curtailment_day, load_market_config  # noqa: E402
from encore.plant.params import load_params  # noqa: E402
from encore.utils.provenance import write_manifest  # noqa: E402
from encore.utils.stats import stable_seed  # noqa: E402

SRC = REPO / "results" / "phase6"
OUT = REPO / "results" / "revision_r1" / "E5"
# The registered input (JUDGMENT.md): the design point's 20-seed ledger, bound by
# name and by the hash of the submitted file (line endings normalized), so the
# analysis cannot silently read another calibration's ledger.
LEDGER = SRC / "metrics_20seed_jobaware_eps03_aci_sel.csv"
LEDGER_SHA256 = "c5f05e1c72ce4d3dd5162d8444ca0a6f1c3b601f23ff49683d6b856e23230bfa"
REF = "B4"
C_GRID = np.arange(0.0, 3000.0 + 1e-9, 1.0)       # $/MWh of curtailed IT energy


def week_boot(weeks: np.ndarray, stat, rng, n=N_BOOT) -> np.ndarray:
    """Statistic recomputed on whole-week resamples (the unit of §6.3)."""
    keys = np.unique(weeks)
    idx = [np.flatnonzero(weeks == k) for k in keys]
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        out[b] = stat(np.concatenate([idx[i] for i in pick]))
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def b6_values(df_dates: pd.DataFrame, cfg: dict, p) -> np.ndarray:
    """B6 value per day-seed (rows of df_dates) for every opportunity cost in C_GRID."""
    pr = cfg["product"]
    out = np.empty((len(df_dates), len(C_GRID)))
    cache = {}
    cfg_c = deepcopy(cfg)
    for i, (date, seed) in enumerate(zip(df_dates["date"], df_dates["seed"])):
        if date not in cache:
            prices = load_day_prices(date)
            pfc = offering_prices(date, prices, mode=p5.PRICE_MODE)
            cache[date] = (prices["pi_cap_hourly"], pfc["pi_cap_hourly"])
        pi_cap, pi_fc = cache[date]
        rng = np.random.default_rng(stable_seed(date, int(seed)))
        acts = rng.uniform(size=24) < pr["p_act"]
        for j, c in enumerate(C_GRID):
            cfg_c["workload_B6"]["c_opp_usd_per_MWh"] = float(c)
            out[i, j] = curtailment_day(cfg_c, p, pi_cap, acts, pr["p_act"],
                                        pi_cap_fc=pi_fc)["profit_usd"]
    return out


def main():
    import hashlib
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_jobaware_eps03_aci_sel"
    got = hashlib.sha256(LEDGER.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if got != LEDGER_SHA256:
        raise SystemExit(f"{LEDGER.name} is not the registered ledger (sha256 {got})")
    df = pd.read_csv(LEDGER)
    mv = paired_differences(df, "market_value_usd")
    viol = paired_differences(df.assign(v=(df["T_viol_K"] > 1e-9).astype(float)), "v")
    kmax = paired_differences(df, "T_viol_K")
    for w in (viol, kmax):
        assert (w[["week", "date", "seed"]].values == mv[["week", "date", "seed"]].values).all()
    weeks = mv["week"].to_numpy()
    if len(mv) != 1400:
        raise SystemExit(f"expected 1,400 paired day-seeds, found {len(mv)}")
    rng = np.random.default_rng(SEED)

    rows = []
    for arm in ("B2", "B3"):
        dmv = (mv[arm] - mv[REF]).to_numpy(float)            # what the arm earns more
        dv = (viol[arm] - viol[REF]).to_numpy(float)         # extra violating day-seeds
        dk = (kmax[arm] - kmax[REF]).to_numpy(float)         # extra kelvin-days
        r_day = dmv.mean() / dv.mean()
        r_k = dmv.mean() / dk.mean()
        b_day = week_boot(weeks, lambda ix: dmv[ix].mean() / dv[ix].mean(), rng)
        b_k = week_boot(weeks, lambda ix: dmv[ix].mean() / dk[ix].mean(), rng)
        b_mv = week_boot(weeks, lambda ix: dmv[ix].mean(), rng)
        rows.append({
            "comparison": f"{arm} vs {REF}", "n_day_seeds": int(dmv.size),
            "value_gain_usd_per_MW_day": dmv.mean(), "value_gain_ci": ci(b_mv),
            "violating_day_seeds_arm": int(viol[arm].sum()),
            "violating_day_seeds_ref": int(viol[REF].sum()),
            "violation_rate_arm": float(viol[arm].mean()),
            "violation_rate_ref": float(viol[REF].mean()),
            "deepest_excursion_arm_K": float(kmax[arm].max()),
            "deepest_excursion_ref_K": float(kmax[REF].max()),
            "breakeven_usd_per_violating_day": r_day,
            "breakeven_usd_per_violating_day_ci": ci(b_day),
            "breakeven_usd_per_kelvin_day": r_k,
            "breakeven_usd_per_kelvin_day_ci": ci(b_k),
        })

    # B6: value as a function of the opportunity cost, crossing with B4's value.
    cfg = load_market_config()
    p = load_params()
    keys = mv[["week", "date", "seed"]]
    V6 = b6_values(keys, cfg, p)
    j150 = int(np.flatnonzero(np.isclose(C_GRID, cfg["workload_B6"]["c_opp_usd_per_MWh"]))[0])
    gap = np.abs(V6[:, j150] - mv["B6"].to_numpy(float)).max()
    if gap > 1e-9:
        raise SystemExit(f"B6 recomputation differs from the replay ledger by {gap}")
    v4 = mv[REF].to_numpy(float)

    def crossing(diff):
        """First cost at which a decreasing value-difference curve reaches zero."""
        k = np.flatnonzero(diff <= 0)
        if k.size == 0:
            return np.nan
        k = int(k[0])
        if k == 0:
            return float(C_GRID[0])
        c0, c1, d0, d1 = C_GRID[k - 1], C_GRID[k], diff[k - 1], diff[k]
        return float(c0 + (c1 - c0) * d0 / (d0 - d1))

    # Paired B6 - B4 difference at every cost; the interval is the week-cluster
    # percentile band of that difference at each cost (JUDGMENT item 4), and the
    # break-even interval is the range of costs at which the band contains zero.
    D = V6 - v4[:, None]                                   # (day-seeds, costs)
    c_star = crossing(D.mean(axis=0))
    keys = np.unique(weeks)
    S = np.stack([D[weeks == k].sum(axis=0) for k in keys])   # per-week sums
    n = np.array([(weeks == k).sum() for k in keys], dtype=float)
    boot = np.empty((N_BOOT, len(C_GRID)))
    for b in range(N_BOOT):
        pick = rng.integers(0, len(keys), len(keys))
        boot[b] = S[pick].sum(axis=0) / n[pick].sum()
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    c_lo, c_hi = crossing(lo), crossing(hi)
    dmv6 = mv["B6"].to_numpy(float) - v4
    rows.append({
        "comparison": f"B6 vs {REF}", "n_day_seeds": int(v4.size),
        "value_gain_usd_per_MW_day": float(dmv6.mean()),
        "value_gain_ci": ci(week_boot(weeks, lambda ix: dmv6[ix].mean(), rng)),
        "b6_opportunity_cost_in_replay": float(C_GRID[j150]),
        "breakeven_usd_per_MWh_curtailed": c_star,
        "breakeven_usd_per_MWh_curtailed_ci": (c_lo, c_hi),
        "b6_curtailed_MWh_per_MW_day_at_replay_cost": float(
            mv["B6"].size and (df[df.controller == "B6"]["rt_cost_usd"].mean()
                               / C_GRID[j150])),
    })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"breakeven{sfx}.csv", index=False)
    pd.DataFrame({"c_opp_usd_per_MWh": C_GRID, "b6_mean_value": V6.mean(axis=0),
                  "b4_mean_value": v4.mean()}).iloc[::10].to_csv(
        OUT / f"b6_value_vs_cost{sfx}.csv", index=False)
    write_manifest(OUT / f"provenance_breakeven{sfx}.json", seed=SEED, extra={
        "experiment": "rev_E5_breakeven (revision E5)",
        "source": str((SRC / f"metrics_20seed{sfx}.csv").relative_to(REPO)),
        "n_boot": N_BOOT, "cluster": "market week", "reference": REF,
        "c_grid_usd_per_MWh": [float(C_GRID[0]), float(C_GRID[-1]), 1.0]})
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(res.T.to_string())


if __name__ == "__main__":
    main()
