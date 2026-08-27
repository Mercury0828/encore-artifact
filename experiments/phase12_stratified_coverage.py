"""Phase 12 — stratified conformal-coverage analysis (Applied Energy reviewer #3).

The calibrated disturbance set W(c) (ConditionalBoxes, split-conformal, per-context
budget box on the (w_max, E, w_D) faces) gives MARGINAL 1-eps coverage over
context-hour draws. But the market OFFERING selects high-price hours, and high-price
hours may correlate with weather/stress. Reviewer #3 asks: is the empirical coverage
still >= 1-eps once we (a) look marginally, (b..d) stratify by scarcity / humidity /
hour-of-day, and (e) restrict to the PRICE-SELECTED hours the market actually commits
and activates?

This script reuses the EXACT phase5/phase6 harness (single source of truth) and writes
ONLY new files under results/phase12/. It does not touch any phase0..11 script or output.

Coverage of a box at a test hour = box.contains(w_max, E_pos, w_D, w_neg, E_neg)
for that hour's
REALIZED (replayed) disturbance. Test points are constructed IDENTICALLY to the phase6
replay: eval-pool draw_hour(h) supplies the heat residual vector (w_max = vec.max(),
E = sum(max(vec,0))*dt_ctrl); the dew residual w_D is the REAL day-ahead NWP residual
weather["dew_resid_hourly"][h]; the box is queried at RealRecordPool.hour_features(h).

Outputs to results/phase12/:
  coverage_marginal.csv     set, coverage, ci_lo, ci_hi, n, target
  coverage_stratified.csv   stratum, set, coverage, ci_lo, ci_hi, n
  coverage_selection.csv    subset(all/committed/activated), set, coverage, ci_lo, ci_hi, n
  provenance_phase12.json   eps defs, k, k_cal, n_bootstrap, strata defs, git/config hash
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_prices, load_day_weather
from encore.data.residuals import RealRecordPool
from encore.market.portfolio import load_market_config
from encore.tighten.mondrian import block_of
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.quantile_boxes import ConditionalBoxes
from encore.tighten.tube import lqr_gain
from encore.plant.params import load_params
from encore.utils.provenance import write_manifest
from encore.utils.stats import cluster_bootstrap_ci, stable_seed

OUT = REPO / "results" / "phase12"
# Outputs carry the calibration, so the k-NN run keeps its original filenames and
# the adaptive re-run lands beside it instead of overwriting it.
SUFFIX = ("" if p5.CALIB == "knn" else f"_{p5.CALIB}") + ("_sel" if p5.GAMMA_SEL > 0 else "")
SEED = 20260610
SEEDS = tuple(range(20))          # mirror phase6's 20-seed replay
SOURCE = "alibaba_jobaware"
SCALE = 1.0
EPS_DEL = 0.3                     # delivery box (phase5/6 design point, D-051/D-052)
EPS_SAFE = 0.05                   # safety box (fixed, D-052)
K_NN = 80
K_CAL = 150
N_BOOTSTRAP = 1000
HUMID_THR_C = 18.0               # predicted dew T_dew_fc > 18C -> humid stratum
SCARCITY_WEEK = "w03-jan-scarcity"
HOUR_BINS = {                    # hour-of-day grouped (per-hour n is small)
    "night_0-5": range(0, 6),
    "morning_6-11": range(6, 12),
    "afternoon_12-17": range(12, 18),
    "evening_18-23": range(18, 24),
}


def hour_bin_label(h: int) -> str:
    for name, rng in HOUR_BINS.items():
        if h in rng:
            return name
    return "other"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved near 0/1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def collect_test_points(p, cfg, cb_del, cb_safe, K):
    """Replay every week x date x seed x hour EXACTLY as phase6, recording per test
    hour: the realized (w_max, E, w_D), whether cb_del / cb_safe contain it, and the
    B4 commit/activation selection flags. Returns a tidy DataFrame (one row per hour).

    A stateless calibration answers with the same 24 hour-of-day boxes on every day
    and for every seed, so they are queried once. An adaptive one carries state, so
    each seed is its own facility with its own history (`fresh`), the boxes are
    re-queried for that seed on that day, and the day's realized disturbances are fed
    back only after the offers and the coverage test have been recorded.
    """
    pr = cfg["product"]
    adaptive = hasattr(cb_del, "update")
    static_boxes = (None if adaptive else
                    ([cb_del.box(RealRecordPool.hour_features(h)) for h in range(24)],
                     [cb_safe.box(RealRecordPool.hour_features(h)) for h in range(24)]))

    rows = []
    seed_calib = {}
    day_index = 0
    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)   # REAL
            t_dew_fc = np.asarray(weather["T_dew_fc_hourly"], dtype=float)   # predicted
            day_index += 1
            day_cert = (None if adaptive else
                        p5.offers_certified(p, cfg, cb_del, prices, weather, K,
                                            eps=EPS_DEL, cb_safe=cb_safe,
                                            day=day_index))

            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed,
                                                     (fresh(cb_del), fresh(cb_safe)))
                offers = (day_cert if day_cert is not None else
                          p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                              eps=EPS_DEL, cb_safe=cbs_s,
                                              day=day_index))
                if static_boxes is not None:
                    boxes_del, boxes_safe = static_boxes
                else:
                    boxes_del = [cbd_s.box(RealRecordPool.hour_features(h))
                                 for h in range(24)]
                    boxes_safe = [cbs_s.box(RealRecordPool.hour_features(h))
                                  for h in range(24)]
                q_day = np.array([pl.q_W for pl in offers["B4"]])
                committed = q_day > 0

                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=SOURCE, scale=SCALE)
                activations = rng.uniform(size=24) < pr["p_act"]
                activated = committed & activations
                w_day = np.zeros((24, 12))
                # The trace day travels with the hour. Two replayed hours off
                # the same trace day are one draw from the disturbance
                # process however different their market day and seed, so the
                # intervals below resample trace days rather than hours.
                trace_day = np.zeros(24, dtype=int)
                for h in range(24):
                    w_day[h], _, trace_day[h] = pool.draw_hour_with_day(h)

                for h in range(24):
                    rec = hourly_record(w_day[h], float(dew_res[h]), p.dt_ctrl)
                    w_max, E, w_D = float(rec[0]), float(rec[1]), float(rec[2])
                    # The downward channels are calibrated faces of the set,
                    # so an hour that breaches one is outside the set even when
                    # every upward channel sits well inside.
                    w_neg = float(rec[3]) if rec.size > 3 else 0.0
                    E_neg = float(rec[4]) if rec.size > 4 else 0.0
                    bd, bs = boxes_del[h], boxes_safe[h]
                    # An unbounded set is how the adaptive layer stands a stratum
                    # down. It contains every realization, so counting it as covered
                    # is true but uninformative; the stand-down rate is reported
                    # alongside and the bounded-only coverage is the sharp number.
                    fin_d = bool(np.isfinite([bd.w_Q_hi, bd.E_hi, bd.w_D_hi,
                                              bd.w_Q_lo]).all())
                    fin_s = bool(np.isfinite([bs.w_Q_hi, bs.E_hi, bs.w_D_hi,
                                              bs.w_Q_lo]).all())
                    # E_lo may legitimately be infinite: that is the lower face
                    # bounded by amplitude alone, which still certifies.
                    b = block_of(h, p5.N_BLOCKS)
                    rows.append({
                        "week": week, "date": DATE, "seed": seed, "hour": h,
                        "block": b, "trace_day": int(trace_day[h]),
                        "w_max": w_max, "E": E, "w_D": w_D, "w_neg": w_neg,
                        "E_neg": E_neg,
                        "T_dew_fc": float(t_dew_fc[h]),
                        "in_del": bool(bd.contains(*rec)),
                        "in_safe": bool(bs.contains(*rec)),
                        "bounded_del": fin_d, "bounded_safe": fin_s,
                        "alpha_del": float(getattr(cbd_s, "alpha", {}).get(b, np.nan)),
                        "alpha_safe": float(getattr(cbs_s, "alpha", {}).get(b, np.nan)),
                        "committed": bool(committed[h]),
                        "activated": bool(activated[h]),
                    })

                # Today's realized disturbances are tomorrow's calibration evidence;
                # the offers and the coverage test above were already fixed.
                # The selection offset is read before the per-block levels move,
                # so the committed hours are judged at the level their offers
                # were issued at, exactly as `update_day` does for the day.
                observe_committed(cbd_s, w_day, dew_res, committed,
                                  dt_s=pool.dt, day=day_index)
                observe_committed(cbs_s, w_day, dew_res, committed,
                                  dt_s=pool.dt, day=day_index)
                observe_day(cbd_s, w_day, dew_res, dt_s=pool.dt, day=day_index)
                observe_day(cbs_s, w_day, dew_res, dt_s=pool.dt, day=day_index)
        print(f"  collected {week}", flush=True)
    return pd.DataFrame(rows)


def cov(mask_hits: np.ndarray) -> tuple[float, int, int]:
    n = int(mask_hits.size)
    k = int(mask_hits.sum())
    return (k / n if n else float("nan"), k, n)


def bootstrap_test_ci(hits: np.ndarray, B: int, rng, clusters=None
                      ) -> tuple[float, float, float]:
    """Nonparametric bootstrap over the TEST set. Returns (median, 2.5%, 97.5%).

    The resampling unit is the trace day, not the replayed hour. The held-out
    block of this trace is 384 hours drawn from 16 days, and the replay draws
    those days many times over across market days and seeds, so hours sharing a
    trace day carry one draw from the disturbance process between them. An
    interval that resampled hours would widen with the number of replays rather
    than with the amount of independent evidence. Resampling whole trace days
    with replacement is the block bootstrap for clustered binary data, and it is
    the same unit the delivery-failure interval of Table~9 uses.
    """
    n = hits.size
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    if clusters is None:
        idx = rng.integers(0, n, size=(B, n))
        boot = hits[idx].mean(axis=1)
    else:
        labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
        m = labels.size
        sums = np.bincount(inv, weights=hits.astype(float), minlength=m)
        cnts = np.bincount(inv, minlength=m).astype(float)
        pick = rng.integers(0, m, size=(B, m))
        boot = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return (float(np.median(boot)),
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)))


def bootstrap_calibration_marginal(p, feats, recs, df, B, rng):
    """Bootstrap over the CALIBRATION half: refit ConditionalBoxes on a resampled
    record pool (new split_seed => new fit/cal partition + resample), recompute the
    24 hour-of-day boxes, and re-score the FIXED test set's marginal coverage. This is
    the estimator the reviewer most wants (does the *calibration* draw move coverage?).
    Returns dict set -> (median, lo, hi) for delivery and safety marginals."""
    hod = df["hour"].to_numpy()
    wmax = df["w_max"].to_numpy()
    E = df["E"].to_numpy()
    wD = df["w_D"].to_numpy()
    n_rec = recs.shape[0]
    out = {"delivery": [], "safety": []}
    for b in range(B):
        # resample the record pool with replacement, refit both boxes
        sel = rng.integers(0, n_rec, size=n_rec)
        f_b, r_b = feats[sel], recs[sel]
        cb_d = ConditionalBoxes(f_b, r_b, eps=EPS_DEL, k=K_NN, k_cal=K_CAL,
                                split_seed=b + 1)
        cb_s = ConditionalBoxes(f_b, r_b, eps=EPS_SAFE, k=K_NN, k_cal=K_CAL,
                                split_seed=b + 1)
        bd = [cb_d.box(RealRecordPool.hour_features(h)) for h in range(24)]
        bs = [cb_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
        hits_d = np.empty(len(df), dtype=bool)
        hits_s = np.empty(len(df), dtype=bool)
        for h in range(24):
            m = hod == h
            hits_d[m] = ((wmax[m] <= bd[h].w_Q_hi) & (E[m] <= bd[h].E_hi)
                         & (wD[m] <= bd[h].w_D_hi))
            hits_s[m] = ((wmax[m] <= bs[h].w_Q_hi) & (E[m] <= bs[h].E_hi)
                         & (wD[m] <= bs[h].w_D_hi))
        out["delivery"].append(hits_d.mean())
        out["safety"].append(hits_s.mean())
        if (b + 1) % 200 == 0:
            print(f"    calibration bootstrap {b + 1}/{B}", flush=True)
    res = {}
    for key, arr in out.items():
        a = np.asarray(arr)
        res[key] = (float(np.median(a)), float(np.percentile(a, 2.5)),
                    float(np.percentile(a, 97.5)))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)

    # ---- fit the certificate boxes EXACTLY as phase6 (single source of truth) ----
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE,
                              scale=SCALE)
    feats, recs = pool_fit.features_records()
    cb_del, cb_safe = make_calibrators(feats, recs, eps_del=EPS_DEL,
                                       eps_safe=EPS_SAFE, kind=p5.CALIB,
                                       k=K_NN, k_cal=K_CAL, n_blocks=p5.N_BLOCKS,
                                       gamma_sel=p5.GAMMA_SEL)
    adaptive = hasattr(cb_del, "update")
    print(f"W(c) fit on {len(recs)} real records ({SOURCE}); "
          f"eps_del={EPS_DEL}, eps_safe={EPS_SAFE}, calib={p5.CALIB}, "
          f"k={K_NN}, k_cal={K_CAL}, n_blocks={p5.N_BLOCKS}")

    # ---- replay all held-out test hours ----
    df = collect_test_points(p, cfg, cb_del, cb_safe, K)
    df.to_csv(OUT / f"test_points{SUFFIX}.csv", index=False)
    print(f"replayed {len(df)} held-out test hours "
          f"({len(p5.WEEKS)} weeks x 7 days x {len(SEEDS)} seeds x 24 h)")

    boot_rng = np.random.default_rng(SEED + 777)

    # ================= 1. MARGINAL =================
    marg_rows = []
    for set_name, col, eps in (("delivery", "in_del", EPS_DEL),
                               ("safety", "in_safe", EPS_SAFE)):
        hits = df[col].to_numpy()
        c, k, n = cov(hits)
        _, lo, hi = bootstrap_test_ci(hits, N_BOOTSTRAP, boot_rng,
                                      clusters=df["trace_day"].to_numpy())
        marg_rows.append({"set": set_name, "coverage": c, "ci_lo": lo, "ci_hi": hi,
                          "n": n, "target_1_minus_eps": 1 - eps,
                          "n_trace_days": int(df["trace_day"].nunique()),
                          "ci_kind": "trace_day_cluster_bootstrap"})

    # Calibration-half bootstrap for the marginal (the sharper reviewer concern).
    # It resamples the record pool and refits, which is a statement about a FROZEN
    # calibration. An adaptive level is refit from the replay itself, so the same
    # resampling would have to redo the whole replay per draw; the adaptive run
    # reports the realized level trajectory instead.
    if adaptive:
        cal_boot = {s_: (float("nan"),) * 3 for s_ in ("delivery", "safety")}
        print("adaptive calibration: calibration-half bootstrap not applicable")
    else:
        print("running calibration-half bootstrap for the marginal...")
        cal_boot = bootstrap_calibration_marginal(p, feats, recs, df, N_BOOTSTRAP,
                                                  np.random.default_rng(SEED + 999))
    for set_name in ("delivery", "safety"):
        med, lo, hi = cal_boot[set_name]
        for r in marg_rows:
            if r["set"] == set_name:
                r["cal_boot_median"] = med
                r["cal_boot_ci_lo"] = lo
                r["cal_boot_ci_hi"] = hi
    pd.DataFrame(marg_rows).to_csv(OUT / f"coverage_marginal{SUFFIX}.csv", index=False)

    # ================= 2. STRATIFIED =================
    strata = {}
    strata["scarcity"] = df["week"] == SCARCITY_WEEK
    strata["non-scarcity"] = df["week"] != SCARCITY_WEEK
    strata["humid(Tdew_fc>18C)"] = df["T_dew_fc"] > HUMID_THR_C
    strata["dry(Tdew_fc<=18C)"] = df["T_dew_fc"] <= HUMID_THR_C
    for name in HOUR_BINS:
        strata[f"hour_{name}"] = df["hour"].apply(hour_bin_label) == name
    # The stratum the coverage statement is conditional on under the Mondrian
    # construction. Reported for every calibration so the comparison is like-for-like.
    for b in sorted(df["block"].unique()):
        strata[f"block_{b}"] = df["block"] == b

    strat_rows = []
    for stratum, mask in strata.items():
        sub = df[mask]
        for set_name, col in (("delivery", "in_del"), ("safety", "in_safe")):
            hits = sub[col].to_numpy()
            c, k, n = cov(hits)
            _, lo, hi = bootstrap_test_ci(hits, N_BOOTSTRAP, boot_rng,
                                          clusters=sub["trace_day"].to_numpy())
            strat_rows.append({"stratum": stratum, "set": set_name, "coverage": c,
                               "ci_lo": lo, "ci_hi": hi, "n": n,
                               "n_trace_days": int(sub["trace_day"].nunique())})
    pd.DataFrame(strat_rows).to_csv(OUT / f"coverage_stratified{SUFFIX}.csv", index=False)

    # ================= 3. SELECTION =================
    sel_rows = []
    subsets = {"all": np.ones(len(df), dtype=bool),
               "committed": df["committed"].to_numpy(),
               "activated": df["activated"].to_numpy()}
    for subset, mask in subsets.items():
        sub = df[mask]
        for set_name, col, bcol in (("delivery", "in_del", "bounded_del"),
                                    ("safety", "in_safe", "bounded_safe")):
            hits = sub[col].to_numpy()
            c, k, n = cov(hits)
            cl = sub["trace_day"].to_numpy()
            _, lo, hi = bootstrap_test_ci(hits, N_BOOTSTRAP, boot_rng, clusters=cl)
            # An unbounded set contains every realization. Splitting the count keeps
            # the reported rate from being propped up by hours the calibration had
            # stood down: `coverage_bounded` is over the hours that carried a set.
            bnd = sub[bcol].to_numpy()
            hb = hits[bnd]
            cb_, _, nb_ = cov(hb) if hb.size else (float("nan"), 0, 0)
            _, blo, bhi = bootstrap_test_ci(hb, N_BOOTSTRAP, boot_rng,
                                            clusters=cl[bnd])
            sel_rows.append({"subset": subset, "set": set_name, "coverage": c,
                             "ci_lo": lo, "ci_hi": hi, "n": n,
                             "coverage_bounded": cb_, "bounded_ci_lo": blo,
                             "bounded_ci_hi": bhi, "n_bounded": nb_,
                             "stand_down_rate": float(1.0 - bnd.mean()) if n else
                                                float("nan")})
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(OUT / f"coverage_selection{SUFFIX}.csv", index=False)

    # ---- provenance ----
    write_manifest(OUT / f"provenance_phase12{SUFFIX}.json", seed=SEED, extra={
        "experiment": "phase12_stratified_coverage",
        "eps_delivery": EPS_DEL, "eps_safety": EPS_SAFE,
        "calibration": p5.CALIB, "n_blocks": p5.N_BLOCKS,
        "exact_rows": bool(__import__("encore.envelope.reachability",
                                      fromlist=["x"]).EXACT_ROWS_DEFAULT),
        "k_nn": K_NN, "k_cal": K_CAL, "n_bootstrap": N_BOOTSTRAP,
        "source": SOURCE, "scale": SCALE, "seeds": list(SEEDS),
        "weeks": p5.WEEKS, "n_test_hours": int(len(df)),
        "strata_definitions": {
            "scarcity": f"week == '{SCARCITY_WEEK}' (Winter Storm Heather)",
            "humid": f"predicted T_dew_fc > {HUMID_THR_C} C (else dry)",
            "hour_bins": {k: [min(v), max(v)] for k, v in HOUR_BINS.items()},
            "selection": "committed = B4 offer q>0 (after adjacency pruning); "
                         "activated = committed & (rng.uniform<p_act), mirrors phase6",
        },
        "bootstrap_kinds": {
            "stratified_and_selection": "test-set bootstrap, resampling whole TRACE DAYS with replacement (the unit that varies independently; same unit as the phase6 delivery-failure interval)",
            "marginal": "BOTH test-set bootstrap AND calibration-half bootstrap "
                        "(refit ConditionalBoxes on resampled record pool, new split)",
        },
        "coverage_def": "box.contains(w_max, E_pos, w_D, w_neg, E_neg) on the "
                        "REPLAYED hour; test "
                        "points constructed identically to the phase6 certificate replay",
    })

    # ---- console report ----
    print("\n==================== PHASE 12 COVERAGE REPORT ====================")
    print("\n[1] MARGINAL coverage (vs 1-eps target):")
    print(pd.DataFrame(marg_rows).round(4).to_string(index=False))
    print("\n[2] STRATIFIED coverage (test-bootstrap 95% CI):")
    print(pd.DataFrame(strat_rows).round(4).to_string(index=False))
    print("\n[3] SELECTION coverage (all vs committed vs activated):")
    print(sel_df.round(4).to_string(index=False))

    # ---- verdict: does price-selection erode coverage below the 1-eps target? ----
    def gc(subset, s):
        r = sel_df[(sel_df.subset == subset) & (sel_df.set == s)]
        return r["coverage"].iloc[0], r["ci_lo"].iloc[0], r["ci_hi"].iloc[0]
    a_del = gc("all", "delivery"); c_del = gc("committed", "delivery")
    ac_del = gc("activated", "delivery")
    tgt = 1 - EPS_DEL
    print("\n[VERDICT] delivery coverage (target 1-eps = {:.2f}):".format(tgt))
    print("  all       = {:.3f}  [{:.3f}, {:.3f}]".format(*a_del))
    print("  committed = {:.3f}  [{:.3f}, {:.3f}]".format(*c_del))
    print("  activated = {:.3f}  [{:.3f}, {:.3f}]".format(*ac_del))
    # honest test: the selected-hour coverage CI lower bound vs the target, and whether
    # the selected point estimate is meaningfully below the all-hours marginal.
    # A point estimate below the target is not the same finding as an interval
    # that excludes it. The first is a gap the correction still has to close;
    # the second is an erosion the certificate would be misreporting.
    ci_excludes = (c_del[2] < tgt) or (ac_del[2] < tgt)
    at_target = (c_del[0] >= tgt) and (ac_del[0] >= tgt)
    if at_target:
        print("  -> Selected-hour coverage sits at or above the 1-eps target.")
    elif not ci_excludes:
        print("  -> Selected-hour coverage is below target in point estimate and "
              "statistically consistent with it; the 95% interval covers it.")
    else:
        print("  -> WARNING: selected-hour coverage falls below the 1-eps target "
              "and its 95% interval excludes it.")

    # ---- paper-ready numbers report ----
    write_numbers_report(marg_rows, strat_rows, sel_df, df)
    # Naming the unsuffixed file here pointed readers at whichever run last
    # wrote one, which on this repository was months old.
    print(f"\noutputs written to results/phase12/ (see NUMBERS_REPORT{SUFFIX}.md)")


def write_numbers_report(marg_rows, strat_rows, sel_df, df):
    """Compact human-readable, paper-ready numbers report."""
    md = df[df.committed]
    ma = df[df.activated]
    def bin_frac(sub):
        hb = sub["hour"].apply(lambda h: "night" if h < 6 else "morning" if h < 12
                               else "afternoon" if h < 18 else "evening")
        return hb.value_counts(normalize=True).round(3).to_dict()
    lines = []
    lines.append("# Phase 12 — Stratified conformal-coverage report (paper-ready)\n")
    lines.append(f"- Data: {SOURCE} heat residuals + REAL KIAH NWP dew residuals + "
                 f"REAL ERCOT prices.\n"
                 f"- Held-out test hours: {len(df)} "
                 f"({len(p5.WEEKS)} weeks x 7 days x {len(SEEDS)} seeds x 24 h), "
                 f"replayed identically to the phase6 certificate replay.\n"
                 f"- Boxes: ConditionalBoxes split-conformal, k={K_NN}, k_cal={K_CAL}; "
                 f"delivery eps={EPS_DEL} (target {1-EPS_DEL:.2f}), "
                 f"safety eps={EPS_SAFE} (target {1-EPS_SAFE:.2f}); "
                 f"n_bootstrap={N_BOOTSTRAP}.\n")
    m = {r["set"]: r for r in marg_rows}
    lines.append("## 1. Marginal coverage\n")
    lines.append("| set | coverage | test-boot 95% CI | calib-boot 95% CI | target |")
    lines.append("|---|---|---|---|---|")
    for s in ("delivery", "safety"):
        r = m[s]
        lines.append("| {} | {:.4f} | [{:.4f}, {:.4f}] | [{:.4f}, {:.4f}] | {:.2f} |"
                     .format(s, r["coverage"], r["ci_lo"], r["ci_hi"],
                             r["cal_boot_ci_lo"], r["cal_boot_ci_hi"],
                             r["target_1_minus_eps"]))
    verdicts = []
    for s_ in ("delivery", "safety"):
        r = m[s_]
        verdicts.append("{} {:.3f} {} {:.2f}".format(
            s_, r["coverage"], ">=" if r["coverage"] >= r["target_1_minus_eps"]
            else "<", r["target_1_minus_eps"]))
    lines.append("\nMarginal coverage against target: " + "; ".join(verdicts) + ".\n")

    lines.append("## 2. Stratified coverage (test-bootstrap 95% CI)\n")
    lines.append("| stratum | set | coverage | 95% CI | n |")
    lines.append("|---|---|---|---|---|")
    for r in strat_rows:
        lines.append("| {} | {} | {:.4f} | [{:.4f}, {:.4f}] | {} |"
                     .format(r["stratum"], r["set"], r["coverage"],
                             r["ci_lo"], r["ci_hi"], r["n"]))
    dstrat = {r["stratum"]: r["coverage"] for r in strat_rows if r["set"] == "delivery"}
    sstrat = [r["coverage"] for r in strat_rows if r["set"] == "safety"]
    lo_k = min(dstrat, key=dstrat.get)
    hi_k = max(dstrat, key=dstrat.get)
    lines.append("\nDelivery coverage across strata runs from {:.3f} ({}) to {:.3f} "
                 "({}); the safety set stays at or above {:.3f} in every stratum. "
                 "The k-NN construction states a marginal rate, so its per-stratum "
                 "column is a diagnostic. The stratified construction states a rate "
                 "conditional on the block, so the same column is a claim.\n"
                 .format(dstrat[lo_k], lo_k, dstrat[hi_k], hi_k, min(sstrat)))

    lines.append("## 3. Selection coverage — the crux\n")
    lines.append("| subset | set | coverage | 95% CI | n | coverage (sets that were "
                 "issued) | n issued | stand-down |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in sel_df.iterrows():
        lines.append("| {} | {} | {:.4f} | [{:.4f}, {:.4f}] | {} | {:.4f} | {} | {:.3f} |"
                     .format(r["subset"], r["set"], r["coverage"],
                             r["ci_lo"], r["ci_hi"], int(r["n"]),
                             r["coverage_bounded"], int(r["n_bounded"]),
                             r["stand_down_rate"]))
    lines.append(f"\nSelection composition: committed hours are "
                 f"{bin_frac(md)} by daypart "
                 f"and {100*(md['T_dew_fc']>HUMID_THR_C).mean():.0f}% humid "
                 f"(vs {100*(df['T_dew_fc']>HUMID_THR_C).mean():.0f}% of all hours). "
                 "\n")
    ad = sel_df[(sel_df.subset=='all') & (sel_df.set=='delivery')].iloc[0]
    cd = sel_df[(sel_df.subset=='committed') & (sel_df.set=='delivery')].iloc[0]
    acd = sel_df[(sel_df.subset=='activated') & (sel_df.set=='delivery')].iloc[0]
    lines.append("### Verdict\n")
    tgt = 1 - EPS_DEL
    holds = (cd["coverage"] >= tgt) and (acd["coverage"] >= tgt)
    covers = (cd["ci_hi"] >= tgt) and (acd["ci_hi"] >= tgt)
    if holds:
        reading = ("Selected-hour coverage sits at or above the target, so the "
                   "rate the product promises is the rate the selected hours "
                   "realize.")
    elif covers:
        reading = ("Selected-hour coverage is below the target in point estimate "
                   "and its 95% interval covers the target, so the selected-hour "
                   "rate is the number to quote and it is consistent with the "
                   "promise.")
    else:
        reading = ("Selected-hour coverage sits below the target and its interval "
                   "excludes it, so the selected-hour rate is the number the "
                   "certificate must quote.")
    lines.append(f"Delivery coverage: all-hours {ad['coverage']:.3f}, "
                 f"committed {cd['coverage']:.3f} [{cd['ci_lo']:.3f}, {cd['ci_hi']:.3f}], "
                 f"activated {acd['coverage']:.3f} "
                 f"[{acd['ci_lo']:.3f}, {acd['ci_hi']:.3f}]; target 1-eps={tgt:.2f}; "
                 f"stand-down rate on committed hours {cd['stand_down_rate']:.3f}. "
                 + reading + "\n")
    (OUT / f"NUMBERS_REPORT{SUFFIX}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
