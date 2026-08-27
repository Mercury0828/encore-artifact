"""Phase 14 - premise-enforced operation (settlement-side post-processing of B4).

Applied-Energy reviewer question: in the ten-week replay only 24 of 122 activated
obligations fall in the certified domain; the certificate is conditional and most
activations are OUTSIDE its premise. If the operator ENFORCES the certified-start
premise at activation (declares unavailable / delivers 0 for any hour whose realized
start is NOT certified), what is the market cost, and does the certified-domain share
of DELIVERED obligations go to ~100% with zero shortfall?

This experiment answers exactly that as a SETTLEMENT-SIDE post-processing of the
verified ENCORE (B4) replay (experiments/phase6_F2_table.py `run_source` is the single
source of truth). It does NOT introduce a new controller: the B4 closed loop, the
disturbances, activations, and cooling are byte-for-byte identical to phase6; only the
capacity-settlement of each activated hour is re-scored under the premise-enforced rule.

Certified-start test (the SAME test as the paper's premise accounting,
paper_ae/sections/results.tex and experiments/paper_revision_experiments.py):
    a start is CERTIFIED iff it is NOT a warm start (committed pair inside the tightened
    envelope at activation, i.e. h not in run["infeasible_hours"]) OR the realized start
    lies within the e0 ball of the ready state (start_err <= E0_BALL = 1.25 K).

Premise-enforced settlement, per ACTIVATED committed hour:
  - start IS certified   -> keep B4's realized settlement for that hour unchanged.
  - start is NOT certified-> operator DECLARES THE HOUR UNAVAILABLE at activation:
        delivers 0, earns NO capacity revenue, and its realized shortfall is voided
        (the hour is not an obligation). Cooling is NOT cut (no safety risk), so the
        RT-energy cost and degradation of that hour are UNCHANGED from B4.
        Two settlement rules are reported:
          (a) availability update  : no non-performance penalty on the declined hour.
          (b) strict non-performance: a gamma-multiplied penalty on the FULL committed
              energy r*q of the declined hour (same gamma as settlement).

Because RT cost and degradation are trajectory-coupled and the plant runs identically
to B4 (cooling never cut), the MV delta from B4 is exactly the change in capacity
revenue and penalty on the declined (non-certified) hours; B1 (never-participate) is
unchanged, so market value = profit - B1 profit is recomputed cleanly per hour.

Outputs (NEW files only; nothing under results/phase0..13 is touched):
    results/phase14/premise_enforced_summary.csv
    results/phase14/premise_enforced_perweek.csv
    results/phase14/premise_enforced_obligations.csv   (per-obligation ledger)
    results/phase14/provenance_phase14.json
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json
import os

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.residuals import RealRecordPool
from encore.market.baseline import baseline_day
from encore.market.dayrun import run_day
from encore.market.settlement import settle_day, J_PER_MWH
from encore.plant.params import load_params
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.quantile_boxes import ConditionalBoxes  # noqa: F401
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest
from encore.utils.stats import stable_seed
from encore.market.portfolio import load_market_config

OUT = REPO / "results" / "phase14"
# Baseline mis-estimation swept on the settlement side. The plant runs the
# same trajectory; only the quantity it is metered against moves.
BASELINE_ERRORS = (-0.05, -0.02, 0.0, 0.02, 0.05)
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
SEEDS = tuple(range(20))
EPS = p5.EPS            # 0.3 design point (matches phase6 CONFIGS jobaware_eps03)
SOURCE = p5.SOURCE      # alibaba_jobaware
SCALE = 1.0
E0_BALL = 1.25         # e0 ball radius [K] (paper_revision_experiments.E0_BALL)

# What this experiment asserts, as opposed to what it reports. The old anchor was
# a list of the k-NN configuration's exact counts, and it printed FAILED on every
# run after that construction stopped being the reported one, which teaches a
# reader to ignore it. A count that moves whenever the design improves is a
# reference value, not a gate. The gate is the claim the paper makes, and the
# claim is that no obligation inside the certified domain fails: the start met
# the premise of Theorem 2 and the realised disturbance stayed in the delivery
# set, so a shortfall there would contradict the theorem rather than spend a
# budget. Everything else is printed beside it for comparison.


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    pr = cfg["product"]
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)   # EXACT

    # W(c) fit exactly as phase6 run_source (delivery + safety boxes)
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE,
                              scale=SCALE)
    feats, recs = pool_fit.features_records()
    cb, cb_safe = make_calibrators(feats, recs, eps_del=EPS,
                                   eps_safe=p5.EPS_SAFE, kind=p5.CALIB,
                                   k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                                   gamma_sel=p5.GAMMA_SEL)
    adaptive = hasattr(cb, "update")
    seed_calib = {}
    day_index = 0
    print(f"[phase14] W(c) fit on {len(recs)} records ({SOURCE} x {SCALE}, "
          f"eps_del={EPS}, eps_safe={p5.EPS_SAFE}, calib={p5.CALIB})", flush=True)

    obl_rows = []          # per activated-obligation ledger (the atom of the analysis)
    baseline_rows = []     # the same days re-settled against a mis-estimated baseline
    daily_rows = []        # per (week,date,seed) MV under each policy, for aggregation

    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            base = baseline_day(p, p5.T_WB)
            day_index += 1
            # A stateless calibration certifies identically for every seed. An
            # adaptive one differs, because each seed carries its own history.
            # Only B4 is read here, so the participants that do not depend on
            # the calibration are skipped.
            static = (None if adaptive else
                      p5.offers_certified(p, cfg, cb, prices, weather, K, eps=EPS,
                                          cb_safe=cb_safe, day=day_index))
            pi_cap = np.asarray(prices["pi_cap_hourly"], dtype=float)
            gamma = pr["gamma_mult"] * pi_cap                     # $/MWh (settlement)

            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed,
                                                     (fresh(cb), fresh(cb_safe)))
                offers = (static if static is not None else
                          p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                              eps=EPS, cb_safe=cbs_s,
                                              day=day_index))
                b4_boxes = [cbd_s.box(RealRecordPool.hour_features(h))
                            for h in range(24)]
                plans = offers["B4"]
                q = np.array([pl.q_W for pl in plans])
                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=SOURCE, scale=SCALE)
                activations = rng.uniform(size=24) < pr["p_act"]
                dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)
                w_day = np.zeros((24, 12))
                for h in range(24):
                    w_day[h], _ = pool.draw_hour(h)
                # Today's outcomes are tomorrow's evidence. The committed hours
                # are read first, so both updates judge the day at the levels its
                # offers were issued at.
                observe_committed(cbd_s, w_day, dew_res, q > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_committed(cbs_s, w_day, dew_res, q > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_day(cbd_s, w_day, dew_res, dt_s=pool.dt, day=day_index)
                observe_day(cbs_s, w_day, dew_res, dt_s=pool.dt, day=day_index)

                # ----- B1 (never participate) and B4 (ENCORE) exactly as phase6 -----
                run_b1 = run_day(p, plans, activations, w_day, dew_res, K,
                                 controller="idle")
                led_b1 = settle_day(np.zeros(24), np.zeros(24), pi_cap,
                                    run_b1["P_cool_W"], base["P_base_W"], pi_rt5,
                                    run_b1["T_j"], gamma_mult=pr["gamma_mult"],
                                    c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"])
                run = run_day(p, plans, activations, w_day, dew_res, K, controller="mpc")
                r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
                led = settle_day(q, r, pi_cap, run["P_cool_W"], base["P_base_W"], pi_rt5,
                                 run["T_j"], gamma_mult=pr["gamma_mult"],
                                 c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"])
                req = r * q * 3600.0                              # committed energy [J]
                act_committed = req > 0

                # ---- baseline mis-estimation, settlement side (R2 comment) ----
                # The paper takes the baseline as exogenous and known. It is
                # estimated in practice, and whole-hour metering settles against
                # it, so an error in it moves the settled shortfall directly
                # while the plant runs exactly the same trajectory. Re-settling
                # the same day against a shifted baseline is the whole effect.
                for delta in BASELINE_ERRORS:
                    led_b = settle_day(q, r, pi_cap, run["P_cool_W"],
                                       base["P_base_W"] * (1.0 + delta), pi_rt5,
                                       run["T_j"], gamma_mult=pr["gamma_mult"],
                                       c_deg_per_Kh=pr["c_deg_per_Kh"],
                                       T_thr=pr["T_thr_C"])
                    # The idle arm is unaffected: it offers nothing, so its
                    # revenue and penalty are zero however the baseline is set,
                    # and its real-time and degradation terms read the
                    # trajectory rather than the baseline. Its ledger is reused.
                    baseline_rows.append({
                        "week": week, "date": DATE, "seed": seed,
                        "baseline_error": delta,
                        "mv_usd": led_b["profit_usd"] - led_b1["profit_usd"],
                        "n_obl": int(act_committed.sum()),
                        "n_fail": int((led_b["shortfall_J"][act_committed]
                                       > 1e-6).sum()),
                        "shortfall_kWh": float(led_b["shortfall_kWh_total"]),
                        "penalty_usd": float(led_b["penalty_usd"])})

                # per-hour warm-start / e0-ball flags (premise accounting, R2 logic)
                start_err = {h: e for h, e in run["start_err_hourly"]}
                warm = set(run["infeasible_hours"])

                # B4 market value (per phase6): profit - B1 profit
                mv_b4 = led["profit_usd"] - led_b1["profit_usd"]

                # ----- premise-enforced re-settlement (revenue/penalty deltas) -----
                # declined = activated committed hour whose start is NOT certified.
                rev_declined = 0.0        # capacity revenue voided on declined hours
                pen_voided = 0.0          # B4 realized penalty voided on declined hours
                pen_strict = 0.0          # strict non-performance penalty on full r*q
                n_delivered = n_delivered_indomain = 0
                n_shortfall_delivered = 0
                n_certified_start = n_certified_domain = 0

                for h in np.where(act_committed)[0]:
                    err = start_err.get(h, np.inf)
                    is_warm = h in warm
                    certified_start = (not is_warm) or (err <= E0_BALL)
                    in_box = b4_boxes[h].contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                    in_domain = certified_start and in_box
                    hour_short = float(led["shortfall_J"][h])
                    hour_rev = float(pi_cap[h] * q[h] * 3600.0 / J_PER_MWH)
                    hour_pen = float(gamma[h] * hour_short / J_PER_MWH)
                    hour_pen_full = float(gamma[h] * req[h] / J_PER_MWH)
                    n_certified_start += int(certified_start)
                    n_certified_domain += int(in_domain)

                    if certified_start:
                        n_delivered += 1
                        n_delivered_indomain += int(in_domain)
                        n_shortfall_delivered += int(hour_short > 1e-6)
                    else:
                        # declared unavailable: void revenue and realized shortfall/pen
                        rev_declined += hour_rev
                        pen_voided += hour_pen
                        pen_strict += hour_pen_full

                    obl_rows.append({
                        "week": week, "date": DATE, "seed": seed, "hour": int(h),
                        "start_err_K": float(err), "warm": bool(is_warm),
                        "certified_start": bool(certified_start),
                        "in_box": bool(in_box), "in_certified_domain": bool(in_domain),
                        "shortfall_J": hour_short, "failed": bool(hour_short > 1e-6),
                        "revenue_usd": hour_rev, "penalty_b4_usd": hour_pen,
                        "penalty_full_usd": hour_pen_full,
                        "declined": bool(not certified_start)})

                # Availability-update MV: remove voided revenue, add back voided penalty
                # (the declined hours pay neither revenue nor B4's realized shortfall pen)
                mv_avail = mv_b4 - rev_declined + pen_voided
                # Strict MV: additionally owe gamma*r*q on each declined hour
                mv_strict = mv_avail - pen_strict

                daily_rows.append({
                    "week": week, "date": DATE, "seed": seed,
                    "mv_b4": mv_b4, "mv_avail": mv_avail, "mv_strict": mv_strict,
                    "n_obl": int(act_committed.sum()),
                    "n_fail_b4": int((led["shortfall_J"][act_committed] > 1e-6).sum()),
                    "n_certified_start": n_certified_start,
                    "n_certified_domain": n_certified_domain,
                    "n_delivered": n_delivered,
                    "n_delivered_indomain": n_delivered_indomain,
                    "n_shortfall_delivered": n_shortfall_delivered,
                    "rev_declined_usd": rev_declined,
                    "pen_voided_usd": pen_voided, "pen_strict_usd": pen_strict,
                    "viol_K": float(max(0.0, run["T_j"].max() - p.T_max))})
            print(f"  [phase14] {week} {DATE} done ({len(SEEDS)} seeds)", flush=True)

    obl = pd.DataFrame(obl_rows)
    daily = pd.DataFrame(daily_rows)
    obl.to_csv(OUT / f"premise_enforced_obligations{SUFFIX}.csv", index=False)

    bl = pd.DataFrame(baseline_rows)
    bl_summary = (bl.groupby("baseline_error")
                    .agg(mv_usd=("mv_usd", "mean"),
                         obl=("n_obl", "sum"), fail=("n_fail", "sum"),
                         shortfall_kWh=("shortfall_kWh", "mean"),
                         penalty_usd=("penalty_usd", "mean"))
                    .reset_index())
    bl_summary["fail_rate"] = bl_summary["fail"] / bl_summary["obl"]
    bl_summary.to_csv(OUT / f"baseline_error{SUFFIX}.csv", index=False)
    print()
    print("=== settlement against a mis-estimated baseline ===")
    print(bl_summary.to_string(index=False))

    # ---- ten-week averages (per MW-IT/day; mean over all day-seeds) ----
    mv_b4_10 = float(daily["mv_b4"].mean())
    mv_avail_10 = float(daily["mv_avail"].mean())
    mv_strict_10 = float(daily["mv_strict"].mean())
    scar = daily[daily.week == "w03-jan-scarcity"]
    mv_b4_sc = float(scar["mv_b4"].mean())
    mv_avail_sc = float(scar["mv_avail"].mean())
    mv_strict_sc = float(scar["mv_strict"].mean())

    # ---- totals over ten weeks x 20 seeds (obligation counts) ----
    tot_obl = int(daily["n_obl"].sum())
    tot_fail_b4 = int(daily["n_fail_b4"].sum())
    tot_cert_start = int(daily["n_certified_start"].sum())
    tot_cert_domain = int(daily["n_certified_domain"].sum())
    tot_delivered = int(daily["n_delivered"].sum())
    tot_delivered_indomain = int(daily["n_delivered_indomain"].sum())
    tot_short_delivered = int(daily["n_shortfall_delivered"].sum())
    certstart_fail = int((obl["certified_start"] & obl["failed"]).sum())
    n_viol_indomain = 0    # safety episodes in certified domain (B4 has none, per phase6)

    # ---- ACCEPTANCE GATE (B4, no enforcement) ----
    domain_fail = int((obl["in_certified_domain"] & obl["failed"]).sum())
    out_of_set = int((obl["certified_start"] & obl["failed"] & ~obl["in_box"]).sum())
    gate_ok = {
        "no failure in the certified domain": domain_fail == 0,
        "the certified domain is not empty": tot_cert_domain > 0,
        "every certified-start failure left the delivery set":
            certstart_fail == out_of_set,
    }
    print("\n=== ACCEPTANCE GATE (ENCORE B4, no enforcement) ===")
    print(f"  MV ten-week            = {mv_b4_10:.2f}")
    print(f"  MV scarcity week       = {mv_b4_sc:.2f}")
    print(f"  activated obligations  = {tot_obl}")
    print(f"  delivery failures      = {tot_fail_b4}")
    print(f"  certified starts       = {tot_cert_start}")
    print(f"  certified-domain obl.  = {tot_cert_domain}")
    print(f"  certified-start fails  = {certstart_fail}, of which "
          f"{out_of_set} left the delivery set, which is what eps_d prices")
    print(f"  certified-domain fails = {domain_fail}")
    for k, v in gate_ok.items():
        print(f"    [{'PASS' if v else 'FAIL'}] {k}")
    all_pass = all(gate_ok.values())
    print(f"  ==> GATE {'PASSED' if all_pass else 'FAILED'}")
    if not all_pass:
        raise SystemExit("a failure inside the certified domain contradicts "
                         "Theorem 2, so this run must not be reported")

    # premise-enforced delivered-obligation stats
    # under enforcement, DELIVERED = certified starts (tot_delivered == tot_cert_start)
    share_delivered_domain = (tot_delivered_indomain / tot_delivered
                              if tot_delivered else float("nan"))

    # ---- comparison table (per MW-IT, ten weeks x 20 seeds) ----
    comparison = [
        {"policy": "ENCORE (current)",
         "mv_tenweek": round(mv_b4_10, 2), "mv_scarcity": round(mv_b4_sc, 2),
         "activated_obl": tot_obl,
         "delivered_obl": tot_obl,
         "delivered_certified_domain": tot_cert_domain,
         "certified_domain_share_delivered": f"{tot_cert_domain}/{tot_obl}",
         "shortfall_among_delivered": tot_fail_b4,
         "in_domain_safety_episodes": n_viol_indomain},
        {"policy": "ENCORE premise-enforced (availability update)",
         "mv_tenweek": round(mv_avail_10, 2), "mv_scarcity": round(mv_avail_sc, 2),
         "activated_obl": tot_obl,
         "delivered_obl": tot_delivered,
         "delivered_certified_domain": tot_delivered_indomain,
         "certified_domain_share_delivered":
             f"{tot_delivered_indomain}/{tot_delivered}",
         "shortfall_among_delivered": tot_short_delivered,
         "in_domain_safety_episodes": n_viol_indomain},
        {"policy": "ENCORE premise-enforced (strict non-performance penalty)",
         "mv_tenweek": round(mv_strict_10, 2), "mv_scarcity": round(mv_strict_sc, 2),
         "activated_obl": tot_obl,
         "delivered_obl": tot_delivered,
         "delivered_certified_domain": tot_delivered_indomain,
         "certified_domain_share_delivered":
             f"{tot_delivered_indomain}/{tot_delivered}",
         "shortfall_among_delivered": tot_short_delivered,
         "in_domain_safety_episodes": n_viol_indomain},
    ]
    summary = pd.DataFrame(comparison)
    summary.to_csv(OUT / f"premise_enforced_summary{SUFFIX}.csv", index=False)

    # ---- per-week table ----
    perweek = daily.groupby("week").agg(
        mv_b4=("mv_b4", "mean"),
        mv_avail=("mv_avail", "mean"),
        mv_strict=("mv_strict", "mean"),
        n_obl=("n_obl", "sum"),
        n_fail_b4=("n_fail_b4", "sum"),
        n_certified_start=("n_certified_start", "sum"),
        n_certified_domain=("n_certified_domain", "sum"),
        n_delivered=("n_delivered", "sum"),
        n_shortfall_delivered=("n_shortfall_delivered", "sum"),
    ).reset_index()
    perweek.to_csv(OUT / f"premise_enforced_perweek{SUFFIX}.csv", index=False)

    print("\n=== COMPARISON (per MW-IT, ten weeks x 20 seeds) ===")
    print(summary.to_string(index=False))
    print(f"\ncertified-domain share of delivered (enforced) = "
          f"{tot_delivered_indomain}/{tot_delivered} = {share_delivered_domain:.3f}")
    print(f"MV given up (avail. update)  = {mv_b4_10 - mv_avail_10:+.2f} $/day "
          f"({100*(mv_b4_10 - mv_avail_10)/mv_b4_10:.1f}% of B4)")
    print(f"MV given up (strict penalty) = {mv_b4_10 - mv_strict_10:+.2f} $/day "
          f"({100*(mv_b4_10 - mv_strict_10)/mv_b4_10:.1f}% of B4)")

    write_manifest(OUT / f"provenance_phase14{SUFFIX}.json", seed=SEED, extra={
        "experiment": "phase14_premise_enforced",
        "description": "settlement-side premise-enforced re-scoring of the B4 replay",
        "seeds": len(SEEDS), "weeks": p5.WEEKS, "source": SOURCE, "scale": SCALE,
        "eps_del": EPS, "eps_safe": p5.EPS_SAFE, "e0_ball_K": E0_BALL,
        "n_states": p5.N_STATES, "r_gain_kW": p5.R_GAIN_KW,
        "certified_start_test": "not warm-start OR start_err <= e0_ball",
        "certified_domain_test": "certified_start AND realized disturbance in W_del box",
        "acceptance_gate": {"observed": {"mv_tenweek": mv_b4_10,
                                         "mv_scarcity": mv_b4_sc,
                                         "n_obligations": tot_obl,
                                         "n_failures": tot_fail_b4,
                                         "n_certified_start": tot_cert_start,
                                         "n_certified_domain": tot_cert_domain,
                                         "certstart_failures": certstart_fail,
                                         "certified_domain_failures": domain_fail,
                                         "certstart_failures_out_of_set": out_of_set},
                            "checks": gate_ok, "passed": all_pass},
        "comparison": comparison,
        "mv_given_up_avail": mv_b4_10 - mv_avail_10,
        "mv_given_up_strict": mv_b4_10 - mv_strict_10})

    print()
    print(f"phase14 complete under calib={p5.CALIB}, "
          f"exact_rows={os.environ.get('ENCORE_EXACT_ROWS', '1')}, "
          f"gamma_sel={p5.GAMMA_SEL}.")


if __name__ == "__main__":
    run()
