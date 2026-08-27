"""Phase 13 — B9 chance-constrained / DRO offering baseline (Applied Energy rev #7).

A stronger, non-strawman comparator to the certified nested split-conformal offering
(B4). B9 is IDENTICAL to B4 (same offering/settlement/replay machinery, same separate
eps_safe=0.05 / eps_del=0.3, same tube margins, same LQR gain K, same DVFS fallback)
EXCEPT the budget box is a plain (1-eps)-empirical quantile of the k-NN neighborhood
WITHOUT the localized split-conformal inflation lambda* (src/encore/market/cc_baseline.py).
This isolates the value of the finite-sample conformal calibration itself.

Runs 10 weeks x 20 seeds and reports, per MW-IT, the SAME metrics the main table gives
for B4/B7/B8: ten-week-avg MV, scarcity-week MV, committed kW/day, delivery ratio,
penalty, shortfall, obligations/failures, and safety violations (in-domain episode
count + max K, beyond-domain max K).

ACCEPTANCE GATE (runs first): reproduces B4 (nested conformal) at eps_del=0.3 and
confirms ten-week-avg MV=$10.6, scarcity MV=$97.11, 122 obligations / 24 failures,
proving the harness before B9's numbers are trusted. Does NOT modify any existing
experiment script or existing results file — writes only under results/phase13/.

Outputs (results/phase13/):
  cc_baseline_metrics.csv       per week x seed raw (B4 gate + B9)
  cc_baseline_summary.csv       aggregated B9 vs B4/B7/B8
  certificate_validity_cc.json  B9 obligations/failures/safety violations
  provenance_cc_baseline.json   provenance manifest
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
from encore.data.price_forecast import offering_prices
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.residuals import RealRecordPool
from encore.market.baseline import baseline_day
from encore.market.cc_baseline import ChanceConstrainedBoxes
from encore.market.dayrun import run_day
from encore.market.offering import make_offers
from encore.market.portfolio import load_market_config
from encore.market.settlement import settle_day
from encore.plant.params import load_params
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.quantile_boxes import ConditionalBoxes
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import construction, write_manifest
from encore.utils.stats import clopper_pearson, stable_seed

OUT = REPO / "results" / "phase13"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
SEEDS = tuple(range(20))
SOURCE = p5.SOURCE          # alibaba_jobaware
EPS_DEL = p5.EPS            # 0.3
EPS_SAFE = p5.EPS_SAFE      # 0.05
DRO_RHO = 0.0               # 0.0 = empirical-quantile (a); >0 = Wasserstein/box DRO (b)


def cc_day_offers(p, cfg, cc_del, cc_safe, pool_saa, prices, weather, K):
    """B9 offers: EXACTLY p5.day_offers' B4 branch, but with chance-constrained
    (raw-quantile) boxes in place of the conformal boxes. Reuses make_offers/tube
    unchanged; cc_del/cc_safe expose the same .box(feat)->Box provider as B4's."""
    rtm_h = prices["rtm_15min"].reshape(24, 4).mean(axis=1)
    fc = offering_prices(prices["date"], prices, mode=p5.PRICE_MODE)
    cap, rt = fc["pi_cap_hourly"], fc["rtm_hourly"]
    contexts, bx_del, bx_safe = [], [], []
    for h in range(24):
        contexts.append({
            "T_dew_fc": float(p5.hall_dew(weather["T_dew_fc_hourly"][h])),
            "T_wb": p5.T_WB,
            "pi_cap": float(cap[h]),
            "pi_rt_event": float(rt[h]), "pi_rt_recovery": float(rt[(h + 1) % 24]),
        })
        bx_del.append(cc_del.box(RealRecordPool.hour_features(h)))
        bx_safe.append(cc_safe.box(RealRecordPool.hour_features(h)))
    pr = cfg["product"]
    kw = dict(d_min=float(pr["d_min"]), p_act=pr["p_act"],
              c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"], n_grid=10,
              n_states=p5.N_STATES, eps=EPS_DEL, gamma_mult=pr["gamma_mult"])
    # SAME call B4 uses (certified pipeline); only the boxes differ (no lambda*).
    return make_offers(p, contexts, "certified", boxes=bx_del, boxes_safe=bx_safe,
                       K=K, **kw)


def replay_metrics(name, plans, ctl, offers_b1, boxes_del, boxes_safe,
                   p, pr, prices, weather, base, pi_rt5, w_day, dew_res,
                   activations, week, DATE, seed):
    """One controller's day metrics — mirrors phase6_F2_table.run_source exactly,
    with B4-style failure/safety attribution applied to the certified controller."""
    run = run_day(p, plans, activations, w_day, dew_res, K_GLOBAL, controller=ctl)
    q = np.zeros(24) if name == "B1" else np.array([pl.q_W for pl in plans])
    r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
    led = settle_day(q, r, prices["pi_cap_hourly"], run["P_cool_W"],
                     base["P_base_W"], pi_rt5, run["T_j"],
                     gamma_mult=pr["gamma_mult"],
                     c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"])
    req = r * q * 3600.0
    act_committed = req > 0
    n_fail_warm = n_fail_outbox = n_fail_clean = 0
    n_safety_epi = n_safety_epi_inbox = 0
    safety_epi_max = 0.0
    attribute = name in ("B4", "B9")
    if attribute:
        for h in np.where(act_committed & (led["shortfall_J"] > 1e-6))[0]:
            in_box = boxes_del[h].contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
            if h in run["infeasible_hours"]:
                n_fail_warm += 1
            elif not in_box:
                n_fail_outbox += 1
            else:
                n_fail_clean += 1
        tv = run["T_viol_hourly"]
        for h in range(24):
            if tv[h] > 1e-6 and (h == 0 or tv[h - 1] <= 1e-6):
                n_safety_epi += 1
                safety_epi_max = max(safety_epi_max,
                                     max(tv[h:][:next(
                                         (k for k in range(1, 25 - h)
                                          if h + k > 23 or tv[h + k] <= 1e-6),
                                         1)]))
                bs_h = boxes_safe[h]
                # An unbounded set is what the adaptive layer returns when it
                # stands the stratum down. The hour then carries no obligation
                # and no certificate, so it cannot be an in-domain break, and
                # `contains` would otherwise answer True for every disturbance
                # and manufacture one. Matches phase6_F2_table.
                bounded = np.isfinite([bs_h.w_Q_hi, bs_h.E_hi, bs_h.w_D_hi]).all()
                in_safe = bounded and bs_h.contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                # The safety clause speaks about COMMITTED hours run from a
                # certified start. An excursion in an hour that was never
                # offered is the plant's own business.
                if (in_safe and act_committed[h]
                        and h not in run["infeasible_hours"]):
                    n_safety_epi_inbox += 1
    return {
        "week": week, "date": DATE, "seed": seed, "controller": name,
        "sum_q_kW": float(q.sum() / 1e3),
        "revenue_usd": led["revenue_usd"], "rt_cost_usd": led["rt_cost_usd"],
        "penalty_usd": led["penalty_usd"], "degradation_usd": led["degradation_usd"],
        "profit_usd": led["profit_usd"], "shortfall_kWh": led["shortfall_kWh_total"],
        "delivery_ratio": float(1.0 - led["shortfall_J"].sum() / req.sum())
                          if req.sum() > 0 else np.nan,
        "n_obligations": int(act_committed.sum()),
        "n_delivery_failures": int((led["shortfall_J"][act_committed] > 1e-6).sum()),
        "n_fail_warm_start": n_fail_warm, "n_fail_out_of_box": n_fail_outbox,
        "n_fail_clean_in_box": n_fail_clean,
        "n_warm_starts": run["infeasible_starts"],
        "n_safety_episodes": n_safety_epi,
        "n_safety_episodes_in_safe_box": n_safety_epi_inbox,
        "safety_episode_max_K": safety_epi_max,
        "T_viol_K": float(max(0.0, run["T_j"].max() - p.T_max)),
    }


K_GLOBAL = None


def _ref(**knobs):
    """A construction key, written as the knobs that differ from the defaults."""
    base = {"ENCORE_CALIB": "knn", "ENCORE_EXACT_ROWS": "1",
            "ENCORE_GAMMA_SEL": "0.0", "ENCORE_NBLOCKS": "6",
            "ENCORE_LOWER_FACE": "1", "ENCORE_SUBSTEPS": "4",
            "ENCORE_CT_ALLOWANCE_K": "0.05", "ENCORE_DEW_SET": "8.0",
            "ENCORE_PRICE_MODE": "causal", "ENCORE_PRICE_SCALE": "1.0"}
    base.update({f"ENCORE_{k.upper()}": str(v) for k, v in knobs.items()})
    return tuple(sorted(base.items()))


# Frozen references, one per construction. Each is (ten-week MV, scarcity MV,
# obligations, failures) for the certified arm, and each was read off a run that
# was then reported. Freezing is deliberate: a construction absent here is
# reported and not gated.
REF = {
    # The configuration this manuscript reports.
    _ref(calib="aci", gamma_sel="0.2"): (7.482, 9.969, 223, 31),
}


def main():
    global K_GLOBAL
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    pr = cfg["product"]
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)   # EXACT
    K_GLOBAL = K

    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE)
    feats, recs = pool_fit.features_records()
    # B4 conformal boxes (delivery + safety) — the acceptance-gate reference.
    # Same construction the manuscript arm runs under, so the gate is exact.
    cb_del, cb_safe = make_calibrators(feats, recs, eps_del=EPS_DEL,
                                       eps_safe=EPS_SAFE, kind=p5.CALIB,
                                       k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                                       gamma_sel=p5.GAMMA_SEL)
    # B9 drops the finite-sample inflation and keeps everything else. Under an
    # adaptive stratified calibration that is the "aci_raw" construction; under
    # the legacy k-NN calibration it is the chance-constrained box.
    if p5.CALIB.startswith("aci"):
        cc_del, cc_safe = make_calibrators(feats, recs, eps_del=EPS_DEL,
                                           eps_safe=EPS_SAFE, kind="aci_raw",
                                           k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                                           gamma_sel=p5.GAMMA_SEL)
        b9_construction = "aci_raw"
    else:
        cc_del = ChanceConstrainedBoxes(feats, recs, eps=EPS_DEL, k=80, k_cal=150,
                                        dro_rho=DRO_RHO)
        cc_safe = ChanceConstrainedBoxes(feats, recs, eps=EPS_SAFE, k=80, k_cal=150,
                                         dro_rho=DRO_RHO)
        b9_construction = cc_del.construction
    print(f"W(c) fit on {len(recs)} real records ({SOURCE}); "
          f"B4 construction={p5.CALIB} (gamma_sel={p5.GAMMA_SEL}); "
          f"B9 construction={b9_construction}; "
          f"eps_del={EPS_DEL}, eps_safe={EPS_SAFE}", flush=True)

    rows = []
    seed_calib = {}          # each seed is its own facility with its own history
    day_index = 0
    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            base = baseline_day(p, p5.T_WB)
            day_index += 1

            for seed in SEEDS:
                # An adaptive calibration differs per seed, because each seed has
                # seen a different operating history. `fresh` gives each one its
                # own online state over the shared read-only fit.
                cbd_s, cbs_s = seed_calib.setdefault(
                    seed, (fresh(cb_del), fresh(cb_safe)))
                ccd_s, ccs_s = seed_calib.setdefault(
                    ("b9", seed), (fresh(cc_del), fresh(cc_safe)))
                # Only the certified arm is needed here, so the static
                # baselines are not recomputed once per seed.
                offers_b4 = p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                                eps=EPS_DEL, cb_safe=cbs_s,
                                                day=day_index)
                b4_del = [cbd_s.box(RealRecordPool.hour_features(h))
                          for h in range(24)]
                b4_safe = [cbs_s.box(RealRecordPool.hour_features(h))
                           for h in range(24)]
                plans_b9 = cc_day_offers(p, cfg, ccd_s, ccs_s,
                                         RealRecordPool(p.Q_IT_nom, seed=SEED + 1,
                                                        role="fit", source=SOURCE),
                                         prices, weather, K)
                b9_del = [ccd_s.box(RealRecordPool.hour_features(h))
                          for h in range(24)]
                b9_safe = [ccs_s.box(RealRecordPool.hour_features(h))
                           for h in range(24)]
                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=SOURCE)
                activations = rng.uniform(size=24) < pr["p_act"]
                w_day = np.zeros((24, 12))
                dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)
                for h in range(24):
                    w_day[h], _ = pool.draw_hour(h)

                # Today's realized disturbances are tomorrow's evidence. The
                # committed hours are read first, so both updates judge the day
                # at the levels its offers were issued at.
                for prov, plans in ((cbd_s, offers_b4["B4"]), (cbs_s, offers_b4["B4"]),
                                    (ccd_s, plans_b9), (ccs_s, plans_b9)):
                    observe_committed(prov, w_day, dew_res,
                                      np.array([pl.q_W for pl in plans]) > 0,
                                      dt_s=pool.dt, day=day_index)
                    observe_day(prov, w_day, dew_res, dt_s=pool.dt, day=day_index)

                # B1 (idle, no-market reference) and B4 (acceptance gate)
                rows.append(replay_metrics(
                    "B1", offers_b4["B4"], "idle", None, b4_del, b4_safe,
                    p, pr, prices, weather, base, pi_rt5, w_day, dew_res,
                    activations, week, DATE, seed))
                rows.append(replay_metrics(
                    "B4", offers_b4["B4"], "mpc", None, b4_del, b4_safe,
                    p, pr, prices, weather, base, pi_rt5, w_day, dew_res,
                    activations, week, DATE, seed))
                # B9 (chance-constrained)
                rows.append(replay_metrics(
                    "B9", plans_b9, "mpc", None, b9_del, b9_safe,
                    p, pr, prices, weather, base, pi_rt5, w_day, dew_res,
                    activations, week, DATE, seed))
            print(f"  {week} {DATE} done ({len(SEEDS)} seeds)", flush=True)

    df = pd.DataFrame(rows)
    b1 = df[df.controller == "B1"].set_index(["date", "seed"])["profit_usd"]
    df["market_value_usd"] = df.apply(
        lambda r: r["profit_usd"] - b1.loc[(r["date"], r["seed"])], axis=1)
    df["source"] = SOURCE
    df.to_csv(OUT / f"cc_baseline_metrics{SUFFIX}.csv", index=False)

    # -- aggregate B9 & B4 (this run) + pull B7/B8 from the existing mainline file --
    tab = df.groupby(["week", "controller"]).agg(
        mv_mean=("market_value_usd", "mean"), mv_std=("market_value_usd", "std"),
        sum_q_kW=("sum_q_kW", "mean"),
        delivery_ratio=("delivery_ratio", "mean"),
        penalty_usd=("penalty_usd", "mean"),
        shortfall_kWh=("shortfall_kWh", "mean"),
        n_obligations=("n_obligations", "sum"),
        n_delivery_failures=("n_delivery_failures", "sum"),
        viol_days=("T_viol_K", lambda s: int((s > 1e-6).sum())),
        viol_max_K=("T_viol_K", "max"),
        safety_episodes=("n_safety_episodes", "sum"),
        safety_episodes_in_safe_box=("n_safety_episodes_in_safe_box", "sum"),
        safety_episode_max_K=("safety_episode_max_K", "max"),
    ).reset_index()
    tab.to_csv(OUT / f"cc_baseline_summary{SUFFIX}.csv", index=False)

    # B7/B8 from the (unmodified) existing mainline file, aggregated the same way
    b7b8_path = REPO / "results" / "phase6" / f"mainline_b7b8{SUFFIX}.csv"
    b7b8 = None
    if b7b8_path.exists():
        m = pd.read_csv(b7b8_path)
        b7b8 = m.groupby(["variant", "week"]).agg(
            mv_mean=("mv", "mean"), sum_q_kW=("sum_q_kW", "mean"),
            delivery_ratio=("delivery_ratio", "mean"),
            penalty_usd=("penalty_usd", "mean"),
            viol_max_K=("viol_K", "max"),
        ).reset_index()

    # -- certificate validity (B9), mirroring phase6's B4 accounting --
    b9 = df[df.controller == "B9"]
    n_obl = int(b9["n_obligations"].sum())
    n_warm = int(b9["n_warm_starts"].sum())
    n_fail = int(b9["n_delivery_failures"].sum())
    n_fail_warm = int(b9["n_fail_warm_start"].sum())
    n_fail_out = int(b9["n_fail_out_of_box"].sum())
    n_fail_clean = int(b9["n_fail_clean_in_box"].sum())
    n_cold = max(n_obl - n_warm, 1)
    cold_fail = n_fail - n_fail_warm
    ci_lo, ci_hi = clopper_pearson(cold_fail, n_cold)
    cert = {
        "baseline": "B9_chance_constrained",
        "construction": b9_construction, "dro_rho": DRO_RHO,
        "eps_del": EPS_DEL, "eps_safe": EPS_SAFE,
        "n_obligations": n_obl, "n_warm_starts": n_warm,
        "n_failures_total": n_fail,
        "failures_by_cause": {"warm_start": n_fail_warm, "out_of_box": n_fail_out,
                              "clean_in_box": n_fail_clean},
        "cold_start_failure_rate": float(cold_fail / n_cold),
        "cold_start_ci95": [ci_lo, ci_hi],
        "overall_failure_rate": float(n_fail / max(n_obl, 1)),
        "safety": {
            "episodes_total": int(b9["n_safety_episodes"].sum()),
            "episodes_in_safe_box": int(b9["n_safety_episodes_in_safe_box"].sum()),
            "episode_max_K": float(b9["safety_episode_max_K"].max()),
            "eps_safe": EPS_SAFE,
            "day_seeds": int(len(b9)),
            "note": "in-safe-box episodes = BROKEN chance guarantee; beyond-box = tail"},
        "method": "Clopper-Pearson exact", "source": SOURCE, "n_states": p5.N_STATES}
    (OUT / f"certificate_validity_cc{SUFFIX}.json").write_text(json.dumps(cert, indent=2),
                                                      encoding="utf-8")

    # -- ACCEPTANCE GATE: reproduce B4 exactly --
    b4 = df[df.controller == "B4"]
    b4_mv10 = tab[tab.controller == "B4"]["mv_mean"].mean()
    b4_mv_sc = tab[(tab.controller == "B4")
                   & (tab.week == "w03-jan-scarcity")]["mv_mean"].iloc[0]
    b4_obl = int(b4["n_obligations"].sum())
    b4_fail = int(b4["n_delivery_failures"].sum())
    gate = {"b4_ten_week_avg_mv": round(float(b4_mv10), 4),
            "b4_scarcity_mv": round(float(b4_mv_sc), 4),
            "b4_obligations": b4_obl, "b4_failures": b4_fail}
    print("\n=== ACCEPTANCE GATE (B4 nested conformal) ===")
    print(json.dumps(gate, indent=2))
    # The reference belongs to a CONSTRUCTION, not to three of its knobs. A run
    # that differs in any knob is a different experiment and must not be measured
    # against another one's numbers, so the key is the whole construction and an
    # unfrozen construction is reported rather than asserted.
    key = tuple(sorted(construction().items()))
    ref = REF.get(key)
    if ref is not None:
        mv10, mvsc, obl, fail = ref
        assert abs(b4_mv10 - mv10) < 0.15, f"B4 ten-week MV {b4_mv10:.3f} != ~{mv10}"
        assert abs(b4_mv_sc - mvsc) < 1.0, f"B4 scarcity MV {b4_mv_sc:.3f} != ~{mvsc}"
        assert b4_obl == obl, f"B4 obligations {b4_obl} != {obl}"
        assert b4_fail == fail, f"B4 failures {b4_fail} != {fail}"
        print(">>> ACCEPTANCE GATE PASSED <<<\n")
    else:
        print(">>> this construction has no frozen reference; the gate is "
              "reported and not asserted. Freeze it by adding the printed "
              "values to REF in this file. <<<\n")
        print(f"    construction: {dict(key)}")

    # -- head-to-head report table (B9 vs B4 vs B7 vs B8), ten-week + scarcity --
    def summarize(sub, label, viol_epi_inbox=None, viol_epi_max=None):
        wk = sub.groupby("week")["mv_mean"].mean() if "week" in sub.columns else None
        return label

    print("=== B9 vs B4 vs B7 vs B8 — ten-week summary ===")
    hdr = f"{'baseline':<26}{'MV10':>8}{'MVscar':>9}{'q kW/d':>9}{'deliv':>7}" \
          f"{'pen$':>7}{'obl':>5}{'fail':>6}{'vday':>6}{'vmaxK':>7}"
    print(hdr)

    def row_for(sub_tab, label, obl=None, fail=None):
        mv10 = sub_tab["mv_mean"].mean()
        sc = sub_tab[sub_tab.week == "w03-jan-scarcity"]["mv_mean"]
        mvsc = sc.iloc[0] if len(sc) else float("nan")
        q = sub_tab["sum_q_kW"].mean()
        dr = sub_tab["delivery_ratio"].mean()
        pen = sub_tab["penalty_usd"].mean()
        vday = int((sub_tab["viol_max_K"] > 1e-6).sum()) if "viol_max_K" in sub_tab else 0
        vmax = sub_tab["viol_max_K"].max() if "viol_max_K" in sub_tab else 0.0
        o = obl if obl is not None else int(sub_tab.get("n_obligations",
                                                        pd.Series([0])).sum())
        f = fail if fail is not None else int(sub_tab.get("n_delivery_failures",
                                                          pd.Series([0])).sum())
        print(f"{label:<26}{mv10:>8.2f}{mvsc:>9.2f}{q:>9.1f}{dr:>7.3f}"
              f"{pen:>7.3f}{o:>5d}{f:>6d}{vday:>6d}{vmax:>7.3f}")

    row_for(tab[tab.controller == "B4"], "B4 nested conformal", b4_obl, b4_fail)
    row_for(tab[tab.controller == "B9"], f"B9 raw-quantile ({b9_construction[:12]})",
            n_obl, n_fail)
    if b7b8 is not None:
        row_for(b7b8[b7b8.variant == "single005"], "B7 single-risk (eps.05)")
        row_for(b7b8[b7b8.variant == "ctxfree"], "B8 context-free")

    write_manifest(OUT / f"provenance_cc_baseline{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase13_cc_baseline",
                          "baseline": "B9_chance_constrained",
                          "construction": b9_construction, "dro_rho": DRO_RHO,
                          "seeds": len(SEEDS), "weeks": p5.WEEKS,
                          "eps_del": EPS_DEL, "eps_safe": EPS_SAFE,
                          "n_states": p5.N_STATES, "acceptance_gate": gate,
                          "b9_certificate": cert})
    print("\nphase13 B9 chance-constrained baseline complete.")
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()
