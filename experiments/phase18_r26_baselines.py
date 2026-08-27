"""Phase 18 — head-to-head against distributionally robust and stochastic bidding.

Reviewer #2 asked for the certified offer to be compared against the two families
the flexibility-bidding literature actually uses. This experiment runs all three on
one replay, so the arms share the plant, the product, the ERCOT prices, the workload
trace, the activation draws, the tube gain, and the fallback controller.

    B4   certified nested split-conformal sets, the paper's participant
    B9   the same sets with the finite-sample step removed, so the budget face is
         the plain empirical quantile of the same stratum at the same level
    B10  type-1 Wasserstein DRO budget, radius selected on the fit half
    B11  two-stage stochastic bid, sample average approximation with exact recourse

The four differ only in how the day-ahead depth is chosen. B4 asks for a set that
covers the hour at a stated level and offers what that set certifies. B9 keeps the
stratification and the online level and drops only the finite-sample correction,
so it isolates what that correction is worth. B10 asks for a set that is robust
over a Wasserstein ball around the empirical distribution. B11 skips the set and
optimizes the expected settlement directly against sampled recourse. Reporting
them on one replay separates what each construction buys.

Outputs
-------
    r26_metrics<suffix>.csv     per arm x week x day x seed
    r26_summary<suffix>.csv     per arm, ten-week and scarcity-week
    provenance_phase18<suffix>.json
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.price_forecast import offering_prices
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.residuals import RealRecordPool
from encore.market.baseline import baseline_day
from encore.market.bilevel_baseline import stochastic_offers
from encore.market.dayrun import run_day
from encore.market.dro_baseline import WassersteinDROBoxes
from encore.market.offering import make_offers
from encore.market.portfolio import load_market_config
from encore.market.settlement import settle_day
from encore.plant.params import load_params
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest
from encore.utils.stats import clopper_pearson, stable_seed

OUT = REPO / "results" / "phase18"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else "")
          # The seed count goes in the name, so a quick five-seed pass cannot
          # quietly overwrite the run the paper reports.
          + ("" if os.environ.get("ENCORE_R26_SEEDS", "5") == "5"
             else f"_s{os.environ['ENCORE_R26_SEEDS']}"))
SEED = 20260610
# The head-to-head compares realized safety, and the certified arm differs from
# the raw-quantile arm by a single order statistic at this calibration size, so
# the comparison needs seeds. Overridable to keep a quick pass available.
SEEDS = tuple(range(int(os.environ.get("ENCORE_R26_SEEDS", "5"))))
N_SCEN = 20
LABEL = {"B4": "ENCORE (certified)",
         "B9": "Raw quantile (no finite-sample step)",
         "B10": "Wasserstein DRO",
         "B11": "Two-stage stochastic"}


def contexts_for(prices, weather, rtm_h):
    """Offering contexts for every arm, at the information the deadline allows.

    `rtm_h` stays in the signature because callers pass it, but the decision
    prices come from the forecast; the realized arrays settle the day inside
    `metrics`. All four offer rules read the same contexts, so the comparison is
    between the rules and not between what each was allowed to know.
    """
    fc = offering_prices(prices["date"], prices, mode=p5.PRICE_MODE)
    cap, rt = fc["pi_cap_hourly"], fc["rtm_hourly"]
    return [{"T_dew_fc": float(p5.hall_dew(weather["T_dew_fc_hourly"][h])),
             "T_wb": p5.T_WB,
             "pi_cap": float(cap[h]),
             "pi_rt_event": float(rt[h]),
             "pi_rt_recovery": float(rt[(h + 1) % 24])} for h in range(24)]


def metrics(name, plans, ctl, boxes, boxes_safe, p, pr, prices, weather, base,
            pi_rt5, w_day, dew_res, activations, week, DATE, seed):
    """One arm's day, scored exactly as phase 6 scores the certified participant."""
    run = run_day(p, plans, activations, w_day, dew_res, K_GLOBAL, controller=ctl)
    q = np.zeros(24) if ctl == "idle" else np.array([pl.q_W for pl in plans])
    r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
    led = settle_day(q, r, prices["pi_cap_hourly"], run["P_cool_W"],
                     base["P_base_W"], pi_rt5, run["T_j"],
                     gamma_mult=pr["gamma_mult"],
                     c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"])
    req = r * q * 3600.0
    act = req > 0
    n_warm = n_out = n_clean = 0
    n_epi = n_epi_inbox = 0
    epi_max = 0.0
    if ctl != "idle":
        # Attribution against a budget set is only meaningful for an arm that
        # states one. B11 offers no set, so its failures and episodes are counted
        # but not attributed, which is the honest reading of what it claims.
        for h in np.where(act & (led["shortfall_J"] > 1e-6))[0]:
            if h in run["infeasible_hours"]:
                n_warm += 1
            elif boxes is None:
                n_out += 1
            elif not boxes[h].contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl)):
                n_out += 1
            else:
                n_clean += 1
        tv = np.asarray(run["T_viol_hourly"], dtype=float)
        for h in range(24):
            if tv[h] > 1e-6 and (h == 0 or tv[h - 1] <= 1e-6):
                n_epi += 1
                end = next((k for k in range(1, 25 - h)
                            if h + k > 23 or tv[h + k] <= 1e-6), 1)
                epi_max = max(epi_max, float(tv[h:h + end].max()))
                if boxes_safe is None:
                    continue
                bs = boxes_safe[h]
                bounded = np.isfinite([bs.w_Q_hi, bs.E_hi, bs.w_D_hi]).all()
                in_safe = bounded and bs.contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                if in_safe and act[h] and h not in run["infeasible_hours"]:
                    n_epi_inbox += 1
    return {"week": week, "date": DATE, "seed": seed, "controller": name,
            "sum_q_kW": float(q.sum() / 1e3),
            "profit_usd": led["profit_usd"],
            "revenue_usd": led["revenue_usd"],
            "penalty_usd": led["penalty_usd"],
            "shortfall_kWh": led["shortfall_kWh_total"],
            "delivery_ratio": (float(1.0 - led["shortfall_J"].sum() / req.sum())
                               if req.sum() > 0 else np.nan),
            "n_obligations": int(act.sum()),
            "n_delivery_failures": int((led["shortfall_J"][act] > 1e-6).sum()),
            "n_fail_warm_start": n_warm,
            "n_fail_out_of_box": n_out,
            "n_fail_clean_in_box": n_clean,
            "n_warm_starts": run["infeasible_starts"],
            "n_safety_episodes": n_epi,
            "n_safety_episodes_in_safe_box": n_epi_inbox,
            "safety_episode_max_K": epi_max,
            "T_viol_K": float(max(0.0, run["T_j"].max() - p.T_max))}


K_GLOBAL = None


def main():
    global K_GLOBAL
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    pr = cfg["product"]
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    K_GLOBAL = K

    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE)
    feats, recs = pool_fit.features_records()
    cb, cb_safe = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                                   kind=p5.CALIB, k=80, k_cal=150,
                                   n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    # B9 is the same construction as B4 with the conformal order statistic
    # replaced by the plain empirical quantile of the same calibration half.
    raw, raw_safe = make_calibrators(feats, recs, eps_del=p5.EPS,
                                     eps_safe=p5.EPS_SAFE, kind="aci_raw",
                                     k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                                     gamma_sel=p5.GAMMA_SEL)
    dro_del = WassersteinDROBoxes(feats, recs, eps=p5.EPS, k=80, k_cal=150)
    dro_safe = WassersteinDROBoxes(feats, recs, eps=p5.EPS_SAFE, k=80, k_cal=150)
    print(f"B4 calib={p5.CALIB} (gamma_sel={p5.GAMMA_SEL}); "
          f"B10 delivery {dro_del.construction}, safety {dro_safe.construction}; "
          f"B11 SAA with {N_SCEN} scenarios", flush=True)

    rows, seed_calib, day_index = [], {}, 0
    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            rtm_h = prices["rtm_15min"].reshape(24, 4).mean(axis=1)
            base = baseline_day(p, p5.T_WB)
            ctx = contexts_for(prices, weather, rtm_h)
            day_index += 1

            # B10 and B11 hold no online state, so their offers are made once a day.
            b10_del = [dro_del.box(RealRecordPool.hour_features(h)) for h in range(24)]
            b10_safe = [dro_safe.box(RealRecordPool.hour_features(h)) for h in range(24)]
            plans_b10 = make_offers(p, ctx, "certified", boxes=b10_del, K=K,
                                    d_min=pr["d_min"], p_act=pr["p_act"],
                                    c_deg_per_Kh=pr["c_deg_per_Kh"],
                                    T_thr=pr["T_thr_C"], n_states=p5.N_STATES,
                                    eps=p5.EPS, gamma_mult=pr["gamma_mult"],
                                    boxes_safe=b10_safe)
            plans_b11 = stochastic_offers(
                p, ctx, RealRecordPool(p.Q_IT_nom, seed=SEED + 1, role="fit",
                                       source=p5.SOURCE),
                K, d_min=pr["d_min"], p_act=pr["p_act"],
                c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"],
                n_states=p5.N_STATES, gamma_mult=pr["gamma_mult"],
                n_scen=N_SCEN, seed=day_index)

            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed, (fresh(cb), fresh(cb_safe)))
                rwd_s, rws_s = seed_calib.setdefault(("b9", seed),
                                                     (fresh(raw), fresh(raw_safe)))
                plans_b4 = p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                               eps=p5.EPS, cb_safe=cbs_s,
                                               day=day_index)["B4"]
                b4_del = [cbd_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
                b4_safe = [cbs_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
                plans_b9 = p5.offers_certified(p, cfg, rwd_s, prices, weather, K,
                                               eps=p5.EPS, cb_safe=rws_s,
                                               day=day_index)["B4"]
                b9_del = [rwd_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
                b9_safe = [rws_s.box(RealRecordPool.hour_features(h)) for h in range(24)]

                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=p5.SOURCE)
                activations = rng.uniform(size=24) < pr["p_act"]
                w_day = np.zeros((24, 12))
                dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)
                for h in range(24):
                    w_day[h], _ = pool.draw_hour(h)

                for provs, plans in (((cbd_s, cbs_s), plans_b4),
                                     ((rwd_s, rws_s), plans_b9)):
                    committed = np.array([pl.q_W for pl in plans]) > 0
                    for prov in provs:
                        observe_committed(prov, w_day, dew_res, committed,
                                          dt_s=pool.dt, day=day_index)
                        observe_day(prov, w_day, dew_res, dt_s=pool.dt,
                                    day=day_index)

                args = (p, pr, prices, weather, base, pi_rt5, w_day, dew_res,
                        activations, week, DATE, seed)
                rows.append(metrics("B1", plans_b4, "idle", None, None, *args))
                rows.append(metrics("B4", plans_b4, "mpc", b4_del, b4_safe, *args))
                rows.append(metrics("B9", plans_b9, "mpc", b9_del, b9_safe, *args))
                rows.append(metrics("B10", plans_b10, "mpc", b10_del, b10_safe, *args))
                rows.append(metrics("B11", plans_b11, "mpc", None, None, *args))
            print(f"  {week} {DATE} done ({len(SEEDS)} seeds)", flush=True)

    df = pd.DataFrame(rows)
    b1 = df[df.controller == "B1"].set_index(["date", "seed"])["profit_usd"]
    df["market_value_usd"] = df.apply(
        lambda r: r["profit_usd"] - b1.loc[(r["date"], r["seed"])], axis=1)
    df.to_csv(OUT / f"r26_metrics{SUFFIX}.csv", index=False)

    out = []
    for name in ("B4", "B9", "B10", "B11"):
        s = df[df.controller == name]
        sc = s[s.week == "w03-jan-scarcity"]
        obl, fail = int(s.n_obligations.sum()), int(s.n_delivery_failures.sum())
        lo, hi = clopper_pearson(fail, obl) if obl else (np.nan, np.nan)
        out.append({
            "arm": name, "label": LABEL[name],
            "mv_tenweek": round(float(s.market_value_usd.mean()), 3),
            "mv_scarcity": round(float(sc.market_value_usd.mean()), 2),
            "committed_kW_day": round(float(s.sum_q_kW.mean()), 2),
            "delivery_ratio": round(float(s.delivery_ratio.mean()), 4),
            "shortfall_kWh_day": round(float(s.shortfall_kWh.mean()), 3),
            "n_obligations": obl, "n_failures": fail,
            "fail_rate": round(fail / obl, 4) if obl else np.nan,
            "fail_rate_ci": f"[{lo:.3f}, {hi:.3f}]" if obl else "",
            "fail_warm_start": int(s.n_fail_warm_start.sum()),
            "fail_out_of_box": int(s.n_fail_out_of_box.sum()),
            # B11 states no budget set, so "inside the set" has no referent for it.
            # Reporting a zero there would read as a certificate that holds.
            "fail_clean_in_box": (int(s.n_fail_clean_in_box.sum())
                                  if name != "B11" else "n/a"),
            "safety_episodes": int(s.n_safety_episodes.sum()),
            "episodes_in_safe_box": (int(s.n_safety_episodes_in_safe_box.sum())
                                     if name != "B11" else "n/a"),
            "episode_max_K": round(float(s.safety_episode_max_K.max()), 3),
            "viol_day_seeds": int((s.T_viol_K > 1e-6).sum()),
            "viol_max_K": round(float(s.T_viol_K.max()), 3)})
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / f"r26_summary{SUFFIX}.csv", index=False)
    print()
    print(summ.to_string(index=False))

    write_manifest(OUT / f"provenance_phase18{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase18_r26_baselines",
                          "arms": list(LABEL), "seeds": len(SEEDS),
                          "b9_construction": "aci_raw",
                          "weeks": list(p5.WEEKS), "n_scen": N_SCEN,
                          "dro_rho_delivery": dro_del.rho,
                          "dro_rho_safety": dro_safe.rho,
                          "calib": p5.CALIB, "gamma_sel": p5.GAMMA_SEL,
                          "eps_del": p5.EPS, "eps_safe": p5.EPS_SAFE})
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
