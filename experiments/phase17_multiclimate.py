"""Phase 17 — the certificate under four climates, with the market held fixed.

Reviewer #2 asked whether a result calibrated on one humid-subtropical site
carries to other climates. This experiment answers it as a controlled
experiment: the ERCOT prices, the workload trace, the product, the plant, and
both risk budgets are identical across arms, and the only thing that changes is
the thermodynamic environment the hall sits in.

    kiah  Houston      humid subtropical   the design site
    kden  Denver       semi-arid, cold and dry, and the least predictable dew point
    kmia  Miami        tropical, the wettest, and the most predictable dew point
    kphx  Phoenix      hot desert, dry with a large forecast spread

Two climate channels act on the envelope and they act in opposite directions.
The dew-point LEVEL sets the anti-condensation floor, which caps how cold the
supply may run and therefore how much heat the loop may bank. The dew-point
forecast RESIDUAL sets how much margin the conformal sets must hold back. The
four sites separate the two, because Miami is wet and predictable while Denver
is dry and unpredictable, so a single "hotter is worse" reading cannot explain
the outcome.

Each site is calibrated on its own forecast residuals, because a set built on
Houston's residuals states nothing about a Denver hour. Everything else is the
shared machinery of phase 6.

Outputs
-------
    multiclimate_metrics<suffix>.csv    per site x week x day x seed
    multiclimate_summary<suffix>.csv    per site, ten-week and scarcity-week
    provenance_phase17<suffix>.json
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.residuals import RealRecordPool
from encore.market.baseline import baseline_day
from encore.market.dayrun import run_day
from encore.market.portfolio import load_market_config
from encore.market.settlement import settle_day
from encore.plant.params import load_params
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest
from encore.utils.stats import stable_seed

OUT = REPO / "results" / "phase17"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
SEEDS = tuple(range(5))
SITES = ("kiah", "kden", "kmia", "kphx")
LABEL = {"kiah": "Houston (humid subtropical)",
         "kden": "Denver (semi-arid)",
         "kmia": "Miami (tropical)",
         "kphx": "Phoenix (hot desert)"}


def run_site(site, p, cfg, K):
    """One climate, replayed over the ten weeks with the ERCOT prices unchanged."""
    pr = cfg["product"]
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE,
                              site=site)
    feats, recs = pool_fit.features_records()
    cb, cb_safe = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                                   kind=p5.CALIB, k=80, k_cal=150,
                                   n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    # The site's calibrated dew bound, before any adaptation, averaged over the
    # hours of the day. This is the scalar the four sites order by, and averaging
    # rather than taking the widest stratum is what makes it a property of the
    # site's forecast error rather than of its single worst block. It is a
    # property of the fit records alone, so it is read here and not in the replay.
    dew_bound_safe_K = float(np.mean(
        [cb_safe.box(RealRecordPool.hour_features(h)).w_D for h in range(24)]))
    rows, seed_calib, day_index = [], {}, 0
    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)                     # ERCOT, unchanged
            weather = load_day_weather(DATE, site)             # the only channel that varies
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            base = baseline_day(p, p5.T_WB)
            day_index += 1
            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed, (fresh(cb), fresh(cb_safe)))
                offers = p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                             eps=p5.EPS, cb_safe=cbs_s, day=day_index)
                boxes = [cbd_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
                boxes_safe = [cbs_s.box(RealRecordPool.hour_features(h))
                              for h in range(24)]
                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=p5.SOURCE, site=site)
                activations = rng.uniform(size=24) < pr["p_act"]
                w_day = np.zeros((24, 12))
                dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)
                for h in range(24):
                    w_day[h], _ = pool.draw_hour(h)

                committed = np.array([pl.q_W for pl in offers["B4"]]) > 0
                for prov in (cbd_s, cbs_s):
                    observe_committed(prov, w_day, dew_res, committed,
                                      dt_s=pool.dt, day=day_index)
                    observe_day(prov, w_day, dew_res, dt_s=pool.dt, day=day_index)

                for name, ctl in (("B1", "idle"), ("B4", "mpc")):
                    run = run_day(p, offers["B4"], activations, w_day, dew_res, K,
                                  controller=ctl)
                    q = (np.zeros(24) if name == "B1"
                         else np.array([pl.q_W for pl in offers["B4"]]))
                    r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
                    led = settle_day(q, r, prices["pi_cap_hourly"], run["P_cool_W"],
                                     base["P_base_W"], pi_rt5, run["T_j"],
                                     gamma_mult=pr["gamma_mult"],
                                     c_deg_per_Kh=pr["c_deg_per_Kh"],
                                     T_thr=pr["T_thr_C"])
                    req = r * q * 3600.0
                    act = req > 0
                    n_warm = n_out = n_clean = 0
                    n_epi = n_epi_inbox = 0
                    epi_max = 0.0
                    if name == "B4":
                        for h in np.where(act & (led["shortfall_J"] > 1e-6))[0]:
                            in_box = boxes[h].contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                            if h in run["infeasible_hours"]:
                                n_warm += 1
                            elif not in_box:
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
                                bs = boxes_safe[h]
                                bounded = np.isfinite([bs.w_Q_hi, bs.E_hi,
                                                       bs.w_D_hi]).all()
                                in_safe = bounded and bs.contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                                if (in_safe and act[h]
                                        and h not in run["infeasible_hours"]):
                                    n_epi_inbox += 1
                    rows.append({
                        "site": site, "week": week, "date": DATE, "seed": seed,
                        "controller": name,
                        "dew_bound_safe_K": dew_bound_safe_K,
                        "sum_q_kW": float(q.sum() / 1e3),
                        "profit_usd": led["profit_usd"],
                        "revenue_usd": led["revenue_usd"],
                        "penalty_usd": led["penalty_usd"],
                        "shortfall_kWh": led["shortfall_kWh_total"],
                        "delivery_ratio": (float(1.0 - led["shortfall_J"].sum()
                                                 / req.sum()) if req.sum() > 0
                                           else np.nan),
                        "n_obligations": int(act.sum()),
                        "n_delivery_failures": int((led["shortfall_J"][act]
                                                    > 1e-6).sum()),
                        "n_fail_warm_start": n_warm,
                        "n_fail_out_of_box": n_out,
                        "n_fail_clean_in_box": n_clean,
                        "n_safety_episodes": n_epi,
                        "n_safety_episodes_in_safe_box": n_epi_inbox,
                        "safety_episode_max_K": epi_max,
                        "T_viol_K": float(max(0.0, run["T_j"].max() - p.T_max)),
                        "T_dew_mean_C": float(np.mean(weather["T_dew_hourly"])),
                        "T_amb_mean_C": float(np.mean(weather["T_amb_hourly"])),
                        "dew_resid_std_K": float(np.std(dew_res)),
                    })
            print(f"  [{site}] {week} {DATE} done", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    print(f"multi-climate replay: calib={p5.CALIB}, gamma_sel={p5.GAMMA_SEL}, "
          f"{len(SEEDS)} seeds x {len(p5.WEEKS)} weeks x {len(SITES)} sites",
          flush=True)

    rows = []
    for site in SITES:
        rows += run_site(site, p, cfg, K)
    df = pd.DataFrame(rows)
    b1 = df[df.controller == "B1"].set_index(["site", "date", "seed"])["profit_usd"]
    df["market_value_usd"] = df.apply(
        lambda r: r["profit_usd"] - b1.loc[(r["site"], r["date"], r["seed"])], axis=1)
    df.to_csv(OUT / f"multiclimate_metrics{SUFFIX}.csv", index=False)

    b4 = df[df.controller == "B4"]
    out = []
    for site in SITES:
        s = b4[b4.site == site]
        sc = s[s.week == "w03-jan-scarcity"]
        obl, fail = int(s.n_obligations.sum()), int(s.n_delivery_failures.sum())
        out.append({
            "site": site, "label": LABEL[site],
            "T_dew_mean_C": round(float(s.T_dew_mean_C.mean()), 2),
            "dew_resid_std_K": round(float(s.dew_resid_std_K.mean()), 3),
            "dew_bound_safe_K": round(float(s.dew_bound_safe_K.iat[0]), 2),
            "mv_tenweek": round(float(s.market_value_usd.mean()), 3),
            "mv_scarcity": round(float(sc.market_value_usd.mean()), 2),
            "committed_kW_day": round(float(s.sum_q_kW.mean()), 2),
            "delivery_ratio": round(float(s.delivery_ratio.mean()), 4),
            "n_obligations": obl, "n_failures": fail,
            "fail_rate": round(fail / obl, 4) if obl else np.nan,
            "fail_warm_start": int(s.n_fail_warm_start.sum()),
            "fail_out_of_box": int(s.n_fail_out_of_box.sum()),
            "fail_clean_in_box": int(s.n_fail_clean_in_box.sum()),
            "safety_episodes": int(s.n_safety_episodes.sum()),
            "episodes_in_safe_box": int(s.n_safety_episodes_in_safe_box.sum()),
            "episode_max_K": round(float(s.safety_episode_max_K.max()), 3),
        })
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / f"multiclimate_summary{SUFFIX}.csv", index=False)
    print()
    print(summ.to_string(index=False))

    write_manifest(OUT / f"provenance_phase17{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase17_multiclimate",
                          "sites": list(SITES), "seeds": len(SEEDS),
                          "weeks": list(p5.WEEKS),
                          "calib": p5.CALIB, "gamma_sel": p5.GAMMA_SEL,
                          "eps_del": p5.EPS, "eps_safe": p5.EPS_SAFE,
                          "market": "ERCOT 2024, identical across sites"})
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
