"""Phase 19 — cyclic fatigue, equipment cycling, and a multi-year accounting.

Reviewer #2 asked what participation does to hardware life once the swing itself is
priced, not only the time spent hot, and asked to see the result over years rather
than over a replay week. This experiment scores every arm of the replay on three
lifetime channels and then carries them to a ten-year horizon under the same
scarcity mix the revenue scenarios use.

    fatigue     rainflow + Miner on the junction trace, Norris-Landzberg life law
    cycling     chiller and pump starts, read from the cooling-power trace
    exceedance  the linear hotspot proxy the settlement already prices

The arms are the non-participating plant (B1), the certified participant (B4), and
the deterministic envelope (B2), so the question "what does selling flexibility cost
the hardware" is answered against both a floor and a ceiling.

The comparison is a ratio against Idle, because the Coffin-Manson pre-factor and the
absolute cost per start are site quantities. Ratios cancel both, and the cost per
start is swept rather than asserted.

Outputs
-------
    lifetime_daily<suffix>.csv     per arm x week x day x seed
    lifetime_summary<suffix>.csv   per arm, with the multi-year roll-up
    lifetime_scenarios<suffix>.csv the scarcity-mix scenarios, ten-year horizon
    provenance_phase19<suffix>.json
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
from encore.plant.fatigue import equipment_starts, fatigue_damage, lifetime_summary
from encore.plant.params import load_params
from encore.tighten.provider import (fresh, make_calibrators, observe_committed,
                                     observe_day)
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest
from encore.utils.stats import stable_seed

OUT = REPO / "results" / "phase19"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
SEEDS = tuple(range(5))
YEARS = 10.0
# Cost per equipment start, swept because it is a site quantity rather than a
# property of the method. The middle value is the order of magnitude quoted for
# centrifugal-chiller start maintenance in operations practice.
COST_PER_START = (1.0, 5.0, 25.0)
# Scarcity weeks per year, matching the revenue scenarios of the results section.
SCARCITY_WEEKS = (0, 1, 3, 5)
LABEL = {"B1": "Idle (no participation)",
         "B2": "Deterministic envelope",
         "B4": "ENCORE (certified)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    pr = cfg["product"]
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)

    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE)
    feats, recs = pool_fit.features_records()
    cb, cb_safe = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                                   kind=p5.CALIB, k=80, k_cal=150,
                                   n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    print(f"lifetime replay: calib={p5.CALIB}, gamma_sel={p5.GAMMA_SEL}, "
          f"{len(SEEDS)} seeds x {len(p5.WEEKS)} weeks", flush=True)

    rows, seed_calib, day_index = [], {}, 0
    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            base = baseline_day(p, p5.T_WB)
            day_index += 1
            offers_st = p5.offers_static(
                p, cfg, RealRecordPool(p.Q_IT_nom, seed=SEED + 1, role="fit",
                                       source=p5.SOURCE),
                prices, weather, K, eps=p5.EPS)
            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed, (fresh(cb), fresh(cb_safe)))
                offers = dict(offers_st)
                offers.update(p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                                  eps=p5.EPS, cb_safe=cbs_s,
                                                  day=day_index))
                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=p5.SOURCE)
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

                for name, plans, ctl in (("B1", offers["B4"], "idle"),
                                         ("B2", offers["B2"], "mpc"),
                                         ("B4", offers["B4"], "mpc")):
                    run = run_day(p, plans, activations, w_day, dew_res, K,
                                  controller=ctl)
                    q = (np.zeros(24) if name == "B1"
                         else np.array([pl.q_W for pl in plans]))
                    r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
                    led = settle_day(q, r, prices["pi_cap_hourly"], run["P_cool_W"],
                                     base["P_base_W"], pi_rt5, run["T_j"],
                                     gamma_mult=pr["gamma_mult"],
                                     c_deg_per_Kh=pr["c_deg_per_Kh"],
                                     T_thr=pr["T_thr_C"])
                    fat = fatigue_damage(run["T_j"])
                    rows.append({
                        "week": week, "date": DATE, "seed": seed, "controller": name,
                        "profit_usd": led["profit_usd"],
                        "degradation_usd": led["degradation_usd"],
                        "sum_q_kW": float(q.sum() / 1e3),
                        "damage": fat["damage"], "n_cycles": fat["n_cycles"],
                        "dT_max_K": fat["dT_max_K"], "dT_p95_K": fat["dT_p95_K"],
                        # Referenced to the shared baseline draw, so the arms are counted
                        # against the same number of watts.
                        "starts": equipment_starts(
                            run["P_cool_W"],
                            P_ref_W=float(np.mean(base["P_base_W"]))),
                        "T_j_max_C": float(run["T_j"].max()),
                    })
            print(f"  {week} {DATE} done ({len(SEEDS)} seeds)", flush=True)

    df = pd.DataFrame(rows)
    b1 = df[df.controller == "B1"].set_index(["date", "seed"])["profit_usd"]
    df["market_value_usd"] = df.apply(
        lambda r: r["profit_usd"] - b1.loc[(r["date"], r["seed"])], axis=1)
    df.to_csv(OUT / f"lifetime_daily{SUFFIX}.csv", index=False)

    idle = df[df.controller == "B1"]
    d_idle = float(idle["damage"].mean())
    s_idle = float(idle["starts"].mean())
    out = []
    for name in ("B1", "B2", "B4"):
        s = df[df.controller == name]
        d_day = float(s["damage"].mean())
        st_day = float(s["starts"].mean())
        life = lifetime_summary(d_day, d_idle, years=YEARS)
        row = {"arm": name, "label": LABEL[name],
               "mv_usd_day": round(float(s.market_value_usd.mean()), 3),
               "damage_per_day": d_day,
               "damage_ratio_vs_idle": round(life["damage_ratio"], 4),
               "life_fraction_delta_pct": round(100 * life["life_fraction_delta"], 2),
               "cycles_per_day": round(float(s.n_cycles.mean()), 1),
               "dT_p95_K": round(float(s.dT_p95_K.mean()), 3),
               "dT_max_K": round(float(s.dT_max_K.max()), 3),
               "starts_per_day": round(st_day, 2),
               "extra_starts_per_day": round(st_day - s_idle, 2),
               "T_j_max_C": round(float(s.T_j_max_C.max()), 2),
               "exceedance_usd_day": round(float(s.degradation_usd.mean()), 3)}
        for c in COST_PER_START:
            row[f"cycling_usd_day_at_{c:g}"] = round((st_day - s_idle) * c, 3)
        out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / f"lifetime_summary{SUFFIX}.csv", index=False)
    print()
    print(summ.to_string(index=False))

    # ---- multi-year scenarios: the ten-week mix has five scarcity weeks in it,
    # so a year with fewer of them mixes the scarcity week against the rest.
    b4 = df[df.controller == "B4"]
    sc = b4[b4.week == "w03-jan-scarcity"]
    non = b4[b4.week != "w03-jan-scarcity"]
    idle_sc = idle[idle.week == "w03-jan-scarcity"]
    idle_non = idle[idle.week != "w03-jan-scarcity"]
    scen = []
    for nw in SCARCITY_WEEKS:
        wsc = nw / 52.0
        dmg = wsc * float(sc.damage.mean()) + (1 - wsc) * float(non.damage.mean())
        dmg_i = (wsc * float(idle_sc.damage.mean())
                 + (1 - wsc) * float(idle_non.damage.mean()))
        mv = wsc * float(sc.market_value_usd.mean()) + \
            (1 - wsc) * float(non.market_value_usd.mean())
        life = lifetime_summary(dmg, dmg_i, years=YEARS)
        scen.append({"scarcity_weeks_per_year": nw,
                     "mv_usd_per_MW_yr": round(mv * 365.0, 1),
                     "damage_ratio_vs_idle": round(life["damage_ratio"], 4),
                     "life_fraction_delta_pct": round(
                         100 * life["life_fraction_delta"], 2),
                     "years": YEARS})
    sdf = pd.DataFrame(scen)
    sdf.to_csv(OUT / f"lifetime_scenarios{SUFFIX}.csv", index=False)
    print()
    print(sdf.to_string(index=False))

    write_manifest(OUT / f"provenance_phase19{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase19_lifetime", "years": YEARS,
                          "seeds": len(SEEDS), "weeks": list(p5.WEEKS),
                          "cost_per_start_swept": list(COST_PER_START),
                          "scarcity_weeks_per_year": list(SCARCITY_WEEKS),
                          "calib": p5.CALIB, "gamma_sel": p5.GAMMA_SEL})
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
