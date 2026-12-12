"""Phase 16 — the risk-budget frontier (Reviewer #2, comment 1).

The two miscoverage levels were fixed at 0.05 and 0.3 and defended by argument.
This sweeps them and reports what each pair actually buys, so the pair becomes a
point on a measured curve rather than an assignment.

The two levels do different jobs and the sweep separates them.

  eps_safe  sizes the set the hardware clause is conditional on. Lowering it
            widens that set, which tightens every row and shallows the offer
            everywhere. It is what controls how deep a beyond-domain excursion
            can go, which the offer backoff does not, because the value-maximizing
            depth is an interior point and capping the grid rarely moves it.

  eps_del   sizes the set the priced delivery clause is conditional on, and it
            trades certified depth against expected shortfall penalty.

Reported per point, over the ten held-out weeks:
  market value, committed depth, delivery ratio, obligations and failures with
  their attribution, safety episodes inside and outside the certified domain, and
  the deepest excursion.

Outputs to results/phase16/:
  risk_pareto{SUFFIX}.csv          one row per (eps_safe, eps_del)
  provenance_phase16{SUFFIX}.json

Usage:
  ENCORE_CALIB=aci ENCORE_EXACT_ROWS=1 ENCORE_GAMMA_SEL=0.2 \
      python experiments/phase16_risk_pareto.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import itertools
import os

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

OUT = REPO / "results" / "phase16"
SEED = 20260610
SEEDS = tuple(range(int(os.environ.get("ENCORE_PARETO_SEEDS", "5"))))
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else "")
          # The seed count belongs in the name. Without it a quick pass
          # overwrites a long one and the caption's seed count becomes a claim
          # about a file that no longer exists.
          + ("" if len(SEEDS) == 20 else f"_{len(SEEDS)}seed"))
SOURCE = "alibaba_jobaware"
SCALE = 1.0
EPS_SAFE_GRID = tuple(float(x) for x in
                      os.environ.get("ENCORE_EPS_SAFE_GRID", "0.01,0.05,0.10").split(","))
EPS_DEL_GRID = tuple(float(x) for x in
                     os.environ.get("ENCORE_EPS_DEL_GRID", "0.1,0.3,0.5").split(","))
# Revision E6 (APEN-D-26-20356 r1): a run restricted to part of the grid carries
# its grid in the name, so one process per grid point can run beside the others
# without overwriting their files. The default full grid keeps its name.
if os.environ.get("ENCORE_EPS_SAFE_GRID") or os.environ.get("ENCORE_EPS_DEL_GRID"):
    SUFFIX += ("_es" + "-".join(f"{x:g}" for x in EPS_SAFE_GRID)
               + "_ed" + "-".join(f"{x:g}" for x in EPS_DEL_GRID)).replace(".", "p")


def run_point(p, cfg, K, feats, recs, eps_safe: float, eps_del: float) -> dict:
    """One (eps_safe, eps_del) pair over the full held-out replay."""
    pr = cfg["product"]
    cb, cb_safe = make_calibrators(feats, recs, eps_del=eps_del, eps_safe=eps_safe,
                                   kind=p5.CALIB, k=80, k_cal=150,
                                   n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    adaptive = hasattr(cb, "update")
    seed_calib = {}
    day_index = 0
    mv, q_day, obl, fail = [], [], 0, 0
    fail_warm = fail_out = fail_clean = 0
    epi = epi_inbox = 0
    max_K = 0.0
    deliv_num = deliv_den = 0.0

    for week, start in p5.WEEKS.items():
        for DATE in p5.week_dates(start):
            prices = load_day_prices(DATE)
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            base = baseline_day(p, p5.T_WB)
            dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)
            day_index += 1
            static = (None if adaptive else
                      p5.offers_certified(p, cfg, cb, prices, weather, K,
                                          eps=eps_del, cb_safe=cb_safe,
                                          day=day_index))
            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed,
                                                     (fresh(cb), fresh(cb_safe)))
                offers = (static if static is not None else
                          p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                              eps=eps_del, cb_safe=cbs_s,
                                              day=day_index))
                plans = offers["B4"]
                q = np.array([pl.q_W for pl in plans])
                boxes = [cbd_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
                boxes_s = [cbs_s.box(RealRecordPool.hour_features(h)) for h in range(24)]

                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=SOURCE, scale=SCALE)
                activations = rng.uniform(size=24) < pr["p_act"]
                w_day = np.zeros((24, 12))
                for h in range(24):
                    w_day[h], _ = pool.draw_hour(h)
                observe_committed(cbd_s, w_day, dew_res, q > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_committed(cbs_s, w_day, dew_res, q > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_day(cbd_s, w_day, dew_res, dt_s=pool.dt, day=day_index)
                observe_day(cbs_s, w_day, dew_res, dt_s=pool.dt, day=day_index)

                profit = {}
                for name, ctl in (("B1", "idle"), ("B4", "mpc")):
                    run = run_day(p, plans, activations, w_day, dew_res, K,
                                  controller=ctl)
                    qq = np.zeros(24) if name == "B1" else q
                    r = activations.astype(float) * (pr["d_min"] / 60.0) * (qq > 0)
                    led = settle_day(qq, r, prices["pi_cap_hourly"], run["P_cool_W"],
                                     base["P_base_W"], pi_rt5, run["T_j"],
                                     gamma_mult=pr["gamma_mult"],
                                     c_deg_per_Kh=pr["c_deg_per_Kh"],
                                     T_thr=pr["T_thr_C"])
                    profit[name] = led["profit_usd"]
                    if name != "B4":
                        continue
                    req = r * qq * 3600.0
                    act = req > 0
                    obl += int(act.sum())
                    if req.sum() > 0:
                        deliv_num += float(req.sum() - led["shortfall_J"][act].sum())
                        deliv_den += float(req.sum())
                    for h in np.where(act & (led["shortfall_J"] > 1e-6))[0]:
                        fail += 1
                        in_box = boxes[h].contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                        if h in run["infeasible_hours"]:
                            fail_warm += 1
                        elif not in_box:
                            fail_out += 1
                        else:
                            fail_clean += 1
                    tv = np.asarray(run["T_viol_hourly"], dtype=float)
                    for h in range(24):
                        if tv[h] > 1e-6 and (h == 0 or tv[h - 1] <= 1e-6):
                            epi += 1
                            max_K = max(max_K, float(tv[h:].max()))
                            bs_h = boxes_s[h]
                            bounded = np.isfinite([bs_h.w_Q_hi, bs_h.E_hi,
                                                   bs_h.w_D_hi]).all()
                            in_safe = bounded and bs_h.contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                            if (in_safe and act[h]
                                    and h not in run["infeasible_hours"]):
                                epi_inbox += 1
                mv.append(profit["B4"] - profit["B1"])
                q_day.append(float(q.sum() / 1e3))
        print(f"    [{eps_safe:.2f}/{eps_del:.1f}] {week} done", flush=True)

    return {"eps_safe": eps_safe, "eps_del": eps_del,
            "mv_usd_day": float(np.mean(mv)),
            "committed_kW_day": float(np.mean(q_day)),
            "delivery_ratio": deliv_num / deliv_den if deliv_den else float("nan"),
            "n_obligations": obl, "n_failures": fail,
            "fail_warm_start": fail_warm, "fail_out_of_box": fail_out,
            "fail_clean_in_box": fail_clean,
            "safety_episodes": epi, "episodes_in_safe_box": epi_inbox,
            "episode_max_K": max_K}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    cfg = load_market_config()
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE,
                              scale=SCALE)
    feats, recs = pool_fit.features_records()
    print(f"[phase16] {len(EPS_SAFE_GRID)}x{len(EPS_DEL_GRID)} risk budgets, "
          f"{len(SEEDS)} seeds, calib={p5.CALIB}, gamma_sel={p5.GAMMA_SEL}",
          flush=True)

    rows = []
    for es, ed in itertools.product(EPS_SAFE_GRID, EPS_DEL_GRID):
        if ed <= es:
            continue                      # the delivery set must sit inside the safety set
        print(f"  eps_safe={es}, eps_del={ed}", flush=True)
        rows.append(run_point(p, cfg, K, feats, recs, es, ed))
        pd.DataFrame(rows).to_csv(OUT / f"risk_pareto{SUFFIX}.csv", index=False)

    df = pd.DataFrame(rows)
    print("\n=== risk-budget frontier ===")
    print(df.round(4).to_string(index=False))
    write_manifest(OUT / f"provenance_phase16{SUFFIX}.json", seed=SEED, extra={
        "experiment": "phase16_risk_pareto",
        "eps_safe_grid": list(EPS_SAFE_GRID), "eps_del_grid": list(EPS_DEL_GRID),
        "seeds": len(SEEDS), "weeks": p5.WEEKS, "source": SOURCE,
        "calibration": p5.CALIB, "n_blocks": p5.N_BLOCKS,
        "gamma_sel": p5.GAMMA_SEL, "backoff": p5.BACKOFF,
        "exact_rows": os.environ.get("ENCORE_EXACT_ROWS", "1"),
        "note": "eps_del <= eps_safe is skipped; the delivery set is nested inside "
                "the safety set by construction",
    })
    print(f"\nwritten to {OUT / f'risk_pareto{SUFFIX}.csv'}")


if __name__ == "__main__":
    main()
