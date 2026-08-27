"""Phase 24 — a certificate that does not need the plant parameters to be right.

The calibration anchor is one steady-state fact, a $17\\to25\\,^\\circ$C supply
sweep that sheds $63\\%$ of cooling power. Many dynamic models reproduce it, and
they do not all give the same half-hour envelope, so a reviewer is right that a
certificate written at the nominal parameters is a certificate conditional on
them. This experiment removes the condition rather than arguing about it.

The construction is cheap because the envelope is an LP. Take a box around the
four constants the anchor does not pin, the two loop capacitances, the junction
conductance, and the efficiency slope, and offer the smallest certified depth
found over that box. The corners are the natural candidates and they are what
the table reports, but the corner minimum is the box minimum only if the depth
is monotone in each constant, and the constants enter through a matrix
exponential, so that is not something to assume. `interior_search` therefore
asks the question directly, on a Latin-hypercube sample of the interior, and
reports whether anything inside beat the worst corner. Then the resulting offer
is tested in closed loop on the plant that is worst for it.

Three arms answer three questions. What the nominal certificate does on a plant
it was not written for is the exposure. What the robust certificate does on the
same plant is the repair. What the robust certificate gives up on the nominal
plant is the price of the repair.

Outputs: results/phase24/param_envelope.csv, param_closed_loop.csv,
         provenance_param_robust.json
"""

import dataclasses
import itertools
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.residuals import RealRecordPool
from encore.market.offering import envelope_for, make_offers, ready_state_for
from encore.market.settlement import settle_day
from encore.envelope.reachability import EnvelopeSpec
from encore.plant.params import load_params
from encore.market.baseline import baseline_day
from encore.market.dayrun import run_day
from encore.market.portfolio import load_market_config
from encore.tighten.provider import make_calibrators
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest
from encore.utils.stats import stable_seed

OUT = REPO / "results" / "phase24"
SEED = 20260610
N_STATES = 3
HOUR = 14
SPREADS = (0.02, 0.05, 0.10, 0.15, 0.20)   # box half-widths to sweep
SPREAD = 0.05              # the reported robust construction, a commissioning-grade box
BOXED = ("C_w", "C_f", "h_jw", "cop_c1")
DEWS = (4.0, 8.0, 12.0, 16.0)
WEEK = "w03-jan-scarcity"
N_SEEDS = 5
# Interior draws per box width, for the search that tests whether the corner
# minimum is the box minimum.
N_INTERIOR = 1500


def corner_plants(base, spread=SPREAD):
    """Every corner of the multiplicative box, the nominal plant included."""
    out = {}
    for signs in itertools.product((1 - spread, 1 + spread), repeat=len(BOXED)):
        mods = dict(zip(BOXED, signs))
        key = "".join("-" if v < 1 else "+" for v in signs)
        out[key] = dataclasses.replace(
            base, **{k: getattr(base, k) * v for k, v in mods.items()})
    out["nominal"] = base
    return out


def boxes_for(p):
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE)
    feats, recs = pool.features_records()
    return make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                            kind=p5.CALIB, k=80, k_cal=150,
                            n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)


def depth(p, K, bD, bS, dew):
    spec = EnvelopeSpec(n_states=N_STATES, T_dew=float(dew), T_wb=p5.T_WB,
                        d_min=30.0)
    x0 = ready_state_for(p, float(dew) + bS.w_D, N_STATES)
    q, _ = envelope_for(p, spec, x0, "certified", box=bD, K=K, box_safe=bS)
    return 0.0 if not np.isfinite(q) else max(float(q), 0.0) / 1e3


def envelope_table(base, cbD, cbS):
    """Certified depth against how well the plant constants are known.

    The sweep is the answer to how much identification the certificate needs. A
    commissioning test that pins the inventories to a few percent leaves most of
    the depth; a box wide enough to hold every model that reproduces the
    steady-state anchor alone leaves none, which is the quantitative form of the
    statement that one steady-state fact does not identify the dynamics.
    """
    f = RealRecordPool.hour_features(HOUR)
    bD, bS = cbD.box(f), cbS.box(f)
    rows = []
    for spread in SPREADS:
        plants = corner_plants(base, spread)
        for dew in DEWS:
            per = {}
            for key, p in plants.items():
                K = lqr_gain(p, N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
                per[key] = depth(p, K, bD, bS, dew)
            nominal = per.pop("nominal")
            worst_key = min(per, key=per.get)
            rows.append({"spread": spread, "T_dew_C": dew,
                         "nominal_kW": round(nominal, 1),
                         "robust_kW": round(per[worst_key], 1),
                         "worst_corner": worst_key,
                         "best_corner_kW": round(max(per.values()), 1),
                         "cost_pct": round(100 * (1 - per[worst_key] / nominal), 1)
                         if nominal > 0 else np.nan})
    return pd.DataFrame(rows), corner_plants(base, SPREAD)


def interior_search(base, cbD, cbS, spread=SPREAD, dew=None, n=N_INTERIOR):
    """Does any plant inside the box certify less than the worst corner?

    Taking the minimum over corners is only the minimum over the box if the
    depth is monotone in each constant, and the envelope is the value of a
    linear program whose data enters through a matrix exponential, so
    monotonicity is not something to assume. Continuity gives a minimum on the
    box; it does not put it at a vertex.

    This asks the question instead of arguing it. A Latin-hypercube sample of
    the interior is evaluated at the same hour and context, and the smallest
    depth it finds is reported beside the corner minimum. A sample cannot prove
    a bound, and it can refute one, which is the useful direction here.
    """
    dew = p5.T_DEW_SET if dew is None else dew
    f = RealRecordPool.hour_features(HOUR)
    bD, bS = cbD.box(f), cbS.box(f)

    corners = corner_plants(base, spread)
    corner_min = min(depth(p, lqr_gain(p, N_STATES,
                                       r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2),
                           bD, bS, dew)
                     for k, p in corners.items() if k != "nominal")

    rng = np.random.default_rng(SEED)
    # Latin hypercube: one stratified draw per constant, then shuffled, so the
    # sample covers each axis evenly instead of clumping the way uniform draws
    # do in four dimensions.
    cuts = (np.arange(n)[:, None] + rng.random((n, len(BOXED)))) / n
    for j in range(len(BOXED)):
        rng.shuffle(cuts[:, j])
    factors = (1 - spread) + 2 * spread * cuts

    worst, worst_at = np.inf, None
    for i in range(n):
        p = dataclasses.replace(base, **{k: getattr(base, k) * factors[i, j]
                                         for j, k in enumerate(BOXED)})
        K = lqr_gain(p, N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
        d = depth(p, K, bD, bS, dew)
        if d < worst:
            worst, worst_at = d, factors[i].tolist()

    return {"spread": spread, "T_dew_C": dew, "n_interior": n,
            "corner_min_kW": round(corner_min, 3),
            "interior_min_kW": round(float(worst), 3),
            "interior_below_corner": bool(worst < corner_min - 1e-6),
            "margin_kW": round(float(worst - corner_min), 3),
            "interior_argmin_factors": [round(x, 4) for x in worst_at]}


def robust_offers(plants, cfg, contexts, cbD, cbS, day):
    """The offer every plant in the box certifies, hour by hour."""
    pr = cfg["product"]
    kw = dict(d_min=float(pr["d_min"]), p_act=pr["p_act"],
              c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"], n_grid=10,
              n_states=N_STATES, gamma_mult=pr["gamma_mult"], eps=p5.EPS)
    bx3 = [_box(cbD, h, day) for h in range(24)]
    bx5 = [_box(cbS, h, day) for h in range(24)]
    per_plant = {}
    for key, p in plants.items():
        K = lqr_gain(p, N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
        per_plant[key] = make_offers(p, contexts, "certified", boxes=bx3,
                                     boxes_safe=bx5, K=K, **kw)
    nominal = per_plant["nominal"]
    # A separate list, because the robust arm is the nominal plan with its depths
    # pulled down to what every corner certifies and the nominal arm has to
    # survive the comparison unmodified.
    robust = [dataclasses.replace(pl) for pl in nominal]
    for h, pl in enumerate(robust):
        pl.q_W = min(per_plant[k][h].q_W for k in per_plant if k != "nominal")
    return robust, nominal


def _box(cb, h, day):
    try:
        return cb.box(RealRecordPool.hour_features(h), day=day)
    except TypeError:
        return cb.box(RealRecordPool.hour_features(h))


def closed_loop(base, cbD, cbS, plants):
    """Nominal and robust offers, each on the nominal and the worst-corner plant."""
    cfg = load_market_config()
    pr = cfg["product"]
    worst = min((k for k in plants if k != "nominal"),
                key=lambda k: depth(plants[k],
                                    lqr_gain(plants[k], N_STATES,
                                             r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2),
                                    cbD.box(RealRecordPool.hour_features(HOUR)),
                                    cbS.box(RealRecordPool.hour_features(HOUR)),
                                    p5.T_DEW_SET))
    rows = []
    for DATE in p5.week_dates(p5.WEEKS[WEEK]):
        prices = load_day_prices(DATE)
        weather = load_day_weather(DATE)
        pi_rt5 = rtm_to_5min(prices["rtm_15min"])
        contexts, _ = p5.day_contexts(cfg, prices, weather, eps=p5.EPS)
        rob, nom = robust_offers(plants, cfg, contexts, cbD, cbS, DATE)
        base_pwr = baseline_day(base, p5.T_WB)
        K = lqr_gain(base, N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
        idle = [dataclasses.replace(pl, q_W=0.0) for pl in nom]
        for offer_name, plans in (("nominal", nom), ("robust", rob),
                                  ("idle", idle)):
            for plant_name in ("nominal", worst):
                p_run = plants[plant_name]
                for seed in range(N_SEEDS):
                    rng = np.random.default_rng(stable_seed(DATE, seed))
                    pool = RealRecordPool(base.Q_IT_nom,
                                          seed=stable_seed("replay", seed),
                                          role="eval", source=p5.SOURCE)
                    acts = rng.uniform(size=24) < pr["p_act"]
                    w_day = np.array([pool.draw_hour(h)[0] for h in range(24)])
                    dew = np.asarray(weather["dew_resid_hourly"], dtype=float)
                    run = run_day(p_run, plans, acts, w_day, dew, K,
                                  controller="mpc")
                    q = np.array([pl.q_W for pl in plans])
                    r = acts.astype(float) * 0.5 * (q > 0)
                    led = settle_day(q, r, prices["pi_cap_hourly"],
                                     run["P_cool_W"], base_pwr["P_base_W"],
                                     pi_rt5, run["T_j"],
                                     gamma_mult=pr["gamma_mult"])
                    obl = (r * q) > 0
                    rows.append({
                        "date": DATE, "seed": seed, "offer": offer_name,
                        "plant": "nominal" if plant_name == "nominal" else "worst",
                        "corner": plant_name,
                        "committed_kW": float(q.sum()) / 1e3,
                        "revenue_usd": float(led["revenue_usd"]),
                        "penalty_usd": float(led["penalty_usd"]),
                        "viol_K": float(max(0.0, run["T_j"].max() - base.T_max)),
                        "n_obl": int(obl.sum()),
                        "n_fail": int((led["shortfall_J"][obl] > 1e-6).sum())})
    return pd.DataFrame(rows), worst


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_params()
    cbD, cbS = boxes_for(base)
    env, plants = envelope_table(base, cbD, cbS)
    env.to_csv(OUT / "param_envelope.csv", index=False)
    print(env.to_string(index=False))

    interior = [interior_search(base, cbD, cbS, spread=sp) for sp in SPREADS]
    pd.DataFrame(interior).drop(columns=["interior_argmin_factors"]).to_csv(
        OUT / "param_interior.csv", index=False)
    print()
    print(pd.DataFrame(interior).drop(
        columns=["interior_argmin_factors"]).to_string(index=False))
    breached = [r for r in interior if r["interior_below_corner"]]
    print()
    print(f"interior draws below the corner minimum: {len(breached)} "
          f"of {len(interior)} widths")

    cl, worst = closed_loop(base, cbD, cbS, plants)
    cl.to_csv(OUT / "param_closed_loop.csv", index=False)
    summary = (cl.groupby(["offer", "plant"])
                 .agg(committed_kW=("committed_kW", "mean"),
                      revenue_usd=("revenue_usd", "mean"),
                      penalty_usd=("penalty_usd", "mean"),
                      max_viol_K=("viol_K", "max"),
                      obl=("n_obl", "sum"), fail=("n_fail", "sum"))
                 .reset_index())
    summary.to_csv(OUT / "param_closed_loop_summary.csv", index=False)
    print()
    print(summary.to_string(index=False))

    write_manifest(OUT / "provenance_param_robust.json", seed=SEED,
                   extra={"experiment": "phase24_param_robust",
                          "spread": SPREAD, "spreads": list(SPREADS),
                          "boxed": list(BOXED),
                          "n_corners": 2 ** len(BOXED), "week": WEEK,
                          "seeds": N_SEEDS, "worst_corner": worst,
                          "hour": HOUR, "n_states": N_STATES,
                          "n_interior": N_INTERIOR,
                          "interior": interior})


if __name__ == "__main__":
    main()
