"""Phase 23 — three physical limits the certificate has to be honest about.

A reviewer asked whether the offered depth comes partly from operating points a
real plant cannot hold: a chiller modulated below its turn-down, a facility loop
driven colder than its equipment allows, and a reserve call assumed to arrive on
the hour boundary. Each is answered here by measurement on the envelope itself,
under the same nested sets and the same ready state the offering uses.

What it produces
----------------
1. turn-down sweep: certified depth against the lowest rejection rate the chiller
   plant can hold, expressed as a fraction of rated capacity. A staged plant's
   floor is one unit's minimum modulation divided by the unit count, so the
   fractions swept bracket a two-unit and a four-unit plant.
2. onset sweep: certified depth against where inside the hour the activation
   window starts. This says whether fixing the window at the hour boundary, which
   is what the reported product does, is the conservative choice or a convenient
   one.
3. loop-temperature extremes: the coldest facility-water temperature and the
   lowest rejection rate that the certified program admits at its own deepest
   offer, which is what decides whether a lower bound could ever bind.

Outputs: results/phase23/turndown.csv, onset.csv, extremes.csv,
         provenance_plant_limits.json
"""

import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import phase5_weeks as p5
from encore.data.residuals import RealRecordPool
from encore.envelope.reachability import EnvelopeSpec, activation_steps, build_lifted
from encore.market.offering import envelope_for, ready_state_for
from encore.plant.params import load_params
from encore.tighten.provider import make_calibrators
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase23"
SEED = 20260610
N_STATES = 3
HOUR = 14                      # the running example's hour
DEWS = (4.0, 8.0, 12.0, 16.0, 20.0)
FLOORS = (0.0, 0.02, 0.05, 0.10, 0.20)


def calibrated_boxes():
    pool = RealRecordPool(load_params().Q_IT_nom, seed=SEED, role="fit",
                          source=p5.SOURCE)
    feats, recs = pool.features_records()
    cbD, cbS = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                               kind=p5.CALIB, k=80, k_cal=150,
                               n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    f = RealRecordPool.hour_features(HOUR)
    return cbD.box(f), cbS.box(f)


def certified(p, K, bD, bS, dew, **spec_kw):
    """Certified depth [kW] under the offering's own ready state and sets."""
    spec = EnvelopeSpec(n_states=N_STATES, T_dew=float(dew), T_wb=p5.T_WB,
                        d_min=30.0, **spec_kw)
    x0 = ready_state_for(p, float(dew) + bS.w_D, N_STATES)
    q, _ = envelope_for(p, spec, x0, "certified", box=bD, K=K, box_safe=bS)
    return 0.0 if not np.isfinite(q) else max(float(q), 0.0) / 1e3


def turndown(p, K, bD, bS):
    rows = []
    for dew in DEWS:
        base = certified(p, K, bD, bS, dew, rej_floor_frac=0.0)
        for f in FLOORS:
            q = certified(p, K, bD, bS, dew, rej_floor_frac=f)
            rows.append({"T_dew_C": dew, "floor_frac": f,
                         "floor_kW": f * p.q_rej_max / 1e3,
                         "certified_kW": round(q, 1),
                         "cost_pct": round(100 * (1 - q / base), 1)
                         if base > 0 else np.nan})
    return pd.DataFrame(rows)


def onset(p, K, bD, bS):
    m = activation_steps(EnvelopeSpec(n_states=N_STATES, d_min=30.0))
    N = EnvelopeSpec().horizon_steps
    rows = []
    for dew in DEWS:
        at_boundary = certified(p, K, bD, bS, dew, act_start=0)
        for s in range(N - m + 1):
            q = certified(p, K, bD, bS, dew, act_start=s)
            rows.append({"T_dew_C": dew, "act_start_step": s,
                         "act_start_min": s * p.dt_ctrl / 60.0,
                         "certified_kW": round(q, 1),
                         "vs_boundary_pct": round(100 * (q / at_boundary - 1), 2)
                         if at_boundary > 0 else np.nan})
    return pd.DataFrame(rows)


def extremes(p, K, bD, bS):
    """The coldest loop and the lowest rejection the certified program admits.

    Minimising each over everything the program allows at its own deepest offer
    is the strongest statement available: if the worst case the certificate could
    ever license stays inside the equipment range, no lower bound can bind.
    """
    rows = []
    for dew in DEWS:
        spec = EnvelopeSpec(n_states=N_STATES, T_dew=float(dew), T_wb=p5.T_WB,
                            d_min=30.0)
        x0 = np.asarray(ready_state_for(p, float(dew) + bS.w_D, N_STATES), float)
        q, tube = envelope_for(p, spec, x0, "certified", box=bD, K=K, box_safe=bS)
        if not np.isfinite(q) or q <= 0:
            continue
        L = build_lifted(p, spec, tube=tube)
        A_eq = np.zeros((L.n + 1, L.nz))
        A_eq[: L.n, : L.n] = np.eye(L.n)
        A_eq[L.n, L.iq] = 1.0
        b_eq = np.concatenate([x0, [float(q)]])

        def lowest(objectives):
            best = None
            for c, const in objectives:
                r = linprog(c, A_ub=L.G, b_ub=L.h, A_eq=A_eq, b_eq=b_eq,
                            bounds=[(None, None)] * L.nz, method="highs")
                if r.status == 0:
                    v = float(c @ r.x) + const
                    best = v if best is None else min(best, v)
            return best

        Tf = lowest([(L.X_coef[t][2], float(L.X_const[t][2]))
                     for t in range(L.N + 1)])
        urej = []
        for t in range(L.N):
            c = np.zeros(L.nz)
            c[L.n + 1 + t * L.m + 1] = 1.0
            urej.append((c, 0.0))
        rows.append({"T_dew_C": dew, "certified_kW": round(float(q) / 1e3, 1),
                     "T_f_ready_C": round(float(x0[2]), 2),
                     "T_f_min_C": round(Tf, 2),
                     "T_f_box_min_C": EnvelopeSpec().x_box[2][0],
                     "u_rej_min_kW": round(lowest(urej) / 1e3, 1),
                     "u_rej_min_frac": round(lowest(urej) / p.q_rej_max, 4)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    K = lqr_gain(p, N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    bD, bS = calibrated_boxes()

    td = turndown(p, K, bD, bS)
    td.to_csv(OUT / "turndown.csv", index=False)
    on = onset(p, K, bD, bS)
    on.to_csv(OUT / "onset.csv", index=False)
    ex = extremes(p, K, bD, bS)
    ex.to_csv(OUT / "extremes.csv", index=False)

    worst_onset = on.groupby("T_dew_C")["vs_boundary_pct"].min().min()
    write_manifest(OUT / "provenance_plant_limits.json", seed=SEED,
                   extra={"experiment": "phase23_plant_limits",
                          "hour": HOUR, "dews": list(DEWS),
                          "floors": list(FLOORS),
                          "boundary_is_worst_onset": bool(worst_onset >= -1e-9),
                          "n_states": N_STATES})
    print(td.to_string(index=False))
    print()
    print(on.to_string(index=False))
    print()
    print(ex.to_string(index=False))
    print(f"\nboundary onset is the worst case: {worst_onset >= -1e-9} "
          f"(smallest gain over the boundary {worst_onset:+.2f}%)")


if __name__ == "__main__":
    main()
