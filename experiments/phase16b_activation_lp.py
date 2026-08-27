"""Phase 16 — what the activation-time solve costs.

Theorem 2 gives the start premise two sufficient forms, and the online layer
meets them differently. Mode A reuses the day-ahead nominal and runs the
fixed-gain policy with no solve. Mode B re-derives the nominal from the carried
state, which costs one feasibility problem over the lifted variable.

The paper states the size of that problem and how long it takes, so this
measures both on the design-point construction and writes them where the number
checker reads them. The solve is the same `extract_trajectory` the replay calls
at every activated hour, so the timing is of the code that runs and not of a
stand-in for it.

Outputs: results/phase6/activation_lp_timing.json
"""

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from encore.data.residuals import RealRecordPool
from encore.envelope.geometry import extract_trajectory, max_q
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.market.offering import ready_state_for
from encore.plant.params import load_params
from encore.tighten.quantile_boxes import ConditionalBoxes
from encore.tighten.tube import build_tube_for, lqr_gain

OUT = REPO / "results" / "phase6"
N_STATES, N = 3, 12
DEW = 8.0
SOURCE = "alibaba_jobaware"
EPS_DEL, EPS_SAFE = 0.3, 0.05
R_GAIN_KW = 300.0
HOUR = 14
E0_K = 1.25
D_MIN = 30.0
N_SOLVES = 200
WARMUP = 20
SEED = 0
SPREAD_K = 2.0          # how far the sampled starts sit from the ready state


def main() -> None:
    p = load_params()
    # The replay solves the TIGHTENED program, the one that defines F-tilde,
    # so the timing has to be of that program and not of the nominal one. The
    # margins move the right-hand side and leave the shape alone, so the size
    # is the same either way and the cost is what differs.
    K = lqr_gain(p, N_STATES, r_u=1.0 / (R_GAIN_KW * 1e3) ** 2)
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE)
    feats, recs = pool.features_records()
    hf = RealRecordPool.hour_features(HOUR)
    bS = ConditionalBoxes(feats, recs, eps=EPS_SAFE, k=80, k_cal=150).box(hf)
    bD = ConditionalBoxes(feats, recs, eps=EPS_DEL, k=80, k_cal=150).box(hf)
    tube = build_tube_for(p, N_STATES, N, bS, bD, K=K, e0_K=E0_K)
    spec = EnvelopeSpec(n_states=N_STATES, T_dew=DEW, d_min=D_MIN,
                        horizon_steps=N)
    L = build_lifted(p, spec, tube=tube)
    x_ready = ready_state_for(p, DEW, N_STATES)
    q = 0.9 * max_q(L, x_ready)

    rng = np.random.default_rng(SEED)
    xs = [x_ready + rng.normal(0.0, SPREAD_K, size=L.n)
          for _ in range(N_SOLVES)]

    for x in xs[:WARMUP]:                    # let the solver settle first
        extract_trajectory(L, x, q)

    ts, feasible = [], 0
    for x in xs:
        t0 = time.perf_counter()
        r = extract_trajectory(L, x, q)
        ts.append((time.perf_counter() - t0) * 1e3)
        feasible += int(r is not None)
    ts = np.asarray(ts)

    # The median rather than an upper percentile. The problem is the same size
    # every time, so the tail of this sample is operating-system scheduling and
    # not the solve: repeated runs on an idle machine move the ninety-fifth
    # percentile between 2.7 and 4.2 ms while the median holds. Quoting the
    # stable statistic is what makes the number reproduce elsewhere.
    out = {"n_vars": int(L.nz), "n_rows": int(L.G.shape[0]),
           "N": int(L.N), "n_states": int(L.n), "n_inputs": int(L.m),
           "ms_mean": float(ts.mean()), "ms_median": float(np.median(ts)),
           "ms_p95": float(np.percentile(ts, 95)),
           "ms_max": float(ts.max()), "n_solves": int(ts.size),
           "frac_feasible": feasible / ts.size,
           "q_kW": float(q) / 1e3,
           "solver": "scipy.optimize.linprog, method=highs",
           "program": "tightened, the one that defines F-tilde",
           "note": ("one feasibility solve per activated hour, from the carried "
                    "state, which is Mode B; an infeasible solve returns the "
                    "hour to Mode A on the day-ahead nominal")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "activation_lp_timing.json").write_text(json.dumps(out, indent=2),
                                                   encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
