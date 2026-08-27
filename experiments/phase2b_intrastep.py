"""Phase 2b — what the intra-step rows buy, read on the envelope's own boundary.

The junction constant is an order of magnitude below the 300 s control step, so
a program that bounds the temperature only at the samples leaves the instants
between them unguarded. The certified construction imposes every
temperature-limit row at four instants inside each step and carries a residual
allowance for the gap between a sample and the first row after it.

The question is what that costs and what it buys, and the place to ask it is the
boundary of the program's own feasible set, because an intra-step breach shows
there first. This certifies the deepest offer under two constructions, extracts
the nominal trajectory each one licenses, re-simulates it at $1$ s under the
exact zero-order-hold map, and reports the worst excursion past the hardware
limit.

  reported     four intra-step rows plus the continuous-time allowance
  marks only   the temperature limits at the control samples alone

A negative worst excursion means the limit held with room to spare at every
instant, which is the reading the certified construction is claimed to have.

The artifact behind Table 8's footnote and the supplement's intersample section
had no producer in the repository until the freshness gate asked for one.

Outputs: results/phase2/intrastep_ablation.json
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np

from encore.envelope.geometry import extract_trajectory, max_q
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.market.offering import ready_state_for
from encore.plant.dynamics import discrete_matrices
from encore.plant.params import load_params
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase2"
SEED = 20260610
N_SAMPLES = 200
N_STATES, N = 3, 12
FINE_DT = 1.0                  # the step the boundary trajectory is replayed at
DEW_GRID = (6.0, 8.0, 10.0, 12.0, 15.0, 18.0)
SPREAD_K = 1.5                 # how far the sampled ready states are perturbed

CONSTRUCTIONS = {
    # (n_substep, ct_allowance_K)
    "reported (4 rows + 0.05 K)": (4, 0.05),
    "marks only": (0, 0.0),
}


def worst_excursion(p, X, U, dt_ctrl: float, T_max: float) -> float:
    """Largest amount the junction passes T_max at any instant, in kelvin.

    The input is held across each control step, so the state between samples is
    the exact zero-order-hold map read at the finer step. Refining the map is
    therefore a reading of the same trajectory rather than a different one.
    """
    sub = int(round(dt_ctrl / FINE_DT))
    A, B, E = discrete_matrices(p, N_STATES, FINE_DT)
    worst = -np.inf
    x = np.asarray(X[0], dtype=float).copy()
    for t in range(U.shape[0]):
        u = np.asarray(U[t], dtype=float)
        for _ in range(sub):
            worst = max(worst, float(x[0]) - T_max)
            x = A @ x + B @ u + E[:, 0] * p.Q_IT_nom
    worst = max(worst, float(x[0]) - T_max)
    return worst


def main() -> None:
    p = load_params()
    rng = np.random.default_rng(SEED)
    out = {"n_samples": N_SAMPLES, "n_states": N_STATES,
           "intra_step_dt_s": FINE_DT, "by_construction": {}}

    # Both constructions are read on the same contexts. A context one of them
    # declines is dropped from both, so the comparison is paired and the
    # marks-only excursion is one the reported construction also certified.
    worst = {name: -np.inf for name in CONSTRUCTIONS}
    n_read = 0
    for i in range(N_SAMPLES):
        dew = float(DEW_GRID[i % len(DEW_GRID)])
        spec = EnvelopeSpec(n_states=N_STATES, T_dew=dew, d_min=30.0,
                            horizon_steps=N)
        x0 = ready_state_for(p, dew, N_STATES)
        x0 = x0 + rng.normal(0.0, SPREAD_K, size=N_STATES)
        trajs = {}
        for name, (n_sub, ct) in CONSTRUCTIONS.items():
            L = build_lifted(p, spec, n_substep=n_sub, ct_allowance_K=ct)
            q = max_q(L, x0)
            if not np.isfinite(q) or q <= 0:
                break
            traj = extract_trajectory(L, x0, q)   # the deepest offer it licenses
            if traj is None:
                break
            trajs[name] = traj
        if len(trajs) != len(CONSTRUCTIONS):
            continue
        n_read += 1
        for name, (X, U) in trajs.items():
            worst[name] = max(worst[name],
                              worst_excursion(p, X, U, p.dt_ctrl, p.T_max))

    for name in CONSTRUCTIONS:
        out["by_construction"][name] = {
            "n": n_read, "worst_excursion_K": round(float(worst[name]), 4)}
        print(f"  {name:28s} n={n_read:3d}  worst {worst[name]:+.4f} K")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "intrastep_ablation.json").write_text(json.dumps(out, indent=2),
                                                 encoding="utf-8")
    write_manifest(OUT / "provenance_intrastep.json", seed=SEED,
                   extra={"experiment": "phase2b_intrastep",
                          "fine_dt_s": FINE_DT, "dew_grid_C": list(DEW_GRID),
                          "by_construction": out["by_construction"]})


if __name__ == "__main__":
    main()
