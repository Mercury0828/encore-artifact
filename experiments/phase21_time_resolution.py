"""Phase 21 — does the reported hotspot peak depend on the time step?

The junction capacitance and the junction-to-coolant conductance give a time
constant of C_j / h_jw = 25 s, an order of magnitude below the 300 s control
step the certified plan and the closed-loop replay both run on. A peak reported
on that grid is only the true peak if nothing larger happens between two samples.

Two questions, and they are different.

  (1) With the control and the disturbance held on the grid the replay uses, does
      integrating the exact zero-order-hold dynamics more finely find a higher
      junction temperature? This asks whether the reported number is the peak of
      the trajectory the replay actually produced.

  (2) If the fallback policy itself ran faster than 300 s, would the peak move?
      This asks whether the 300 s control rate is the conservative choice. The
      gain has to be redesigned at each rate: a discrete-time gain synthesised
      for a 300 s step is not stabilising at 60 s, and reusing it measures the
      mismatch rather than the rate.

Both are settled by refinement rather than by argument. The script replays real
held-out hours through the certified fallback, refines each grid separately, and
writes the largest deviation it finds.

    python experiments/phase21_time_resolution.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json

import numpy as np

from encore.control.fallback import q_ext_bounds
from encore.envelope.reachability import EnvelopeSpec
from encore.plant.dynamics import discrete_matrices, steady_state
from scipy.linalg import solve_discrete_are
from encore.plant.params import load_params
from encore.plant.virtual_input import T_in_floor
from encore.tighten.tube import lqr_gain
from encore.data.residuals import RealRecordPool
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase21"
SEED = 20260610
N_HOURS = 200
FINE_STEPS = (300.0, 150.0, 100.0, 60.0, 30.0, 10.0, 5.0, 1.0)
CTRL_STEPS = (300.0, 150.0, 100.0, 60.0)
DEPTH_FRAC = 0.35          # the offered cut, as a fraction of nominal extraction
R_GAIN_KW = 300.0          # input weight of the fallback gain, matching the replay


def gain_at(p, n, dt, r_u):
    """The fallback gain synthesised at step `dt`.

    `tighten.tube.lqr_gain` builds the gain at the configured control step. A
    controller that runs faster needs its own gain, so the same design is
    repeated on the plant discretised at the rate in question.
    """
    Ad, Bud, _ = discrete_matrices(p, n, dt)
    Q, R = np.eye(n), r_u * np.eye(Bud.shape[1])
    P = solve_discrete_are(Ad, Bud, Q, R)
    return -np.linalg.solve(R + Bud.T @ P @ Bud, Bud.T @ P @ Ad)


def _play(p, n, x0, X_nom, U_nom, K, w_steps, dew_real, dt_ctrl, dt_int):
    """One hour under the fallback policy, control on dt_ctrl, integration on dt_int.

    The policy re-evaluates every dt_ctrl and the state advances by exact ZOH
    every dt_int, so the two grids move independently. Actuator clipping is
    applied at the control rate, which is where a real controller applies it.
    """
    reps = int(round(dt_ctrl / dt_int))
    Ad, Bud, Bwd = discrete_matrices(p, n, dt_int)
    floor = T_in_floor(p, dew_real)
    n_ctrl = int(round(len(w_steps) * p.dt_ctrl / dt_ctrl))
    x = x0.copy()
    peak = float(x[0])
    for k in range(n_ctrl):
        # index into the plan and the disturbance, both defined on the 300 s grid
        j = min(int(k * dt_ctrl / p.dt_ctrl), len(w_steps) - 1)
        u = U_nom[j] + K @ (x - X_nom[j])
        lb, ub = q_ext_bounds(p, x[1], dew_real, T_f=x[2] if n == 3 else None)
        u = np.array(u, dtype=float)
        u[0] = float(np.clip(u[0], lb, ub))
        if n == 3:
            u[1] = float(np.clip(u[1], 0.0, p.q_rej_max))
        for _ in range(reps):
            x = Ad @ x + Bud @ u + Bwd @ np.array([p.Q_IT_nom + w_steps[j]])
            peak = max(peak, float(x[0]))
    return peak


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    n = 3
    N = 12
    spec = EnvelopeSpec(n_states=n, T_dew=15.0, d_min=30.0, horizon_steps=N)
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="eval",
                          source="alibaba_jobaware")
    rng = np.random.default_rng(SEED)

    x_ready, u_ss = steady_state(p, n, p.Q_IT_nom, T_in_floor(p, spec.T_dew))
    # A committed window: extraction cut by DEPTH_FRAC over the second half hour,
    # which is the shape the certified product commands.
    U_nom = np.array([[u_ss[0] * (1.0 - DEPTH_FRAC * (k >= N // 2)),
                       u_ss[1] * (1.0 - DEPTH_FRAC * (k >= N // 2))]
                      for k in range(N)])
    Ad, Bud, Bwd = discrete_matrices(p, n, p.dt_ctrl)
    X_nom = [x_ready.copy()]
    for k in range(N):
        X_nom.append(Ad @ X_nom[-1] + Bud @ U_nom[k]
                     + Bwd @ np.array([p.Q_IT_nom]))
    X_nom = np.array(X_nom)
    r_u = 1.0 / (R_GAIN_KW * 1e3) ** 2
    K = lqr_gain(p, n, r_u=r_u)          # the gain the replay actually runs

    print(f"tau_j = C_j / h_jw = {p.C_j / p.h_jw:.1f} s, control step "
          f"{p.dt_ctrl:.0f} s, {N_HOURS} replayed hours\n")

    rows = []
    for i in range(N_HOURS):
        hod = int(rng.integers(0, 24))
        w, dew, tday = pool.draw_hour_with_day(hod)
        dew_real = spec.T_dew + dew
        x0 = x_ready + rng.uniform(-1.25, 1.25, size=n)
        base = _play(p, n, x0, X_nom, U_nom, K, w, dew_real, p.dt_ctrl, p.dt_ctrl)
        fine = {dt: _play(p, n, x0, X_nom, U_nom, K, w, dew_real, p.dt_ctrl, dt)
                for dt in FINE_STEPS}
        ctrl = {dt: _play(p, n, x0, X_nom, U_nom, gain_at(p, n, dt, r_u), w,
                          dew_real, dt, min(dt, 10.0))
                for dt in CTRL_STEPS}
        rows.append({"hour": i, "hod": hod, "trace_day": tday, "base_C": base,
                     "fine": fine, "ctrl": ctrl})

    d_int = {dt: max(r["fine"][dt] - r["base_C"] for r in rows) for dt in FINE_STEPS}
    d_ctl = {dt: max(r["ctrl"][dt] - r["base_C"] for r in rows) for dt in CTRL_STEPS}

    print("largest rise in peak junction temperature over the 300 s reading")
    print("  refining the integration, control held at 300 s:")
    for dt in FINE_STEPS:
        print(f"    dt = {dt:6.1f} s   {d_int[dt]:+.6f} K")
    print("  refining the control as well:")
    for dt in CTRL_STEPS:
        print(f"    dt = {dt:6.1f} s   {d_ctl[dt]:+.6f} K")

    worst_int = max(d_int.values())
    worst_ctl = max(d_ctl.values())
    summary = {"tau_j_s": p.C_j / p.h_jw, "dt_ctrl_s": p.dt_ctrl,
               "n_hours": N_HOURS, "depth_frac": DEPTH_FRAC,
               "max_rise_integration_K": float(worst_int),
               "max_rise_control_K": float(worst_ctl),
               "by_integration_step_K": {str(k): float(v) for k, v in d_int.items()},
               "by_control_step_K": {str(k): float(v) for k, v in d_ctl.items()}}
    (OUT / "time_resolution.json").write_text(json.dumps(summary, indent=2),
                                              encoding="utf-8")
    write_manifest(OUT / "provenance_time_resolution.json", seed=SEED,
                   extra={"experiment": "phase21_time_resolution", **summary})

    # The junction is driven by a coolant temperature that is itself moving, so
    # the trajectory can top out between two control samples. What matters is the
    # size of what the 300 s reading misses and whether refining converges.
    converged = max(abs(d_int[dt] - d_int[1.0]) for dt in (30.0, 10.0, 5.0, 1.0))
    assert converged <= 1e-3, (
        f"the intra-step peak has not converged by a 30 s integration step: "
        f"spread {converged:.4f} K")
    assert worst_ctl <= 1e-6, (
        f"a faster controller raises the peak by {worst_ctl:.4f} K: the 300 s "
        "control rate is not the conservative choice")
    print(f"the 300 s reading understates the true peak by at most "
          f"{worst_int:.3f} K, converged by a 30 s step")
    print(f"\nwritten {OUT / 'time_resolution.json'}")


if __name__ == "__main__":
    main()
