"""Phase 15b — every certified command resolves to a feasible actuator setting.

Reviewer #1 asked how the model's virtual heat inputs relate to the physical
control actions. The mapping table answers that in words. This experiment answers
the question a sceptical reader asks next: is the envelope only feasible in the
heat-rate coordinates, or does each commanded rate correspond to a flow and a
supply temperature the hardware can actually hold?

The check runs a certified activation and, at every control step, resolves the
commanded extraction rate into the pair the CDU would execute. It then verifies
that the pair sits inside the actuator rectangle and that mapping back recovers
the commanded rate.

Outputs: results/phase15b/realization.csv, realization.pdf/.png
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from encore.data.residuals import RealRecordPool
from encore.envelope.geometry import extract_trajectory
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.market.offering import ready_state_for
from encore.plant.params import load_params
from encore.plant.power import pump_power
from encore.plant.virtual_input import from_physical, q_ext_bounds, to_physical
from encore.tighten.quantile_boxes import ConditionalBoxes
from encore.tighten.tube import build_tube_for, lqr_gain
from encore.utils.plotting import savefig, use_style
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase15b"
SEED = 20260610
SOURCE = "alibaba_jobaware"
N_STATES, N = 3, 12
EPS_DEL, EPS_SAFE = 0.3, 0.05
R_GAIN_KW = 300.0
HOUR = 14
# The hall dew point the facility holds, so the activation this check realizes is
# one the mainline would actually commit. A context above the setpoint is not one
# the hall ever operates at, and certifying nothing there says nothing about the
# actuators.
DEW = float(os.environ.get("ENCORE_DEW_SET", "8.0"))


def main():
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    K = lqr_gain(p, N_STATES, r_u=1.0 / (R_GAIN_KW * 1e3) ** 2)

    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE)
    feats, recs = pool.features_records()
    bS = ConditionalBoxes(feats, recs, eps=EPS_SAFE, k=80,
                          k_cal=150).box(RealRecordPool.hour_features(HOUR))
    bD = ConditionalBoxes(feats, recs, eps=EPS_DEL, k=80,
                          k_cal=150).box(RealRecordPool.hour_features(HOUR))
    tube = build_tube_for(p, N_STATES, N, bS, bD, K=K, e0_K=1.25)

    spec = EnvelopeSpec(n_states=N_STATES, T_dew=DEW, d_min=30.0,
                        horizon_steps=N, delivery="cumulative")
    L = build_lifted(p, spec, tube=tube)
    # The ready state carries the safety set's dew budget, as the offering's does.
    # Pre-cooling to the nominal floor starts the plant below the robustified one.
    x0 = ready_state_for(p, DEW + bS.w_D, N_STATES)

    from encore.envelope.geometry import max_q
    q = max_q(L, x0)
    if not np.isfinite(q) or q <= 0:
        raise SystemExit("no certified offer at this context; nothing to realize")
    traj = extract_trajectory(L, x0, 0.98 * q)
    if traj is None:
        raise SystemExit("certified plan not recoverable")
    X, U = traj[0], traj[1]

    # The meter of (4) books the circulation term at nominal flow on both the
    # baseline and the delivered side. The realization says what the pump
    # actually draws, so the same pass records the gap between the two.
    P_pump_nom = float(pump_power(p, p.m_dot_nom))

    rows = []
    for t in range(N):
        T_j, T_w, T_f = X[t]
        u_ext = float(U[t][0])
        lb, ub = q_ext_bounds(p, T_w, DEW, T_f)
        m_dot, T_in = to_physical(p, u_ext, T_w, DEW, T_f)
        back = from_physical(p, m_dot, T_in, T_w)
        rows.append({"step": t, "T_w_C": T_w, "T_f_C": T_f, "T_j_C": T_j,
                     "u_ext_kW": u_ext / 1e3,
                     "u_lb_kW": float(lb) / 1e3, "u_ub_kW": float(ub) / 1e3,
                     "m_dot_kg_s": m_dot, "T_in_C": T_in,
                     "m_dot_frac_of_max": m_dot / p.m_dot_max,
                     "P_pump_kW": pump_power(p, m_dot) / 1e3,
                     "P_pump_booked_kW": P_pump_nom / 1e3,
                     "pump_slack_kW": (P_pump_nom - pump_power(p, m_dot)) / 1e3,
                     "roundtrip_err_W": abs(back - u_ext)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "realization.csv", index=False)

    floor = max(p.T_in_min, DEW + p.delta_cond)
    checks = {
        "commanded rate inside U(x) at every step":
            bool(((df.u_ext_kW >= df.u_lb_kW - 1e-6)
                  & (df.u_ext_kW <= df.u_ub_kW + 1e-6)).all()),
        "flow inside actuator range at every step":
            bool(((df.m_dot_kg_s >= p.m_dot_min - 1e-9)
                  & (df.m_dot_kg_s <= p.m_dot_max + 1e-9)).all()),
        "supply temperature above the condensation floor at every step":
            bool((df.T_in_C >= floor - 1e-6).all()),
        "supply temperature below the equipment maximum at every step":
            bool((df.T_in_C <= p.T_in_max + 1e-6).all()),
        "round trip recovers the commanded rate":
            bool((df.roundtrip_err_W < 1e-6).all()),
        # The settlement books the circulation term at nominal flow. The
        # realization holds flow at or below nominal at every step, so the
        # booked draw is at or above the physical one and the delivered
        # reduction is at least the settled one. This is the direction the
        # delivery clause needs, and it is checked rather than assumed.
        "realized pump draw stays at or below the booked nominal":
            bool((df.pump_slack_kW >= -1e-9).all()),
    }

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    ax[0].step(df.step, df.u_ext_kW, where="post", label="commanded")
    ax[0].fill_between(df.step, df.u_lb_kW, df.u_ub_kW, step="post", alpha=0.15,
                       label="admissible")
    ax[0].set_xlabel("control step"); ax[0].set_ylabel("$u^{ext}$ [kW]")
    ax[0].legend(fontsize=7)
    ax[1].step(df.step, df.T_in_C, where="post", label="supply setpoint")
    ax[1].axhline(floor, ls="--", lw=0.8, color="crimson", label="condensation floor")
    ax[1].axhline(p.T_in_max, ls=":", lw=0.8, color="black", label="equipment max")
    ax[1].set_xlabel("control step"); ax[1].set_ylabel("$T^{in}$ [C]")
    ax[1].legend(fontsize=7)
    ax[2].step(df.step, df.m_dot_frac_of_max, where="post")
    ax[2].axhline(p.m_dot_min / p.m_dot_max, ls="--", lw=0.8, color="crimson")
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("control step"); ax[2].set_ylabel("flow / max flow")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, OUT / "realization")

    write_manifest(OUT / "provenance_realization.json", seed=SEED,
                   extra={"experiment": "phase15b_realization", "hour": HOUR,
                          "T_dew_C": DEW, "q_certified_kW": q / 1e3,
                          "P_pump_booked_kW": P_pump_nom / 1e3,
                          "pump_slack_mean_kW": float(df.pump_slack_kW.mean()),
                          "pump_slack_max_kW": float(df.pump_slack_kW.max()),
                          "pump_slack_min_kW": float(df.pump_slack_kW.min()),
                          "checks": checks})
    print(df.to_string(index=False))
    print()
    for k, v in checks.items():
        print(("  PASS  " if v else "  FAIL  ") + k)
    if not all(checks.values()):
        raise SystemExit("realization check failed")


if __name__ == "__main__":
    main()
