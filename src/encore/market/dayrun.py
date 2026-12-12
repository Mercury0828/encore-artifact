"""D-day simulator: 24 hours with state continuity, activation calls, settlement inputs.

Per hour: if activated, the hour's controller runs the committed event (B4: certified
fallback or tube-margin MPC; B2/B3: the same MPC machinery WITHOUT margins around an
uncertified plan — they have no certificate, that is their defining weakness); if idle,
a track-to-ready feedback law re-positions the plant for the next obligation (D-039).
All controllers face identical realized disturbances and activation calls (common
random numbers). Outputs 5-min P_cool and T_j series for settlement.
"""

from __future__ import annotations

import os

import numpy as np

# Hall dew-point setpoint [degC]: the hall dries whenever the outdoor dew point is
# above this, so the condensation floor sits here rather than wherever the weather
# happens to be. An unset value restores the outdoor-dew-point model.
DEW_SET_DEFAULT = float(os.environ.get("ENCORE_DEW_SET", "8.0"))
# ENCORE_RESP_CAP=c (revision E3, ERCOT ECRS): during a call the cooling-power cut,
# read against the cooling power of the five minutes before the call, is held at or
# below c times the offered depth (ERCOT caps the response at 150 % of the
# instruction). 0 (default) = no cap, every reported run unchanged.
RESP_CAP = float(os.environ.get("ENCORE_RESP_CAP", "0") or 0.0)

from ..control.fallback import fallback_controller, simulate_policy
from ..control.mpc import mpc_controller
from ..envelope.geometry import extract_trajectory
from ..envelope.reachability import build_lifted
from ..plant.dynamics import steady_state
from ..plant.params import PlantParams
from ..market.offering import HourPlan

STEPS_H = 12


K_RECOVERY = 80e3      # [W/K] sprint gain for idle/recovery hours (D-048/D-051):
                       # commands full extraction/rejection headroom when hot (clipped
                       # into the realized U(x) by the simulator). Transients decay
                       # with tau = C/K_rec ~ 325 s; the binding term is the
                       # DISTURBANCE-driven steady error e_ss ~ w_typ/K_rec
                       # (~70 kW / 80 kW/K ~ 0.9 K), which sets the e0 ball (1.25 K
                       # with transient slack) — the earlier 0.25 K bound wrongly
                       # ignored e_ss and broke the certificate premise in closed loop.


def _idle_controller(p: PlantParams, target: np.ndarray, n: int):
    """Sprint track-to-target law: q_ext on T_w error (+ q_rej on T_f error, n=3)."""
    def ctl(t, x):
        x = np.asarray(x)
        u_ext = p.Q_IT_nom + K_RECOVERY * (x[1] - target[1])
        if n == 2:
            return float(u_ext)
        u_rej = p.Q_IT_nom + K_RECOVERY * (x[2] - target[2])
        return np.array([u_ext, u_rej])
    return ctl


def _idle_target(p: PlantParams, plan: HourPlan, next_plan: HourPlan | None,
                 participates: bool, n: int) -> np.ndarray:
    """Idle hours hold the NOMINAL operating point (the no-market baseline, D-035;
    floor-limited in humid weather) — pre-cooling to a ready state happens only when
    the NEXT hour carries a commitment (the D-1 pre-positioning plan, D-045)."""
    if participates and next_plan is not None and next_plan.q_W > 0:
        return next_plan.x_ready
    T_in_idle = max(p.T_in_nom, plan.spec.T_dew + p.delta_cond)
    return steady_state(p, n, p.Q_IT_nom, T_in_idle)[0]


def _hall_residual(T_dew_fc: float, res: float, dew_set: float) -> float:
    """The part of an outdoor dew-point miss that reaches the coolant loop.

    `T_dew_fc` is the hall dew point the offer was written against, which is the
    outdoor forecast capped at the setpoint. Above the setpoint the dryer holds
    the hall there, so an outdoor miss changes the drying duty and leaves the
    floor where it was; below it the hall follows the weather and the miss passes
    through. When the forecast already sits at the setpoint the outdoor value is
    only known to be at or above it, and the residual is taken as zero, which
    keeps the floor at the setpoint and is the conservative reading.
    """
    if not np.isfinite(dew_set):
        return float(res)
    if T_dew_fc >= dew_set - 1e-9:
        return 0.0
    return float(min(res, dew_set - T_dew_fc))


def run_day(p: PlantParams, plans: list[HourPlan], activations: np.ndarray,
            w_day: np.ndarray, dew_res_day: np.ndarray, K: np.ndarray,
            controller: str = "mpc", dew_set: float | None = None,
            premise_ball: float | None = None) -> dict:
    """controller in {'fallback', 'mpc', 'idle'} ('idle' = B1, never participates).

    activations: (24,) bool; w_day: (24, 12) realized heat deviations [W];
    dew_res_day: (24,) realized OUTDOOR dew residuals [K], passed through the
    hall's dryer before they reach the loop. Returns 5-min series + logs.

    premise_ball turns the start premise of Theorem 2 into an operating rule
    rather than a settlement adjustment. When it is set, the operator tests the
    premise at activation and declares the hour unavailable when neither
    sufficient form clears: the carried state inside the ball of that radius, or
    the committed depth still certifiable from the carried state itself. A
    declined hour runs the plant as an unoffered hour, so the decision changes
    the state carried into every later hour of the day, and the hours it
    declines are returned in `declined_hours`.
    """
    dew_set = DEW_SET_DEFAULT if dew_set is None else float(dew_set)
    x = plans[0].x_ready.copy()
    P_all, Tj_all, switches, infeasible_starts = [], [], 0, 0
    infeasible_hours = []    # hours whose committed event started outside the
                             # TIGHTENED ENVELOPE at the offered depth (warm starts;
                             # stricter than the theorem's e0-ball premise, D-046)
    start_err_hourly = []    # per-activated-hour max |x0 - x_ready| [K] for premise
                             # accounting against the e0 ball (review fix R2)
    T_viol_hourly = []       # per-hour hotspot excursions for safety attribution (D-052)
    clip_events = 0          # hours where the realized condensation floor clipped u
    declined_hours = []      # hours the premise rule declared unavailable at
                             # activation (empty unless premise_ball is set)

    n = plans[0].spec.n_states
    n_inputs = 1 if n == 2 else 2
    for h in range(24):
        plan = plans[h]
        activated = bool(activations[h]) and plan.q_W > 0 and controller != "idle"
        if activated and premise_ball is not None:
            # Either sufficient form of the premise clears the hour. The ball is
            # checked first because it is the cheap test; the second form
            # re-derives the certificate from the carried state itself.
            if float(np.max(np.abs(x - plan.x_ready))) > premise_ball:
                Lp = build_lifted(p, plan.spec, tube=plan.tube)
                if extract_trajectory(Lp, x, plan.q_W) is None:
                    declined_hours.append(h)
                    activated = False
        p_floor = None
        if activated and RESP_CAP > 0 and P_all:
            # the pre-call reading is the last 5-minute bin before the call; a call
            # at midnight has none within the day and runs uncapped
            p_floor = float(P_all[-1][-1]) - RESP_CAP * plan.q_W
        if activated:
            start_err_hourly.append(
                (h, float(np.max(np.abs(x - plan.x_ready)))))
            L = build_lifted(p, plan.spec, tube=plan.tube)
            traj = extract_trajectory(L, x, plan.q_W)
            if traj is None:
                # actual state cannot start the committed event (insufficient
                # re-positioning) — keep the D-1 plan from the ready state as the
                # REFERENCE, but simulate from the TRUE carried state: feedback must
                # genuinely absorb the gap (e_0 != 0; covered by the e0 ball when
                # within 1.5 K, counted regardless; D-046/D-047).
                infeasible_starts += 1
                infeasible_hours.append(h)
                traj = extract_trajectory(L, plan.x_ready, plan.q_W)
            if traj is None:
                # certificate not reconstructible under the simulated plant (model-
                # mismatch tests): hold toward the ready state; delivery fails and
                # settles as a shortfall — never silently skipped
                cert = {"x_nom": np.tile(plan.x_ready, (STEPS_H + 1, 1)),
                        "u_nom": np.full((STEPS_H, n_inputs), p.Q_IT_nom), "K": K,
                        "q": plan.q_W, "spec": plan.spec, "base": L.base}
            else:
                cert = {"x_nom": traj[0], "u_nom": traj[1], "K": K, "q": plan.q_W,
                        "spec": plan.spec, "base": L.base}
            if controller == "mpc" and n == 2:
                ctl, st = mpc_controller(p, cert, tube=plan.tube)
                out = simulate_policy(p, cert, w_day[h], _hall_residual(plan.spec.T_dew, dew_res_day[h], dew_set), controller=ctl,
                                      x0=x, p_floor_W=p_floor)
                switches += int(st["switched"])
            else:
                # n=3 events run the certified fallback policy directly (D-049: the
                # certificate IS the fallback; the cheap-MPC layer remains 2-state)
                out = simulate_policy(p, cert, w_day[h], _hall_residual(plan.spec.T_dew, dew_res_day[h], dew_set), x0=x,
                                      p_floor_W=p_floor)
        else:
            L = build_lifted(p, plan.spec)          # for base power bookkeeping
            target = _idle_target(p, plan, plans[h + 1] if h < 23 else None,
                                  participates=(controller != "idle"), n=n)
            cert = {"x_nom": np.tile(target, (STEPS_H + 1, 1)),
                    "u_nom": np.full((STEPS_H, n_inputs), p.Q_IT_nom), "K": K,
                    "q": 0.0, "spec": plan.spec, "base": L.base}
            ctl = _idle_controller(p, target, n)
            out = simulate_policy(p, cert, w_day[h], _hall_residual(plan.spec.T_dew, dew_res_day[h], dew_set), controller=ctl,
                                  x0=x)
        # state continuity: hour h+1 starts where hour h ended (overwrite x)
        x = out["X"][-1].copy()
        P_all.append(out["P_W"])
        Tj_all.append(out["X"][:-1, 0])
        T_viol_hourly.append(float(max(0.0, out["X"][:, 0].max() - p.T_max)))
        clip_events += int(out["max_clip_W"] > 1e3)

    return {
        "P_cool_W": np.concatenate(P_all),
        "T_j": np.concatenate(Tj_all),
        "T_viol_hourly": T_viol_hourly,
        "start_err_hourly": start_err_hourly,
        "switches": switches,
        "infeasible_starts": infeasible_starts,
        "infeasible_hours": infeasible_hours,
        "declined_hours": declined_hours,
        "clip_events": clip_events,
    }
