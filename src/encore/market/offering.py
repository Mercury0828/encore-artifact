"""D-1 offering problem (guide 6.6), V1 per-hour separable form.

max over {q_h}:  sum_h  pi_cap_h q_h  -  E_scenarios[ RT-shift cost + degradation ]
subject to       (q_h, d) in F-tilde(x_ready(c_h), c_h)      (the envelope constraint)

Structure notes (logged D-036/D-037):
- The envelope constraint is enforced BY CONSTRUCTION: q_h is optimized over
  [0, F-tilde_h] only, and an assertion re-checks every offer against the envelope.
- Under the frozen-COP surrogate, in-box scenarios incur zero shortfall for the
  certified controller (that is what the certificate says), so the SAA penalty term
  vanishes for B4; B2/B3 use the same objective with their own (optimistic) envelopes
  and pay penalties at settlement instead — exactly the comparison the paper wants.
- RT energy term = energy-neutral shift (D-036): heat not extracted during the event
  is extracted during recovery at the same COP, so the expected RT cost difference is
  E[r_h] q_h DH (pi_rt_recovery - pi_rt_event). Negative when events sit on price peaks.
- Degradation: c_deg * integral [T_j - T_thr]_+ evaluated on the certified nominal plan
  trajectory per candidate q (exact for the plan; convex grid search per hour, D-037).
- Hours are separable in V1 because the plant re-enters the ready state between hours
  (readiness fixed point) and pre-cool holding is free under the frozen-COP surrogate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from dataclasses import replace as dc_replace

from ..control.fallback import certified_max_q
from ..envelope.geometry import extract_trajectory, max_q, poly_halfspaces
from ..envelope.readiness import readiness_iteration
from ..envelope.reachability import EnvelopeSpec, activation_steps, build_lifted
from ..plant.dynamics import steady_state
from ..plant.params import PlantParams
from ..plant.virtual_input import T_in_floor
from ..tighten.quantile_boxes import Box
from ..tighten.tube import build_tube

J_PER_MWH = 3.6e9
_READINESS_CACHE: dict = {}


def _readiness_terminal(p: PlantParams, spec: EnvelopeSpec, q: float):
    """ONE-STEP readiness polygon R1(q) for the committed offer (D-041/D-048).

    R1 = states from which (q, d) is deliverable this hour within safety — the
    STARTABLE set. The full fixed point R-infinity is EMPTY under whole-hour
    settlement (consecutive full-depth delivery is thermodynamically impossible —
    D-048 finding), which is why commitments are also adjacency-pruned: an event hour
    must end startable, and the following uncommitted hour restores the ready state.
    """
    key = (round(spec.T_dew, 1), spec.d_min, round(q / 5e3))
    if key not in _READINESS_CACHE:
        out = readiness_iteration(p, dc_replace(spec, terminal=None), q=q,
                                  max_iter=1, tol_K=0.2)
        _READINESS_CACHE[key] = poly_halfspaces(out["fixed_point"])
    return _READINESS_CACHE[key]


@dataclass
class HourPlan:
    hour: int
    q_W: float
    F_W: float                 # envelope value used (certified or naive)
    spec: EnvelopeSpec
    tube: object | None
    x_ready: np.ndarray
    expected_value_usd: float


def _box_is_finite(*boxes) -> bool:
    """Whether every face of every given box is a finite number."""
    for b in boxes:
        if b is None:
            continue
        if not all(np.isfinite([b.w_Q_hi, b.E_hi, b.w_D_hi, b.w_Q_lo])):
            # E_lo is exempt: an infinite negative-energy face is the
            # amplitude-only lower bound, which is finite and certifies.
            return False
    return True


def ready_state_for(p: PlantParams, T_dew_fc: float, n_states: int = 2) -> np.ndarray:
    return steady_state(p, n_states, p.Q_IT_nom, T_in_floor(p, T_dew_fc))[0]


# Whether the delivery set stayed inside the safety set at issue, counted over
# every hour the offering priced. The two levels adapt independently, so nesting
# is a property to measure rather than one the nominal levels guarantee.
NESTING_STATS = {"checked": 0, "violated": 0, "projected": 0,
                 "worst_face_ratio": 0.0}

# Whether to restore nesting by widening the safety set at issue. On by
# default because the two-clause construction is written on the containment;
# ENCORE_NEST_PROJECT=0 reproduces the unprojected runs for comparison.
NEST_PROJECT = os.environ.get("ENCORE_NEST_PROJECT", "1") not in ("0", "false", "False")


def nesting_ok(box: Box, box_safe: Box) -> bool:
    """Is the delivery set contained in the safety set, face by face?

    Every upper face of the narrow set must not exceed the wide one's, and the
    same for the two downward faces read as magnitudes. `eps_s < eps_d` makes
    this hold at the frozen levels, but the two adaptive levels move on their own
    realized outcomes and can in principle cross, which would leave a delivery
    row certified against a set the safety rows do not contain.
    """
    if box is None or box_safe is None:
        return True
    pairs = ((box.w_Q_hi, box_safe.w_Q_hi), (box.E_hi, box_safe.E_hi),
             (box.w_D_hi, box_safe.w_D_hi), (box.w_Q_lo, box_safe.w_Q_lo),
             (box.E_neg, box_safe.E_neg))
    ok = True
    for narrow, wide in pairs:
        if not (np.isfinite(narrow) and np.isfinite(wide)):
            continue
        NESTING_STATS["worst_face_ratio"] = max(
            NESTING_STATS["worst_face_ratio"],
            narrow / wide if wide > 0 else 0.0)
        if narrow > wide * (1 + 1e-9):
            ok = False
    return ok


def envelope_for(p: PlantParams, spec: EnvelopeSpec, x_ready, kind: str,
                 box: Box | None = None, K=None, e0_K: float = 1.25,
                 box_safe: Box | None = None):
    """(F_W, tube) for the chosen certification style. e0_K: see tube.build_tube.

    Nested sets (D-052): `box_safe` (eps_safe) drives safety margins and the robust
    condensation floor; `box` is the DELIVERY set (eps_del) driving delivery rows.
    With box_safe=None the single box plays both roles (legacy behavior)."""
    n = spec.n_states
    bs = box_safe or box
    if kind in ("certified", "saa") and not _box_is_finite(bs, box):
        # An unbounded disturbance set certifies nothing, so the hour is not
        # offered. The adaptive calibration returns one whenever its working
        # level asks for more coverage than the sample can supply, and standing
        # down is the correct response: the alternative, clamping the level to
        # keep the set finite, would void the coverage bound it is enforcing.
        return 0.0, None
    if kind in ("certified", "saa"):       # saa: B3's empirical box, no guarantee
        tube = build_tube(p, n, spec.horizon_steps, w_Q=bs.w_Q_sym, w_D=bs.w_D,
                          K=K, E_budget=bs.E_hi, e0_K=e0_K,
                          w_Q_del=box.w_Q_sym, E_del=box.E_hi,
                          w_Q_lo=bs.w_Q_neg, w_Q_lo_del=box.w_Q_neg,
                          E_lo=bs.E_neg, E_lo_del=box.E_neg)
        return certified_max_q(p, spec, tube, x_ready), tube
    if kind == "deterministic":            # B2: naive envelope, no tightening
        return max_q(build_lifted(p, spec), x_ready), None
    raise ValueError(kind)


def degradation_usd(p: PlantParams, spec: EnvelopeSpec, tube, x_ready, q: float,
                    c_deg_per_Kh: float, T_thr: float) -> float:
    """Degradation cost of one activated hour at commitment q, on the nominal plan."""
    L = build_lifted(p, spec, tube=tube)
    traj = extract_trajectory(L, x_ready, q)
    if traj is None:
        return np.inf
    T_j = traj[0][:, 0]
    return c_deg_per_Kh * float(np.maximum(T_j - T_thr, 0.0).sum()) * (p.dt_ctrl / 3600.0)


def make_offers(p: PlantParams, contexts: list[dict], kind: str, boxes=None, K=None,
                d_min: float = 30.0, p_act: float = 0.15, c_deg_per_Kh: float = 2.0,
                T_thr: float = 70.0, n_grid: int = 15,
                readiness: bool = False, n_states: int = 2,
                eps: float = 0.1, gamma_mult: float = 2.0,
                e0_K: float = 1.25, boxes_safe=None,
                backoff: float = 1.0,
                eps_price: float | None = None) -> list[HourPlan]:
    """One HourPlan per hour. contexts[h]: T_dew_fc, T_wb, pi_cap ($/MWh),
    pi_rt_event, pi_rt_recovery ($/MWh)."""
    plans = []
    r_act = d_min / 60.0
    for h, c in enumerate(contexts):
        # Ready state pre-cools only to the ROBUST condensation floor (D-044): with a
        # dew bound w_D in the certificate, pre-cooling to the nominal floor puts the
        # plant BELOW the robustified floor and the tightened LP is infeasible from its
        # own ready state (caught in F1: all certified curves collapsed for dew >= 16).
        box = boxes[h] if boxes is not None else None
        box_safe = boxes_safe[h] if boxes_safe is not None else box
        dew_guard = box_safe.w_D if (box_safe is not None
                                     and kind in ("certified", "saa")) else 0.0
        if not np.isfinite(dew_guard):
            dew_guard = 0.0          # the hour is dropped below; keep the state finite
        if kind in ("certified", "saa") and box is not None and box_safe is not None:
            NESTING_STATS["checked"] += 1
            if not nesting_ok(box, box_safe):
                NESTING_STATS["violated"] += 1
                if NEST_PROJECT:
                    # The safety set is widened to cover the delivery set. See
                    # Box.covering: a superset cannot lower the safety clause's
                    # realised rate, and the cost lands in certified depth.
                    box_safe = box_safe.covering(box)
                    NESTING_STATS["projected"] += 1
        x_ready = ready_state_for(p, c["T_dew_fc"] + dew_guard, n_states)
        # Terminal readiness: V1 deliberately uses NO terminal constraint (D-041).
        # A ready-state-box terminal was tried and provably over-tightens (F-tilde = 0
        # everywhere — naive return-to-start terminals kill the product, which is
        # exactly why guide 6.3 defines readiness as a SET). Wiring the Phase-2
        # readiness polygon R(q) into committed plans is Phase-5 work; until then the
        # day simulator falls back to the D-1 plan on hot starts and reports the count.
        spec = EnvelopeSpec(n_states=n_states, T_dew=c["T_dew_fc"], T_wb=c["T_wb"],
                            d_min=d_min)
        F, tube = envelope_for(p, spec, x_ready, kind, box=box, K=K, e0_K=e0_K,
                               box_safe=box_safe)
        F = max(F, 0.0)

        best_q, best_v = 0.0, 0.0
        if F > 0:
            shift = (c["pi_rt_recovery"] - c["pi_rt_event"]) / J_PER_MWH  # $/J shifted
            # expected-penalty term (D-051): the product is penalty-backed; with
            # failure probability <= eps and worst-case full shortfall, the expected
            # penalty per activated hour is bounded by eps * gamma * r q DH
            # The delivery budget prices the hours whose disturbance leaves the
            # calibrated set. An hour whose start missed the premise is a second
            # way to fall short, and the unconditional bound of the corollary to
            # Theorem 2 adds the two rates. eps_price carries that sum when the
            # offering is asked to pay for both.
            eps_pen = eps if eps_price is None else eps_price
            pen_rate = (p_act * eps_pen * gamma_mult * c["pi_cap"] * r_act
                        * 3600.0 / J_PER_MWH)
            # backoff (D-052): a 0.9 operating margin was TESTED to convert boundary
            # commitments' warm starts into cold starts — net-negative (mv -8% for
            # barely-changed certificate stats), so the default stays 1.0; warm starts
            # are instead covered by the e0 ball and attributed in validation.
            for q in np.linspace(0.0, backoff * (F - 100.0), n_grid)[1:]:
                deg = degradation_usd(p, spec, tube, x_ready, q, c_deg_per_Kh, T_thr)
                value = (c["pi_cap"] * q * 3600.0 / J_PER_MWH
                         - p_act * (r_act * q * 3600.0 * shift + deg)
                         - pen_rate * q)
                if value > best_v:
                    best_q, best_v = float(q), float(value)
        # readiness terminal (D-041; 2-state geometry only — D-048 made it optional)
        if readiness and best_q > 0 and n_states == 2:
            term = _readiness_terminal(p, spec, best_q)
            if term is not None:
                spec = dc_replace(spec, terminal=term)
                F_term = max(certified_max_q(p, spec, tube, x_ready)
                             if tube is not None else max_q(build_lifted(p, spec), x_ready),
                             0.0)
                if best_q > F_term:
                    best_q = max(F_term - 100.0, 0.0)
                F = min(F, F_term) if F_term > 0 else F

        # the envelope constraint, by construction and re-asserted:
        assert best_q <= F + 1e-6, "offer exceeds its envelope — construction broken"
        plans.append(HourPlan(hour=h, q_W=best_q, F_W=F, spec=spec, tube=tube,
                              x_ready=x_ready, expected_value_usd=best_v))

    # Adjacency pruning (D-048): under whole-hour settlement, consecutive full-depth
    # delivery is thermodynamically impossible (the fixed-point readiness set is
    # empty), so commitments must leave a recovery/re-positioning hour between events.
    kept = _space_by_value(plans)
    for pl in plans:
        if pl.q_W > 0 and pl.hour not in kept:
            pl.q_W = 0.0
    return plans


# Days on which the exact selection and the greedy one disagree, and the value the
# exact rule adds. Reported in provenance so the claim of optimality is measured
# rather than asserted.
SPACING_STATS = {"days": 0, "disagreements": 0, "value_gain_usd": 0.0}


def _space_by_value(plans: list[HourPlan]) -> set:
    """The highest-value set of hours no two of which are adjacent.

    Choosing non-adjacent hours out of a day is maximum-weight independent set on a
    path, which a two-term recursion solves exactly in one pass. Taking hours in
    descending value instead is the standard greedy heuristic and it is not optimal:
    one expensive hour flanked by two slightly cheaper ones costs the day both
    neighbours. The day holds twenty-four hours, so the exact rule costs microseconds
    and there is no reason to approximate it.
    """
    cand = sorted((pl for pl in plans if pl.q_W > 0), key=lambda x: x.hour)
    hours = [pl.hour for pl in cand]
    w = [max(pl.expected_value_usd, 0.0) for pl in cand]
    n = len(cand)

    # best[i] is the value obtainable from candidates i.. , where two candidates
    # conflict only when their hours are one apart. take[i] records whether an
    # optimal continuation from i uses candidate i; ties keep the earlier hour.
    best = [0.0] * (n + 2)
    take = [False] * (n + 1)
    for i in range(n - 1, -1, -1):
        nxt = i + 1
        if nxt < n and hours[nxt] == hours[i] + 1:
            nxt = i + 2
        with_i = w[i] + best[nxt]
        without_i = best[i + 1]
        take[i] = with_i >= without_i
        best[i] = with_i if take[i] else without_i

    kept, i = set(), 0
    while i < n:
        if take[i]:
            kept.add(hours[i])
            i = i + 2 if (i + 1 < n and hours[i + 1] == hours[i] + 1) else i + 1
        else:
            i += 1

    greedy = set()
    for pl in sorted(cand, key=lambda x: (-x.expected_value_usd, x.hour)):
        if (pl.hour - 1) not in greedy and (pl.hour + 1) not in greedy:
            greedy.add(pl.hour)
    gain = best[0] - sum(max(pl.expected_value_usd, 0.0)
                         for pl in cand if pl.hour in greedy)
    SPACING_STATS["days"] += 1
    if greedy != kept:
        SPACING_STATS["disagreements"] += 1
        SPACING_STATS["value_gain_usd"] += gain
    return kept
