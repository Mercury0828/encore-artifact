"""Phase 2 — lifted deliverability system (guide 6.3).

An offer (q, d) is deliverable from state x_0 over one market hour iff there exists an
input sequence in U(x) keeping T_j <= T_max (and T_f <= T_f_max) throughout, delivering
cumulative cooling-power reduction >= r q DH along the activation profile, and steering
the terminal state into a readiness set.

This module assembles that as ONE polyhedron in the lifted variable
    z = (x_0 [n], q [1], u_0..u_{N-1} [N*m])        (states eliminated via dynamics)
so that downstream geometry is exact linear algebra: F(x,c) is an LP, fixed-q slices are
polytope projections, and the whole lifted form can later be embedded directly in the
D-1 offering problem (Phase 4) without any projection at all.

Conventions (logged): activation occupies the first round(r*N) steps of the hour with
r = d/60 by default (D-020); delivery is cumulative over the activation window
(guide 6.3 "along the activation profile" — conservative vs. settlement's whole-hour
sum, D-019); the envelope lives inside an explicit operating box and the first input is
ramp-free since x_0 need not be a steady state (D-021). Power enters through the
conservative affine surrogate of D-006. No bilinear terms.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field, replace

import numpy as np

from ..plant import power
from ..plant.dynamics import discrete_matrices
from ..plant.params import PlantParams
from ..plant.virtual_input import T_in_floor


@dataclass(frozen=True)
class EnvelopeSpec:
    """Context + product parameters defining one deliverability polyhedron."""

    n_states: int = 2
    T_dew: float = 15.0          # degC — the contextual variable of Phase 2
    T_wb: float = 22.0           # degC, fixed across cases (D-007)
    d_min: float = 30.0          # product duration [min]
    horizon_steps: int = 12      # one market hour at 5 min
    r: float | None = None       # activation fraction; None -> d/60 (max allowed)
    act_start: int = 0           # first step of the activation window inside the hour
    rej_floor_frac: float | None = None  # chiller turn-down floor; None -> module default
    delivery: str = "cumulative"  # "cumulative" (guide 6.3) | "sustained" (Phase-1 style)
    Q_IT: float | None = None    # constant heat load [W]; None -> nominal
    terminal: tuple | None = None  # (H, h): require H x_N <= h; None -> safety box only
    # operating box (DOE-style domain of definition, D-021): per-state (lo, hi)
    x_box: tuple = ((25.0, 90.0), (12.0, 58.0), (10.0, 40.0))
    u_ext_abs: tuple = (-2.0e6, 3.0e6)   # absolute guards keeping the polytope bounded


@dataclass
class Lifted:
    """G z <= h with bookkeeping. z = (x_0, q, u_0..u_{N-1})."""

    G: np.ndarray
    h: np.ndarray
    n: int
    m: int
    N: int
    p: PlantParams
    spec: EnvelopeSpec
    q_ub: float                  # chiller share [W]
    base: dict                   # baseline_power dict
    # x_t(z) = X_coef[t] @ z + X_const[t]
    X_coef: np.ndarray = field(repr=False, default=None)
    X_const: np.ndarray = field(repr=False, default=None)

    @property
    def nz(self) -> int:
        return self.n + 1 + self.N * self.m

    @property
    def iq(self) -> int:
        return self.n

    def iu(self, t: int) -> int:
        return self.n + 1 + t * self.m


def activation_steps(spec: EnvelopeSpec) -> int:
    r = spec.r if spec.r is not None else spec.d_min / 60.0
    m_act = int(round(r * spec.horizon_steps))
    if not (1 <= m_act <= spec.horizon_steps):
        raise ValueError(f"activation window {m_act} outside horizon")
    return m_act


class _ZeroTube:
    """Margin-free default; see tighten.tube.TubeMargins for the robust version."""

    dew_shift = 0.0

    @staticmethod
    def x_margin(t, j):
        return 0.0

    @staticmethod
    def u_margin(t, ch=0):
        return 0.0

    @staticmethod
    def u_margin_del(t, ch=0):
        return 0.0

    @staticmethod
    def ramp_margin(t):
        return 0.0

    @staticmethod
    def terminal_margin(H_row, N):
        return 0.0

    @staticmethod
    def support(terms, which="safe"):
        return 0.0


# Default for `exact_rows`, overridable with ENCORE_EXACT_ROWS=0 so the two
# tightenings can be A/B compared through an unmodified pipeline.
EXACT_ROWS_DEFAULT = os.environ.get("ENCORE_EXACT_ROWS", "1") not in ("0", "false", "False")

# How many equally spaced instants inside each control step also carry the
# temperature limits. 0 restores the marks-only program of the first submission.
# 2 places rows at one third and two thirds of the step, which on this plant
# leaves an intra-step excess below a millikelvin.
N_SUBSTEP_DEFAULT = int(os.environ.get("ENCORE_SUBSTEPS", "4"))

# What the temperature rows give back to the instants no row reads. With the four
# intra-step rows below, the gap that remains is the one between the sample and
# the first of them, and re-simulating the envelope's own boundary trajectories at
# a 1 s step puts the excess there at 0.023 K (phase2_envelope_xval, layer C).
# Subtracting twice that from the limits makes the certified envelope hold in
# continuous time and not merely at the instants the program looks at. It costs
# about a quarter of a percent of certified depth.
CONT_TIME_ALLOWANCE_K = float(os.environ.get("ENCORE_CT_ALLOWANCE_K", "0.05"))

# Lowest rejection rate the chiller plant can hold, as a fraction of its rated
# capacity. Zero is a continuously modulating plant, which is what the reported
# certificate assumes; a positive value is one unit's minimum modulation divided
# by the number of staged units, and Section 6 measures what it costs.
REJ_FLOOR_FRAC = float(os.environ.get("ENCORE_REJ_FLOOR", "0.0"))


def substep_times(p, dt: float, k: int) -> list:
    """`k` instants inside a control step, spaced by the plant's fast mode.

    The junction relaxes with a constant of C_j / h_jw, two orders of magnitude
    below the step, so the trajectory does most of its moving in the first
    minute after the input changes and is flat for the rest. Equally spaced
    instants spend their rows where nothing happens: on this plant eight of them
    still leave 0.07 K unbounded. Doubling from half the fast constant covers the
    transient with a handful of rows and runs out to the step itself.
    """
    if k <= 0:
        return []
    tau0 = 0.5 * p.C_j / p.h_jw
    out, t = [], tau0
    while len(out) < k and t < dt:
        out.append(t)
        t *= 2.0
    if len(out) < k:
        # The transient is covered and rows are left over. Spend them on the rest
        # of the step, spread evenly between the last geometric point and the end.
        lo = out[-1] if out else 0.0
        extra = k - len(out)
        out += [lo + (dt - lo) * (i + 1) / (extra + 1) for i in range(extra)]
    return out


def build_lifted(p: PlantParams, spec: EnvelopeSpec, tube=None,
                 exact_rows: bool | None = None,
                 n_substep: int | None = None,
                 ct_allowance_K: float | None = None) -> Lifted:
    """Assemble Gz <= h; with `tube` (tighten.tube.TubeMargins) every row is tightened
    by the worst-case tube-error contribution and the condensation floor is robustified
    by the dew residual bound — feasibility of the result IS the fallback certificate
    (guide 6.5, D-027/D-028).

    exact_rows (D-053): tighten each row by the support function of that row's own
    functional over the disturbance set, rather than by a sum of per-component maxima.
    The per-component sum lets every state and every step pick a different worst-case
    disturbance, and it drops the sign of each coefficient, so a row that the
    disturbance actually relaxes still gets tightened. Measured effect on the
    calibrated three-state plant: the ramp rows shrink to 0.345 of the summed margin
    and the whole-hour delivery row to 0.851. Set False to reproduce the pre-Round-5
    tightening."""
    exact_rows = EXACT_ROWS_DEFAULT if exact_rows is None else exact_rows
    n_substep = N_SUBSTEP_DEFAULT if n_substep is None else int(n_substep)
    n = spec.n_states
    m = 1 if n == 2 else 2
    N = spec.horizon_steps
    dt = p.dt_ctrl
    Q = p.Q_IT_nom if spec.Q_IT is None else spec.Q_IT
    m_act = activation_steps(spec)
    # Where inside the hour the call lands. Zero is the hour boundary; a later
    # onset leaves less of the hour for the recovery that the whole-hour energy row
    # settles against, so the envelope is read over every admissible onset rather
    # than at the boundary alone.
    act_from = int(spec.act_start)
    rej_floor = (REJ_FLOOR_FRAC if spec.rej_floor_frac is None
                 else float(spec.rej_floor_frac))
    if not (0 <= act_from <= N - m_act):
        raise ValueError(f"activation onset {act_from} leaves no room for a "
                         f"{m_act}-step window in {N} steps")
    tube = tube or _ZeroTube()
    rej_ch = 0 if n == 2 else 1          # the channel whose cut is the power cut

    Ad, Bud, Bwd = discrete_matrices(p, n, dt)
    nz = n + 1 + N * m
    iq = n

    def iu(t):
        return n + 1 + t * m

    # ---- state maps x_t = X_coef[t] @ z + X_const[t] (t = 0..N)
    X_coef = np.zeros((N + 1, n, nz))
    X_const = np.zeros((N + 1, n))
    X_coef[0, :, :n] = np.eye(n)
    w_term = (Bwd @ [Q]).ravel()
    for t in range(N):
        X_coef[t + 1] = Ad @ X_coef[t]
        X_coef[t + 1, :, iu(t): iu(t) + m] += Bud
        X_const[t + 1] = Ad @ X_const[t] + w_term

    P_pump = float(power.pump_power(p, p.m_dot_nom))
    cop_ref = float(power.cop(p, p.T_in_nom, spec.T_wb))
    P_base = P_pump + Q / cop_ref          # frozen exogenous baseline (guide 5.4)
    chiller_share = P_base - P_pump
    floor = T_in_floor(p, spec.T_dew + tube.dew_shift)   # robustified condensation floor
    mc_max, mc_min = p.m_dot_max * p.cp, p.m_dot_min * p.cp
    ramp = p.q_ext_ramp * dt

    # The limits the program enforces, held back from the hardware limits by the
    # continuous-time allowance so that the instants between rows are covered too.
    ct = CONT_TIME_ALLOWANCE_K if ct_allowance_K is None else float(ct_allowance_K)
    T_MAX = p.T_max - ct
    T_F_MAX = p.T_f_max - ct

    rows, rhs = [], []

    def add(coef_z, const_rhs):
        rows.append(coef_z)
        rhs.append(const_rhs)

    def add_state_ub(t, j, ub):     # (x_t)_j <= ub
        add(X_coef[t, j].copy(), ub - X_const[t, j])

    def add_state_lb(t, j, lb):     # (x_t)_j >= lb
        add(-X_coef[t, j].copy(), X_const[t, j] - lb)

    # ---- operating box on x_0 (and initial safety)
    for j in range(n):
        lo, hi = spec.x_box[j]
        add_state_lb(0, j, lo)
        add_state_ub(0, j, hi)
    add_state_ub(0, 0, T_MAX)
    if n == 3:
        add_state_ub(0, 2, T_F_MAX)

    # ---- safety along the hour (tightened by state tube margins)
    for t in range(1, N + 1):
        add_state_ub(t, 0, T_MAX - tube.x_margin(t, 0))
        if n == 3:
            add_state_ub(t, 2, T_F_MAX - tube.x_margin(t, 2))

    # ---- safety BETWEEN the marks
    # x_{t+tau} = A(tau) x_t + Bu(tau) u_t + Bw(tau) Q, the exact zero-order-hold
    # map at tau with the same held input, so the intra-step rows are the same
    # affine functionals read at a finer time. They are tightened at the margin of
    # the later mark: the tube margin is nondecreasing in t, so that bound is valid
    # at every instant inside the step and needs no separate support evaluation.
    for tau in substep_times(p, dt, n_substep):
        A_t, Bu_t, Bw_t = discrete_matrices(p, n, tau)
        w_t = (Bw_t @ [Q]).ravel()
        for t in range(N):
            coef = A_t @ X_coef[t]
            coef[:, iu(t): iu(t) + m] += Bu_t
            const = A_t @ X_const[t] + w_t
            add(coef[0].copy(),
                T_MAX - tube.x_margin(t + 1, 0) - const[0])
            if n == 3:
                add(coef[2].copy(),
                    T_F_MAX - tube.x_margin(t + 1, 2) - const[2])

    # ---- U(x) bounds at both step endpoints (D-010), affine in x via state maps;
    #      tightened by input margin (K e_t) + state margin at the bound's endpoint
    # `mg` picks the exact row support when available, else the legacy summed margin.
    def mg(terms, legacy, which="safe"):
        if exact_rows and hasattr(tube, "support"):
            try:
                return tube.support(terms, which)
            except RuntimeError:
                return legacy
        return legacy

    for t in range(N):
        for s in (t, t + 1):
            mg_ub = mg([("u", t, 0, 1.0), ("x", s, 1, -mc_max)],
                       tube.u_margin(t) + mc_max * tube.x_margin(s, 1))
            mg_lb = mg([("u", t, 0, -1.0), ("x", s, 1, mc_min)],
                       tube.u_margin(t) + mc_min * tube.x_margin(s, 1))
            # u_ext,t <= mc_max (T_w,s - floor)
            r_ = np.zeros(nz); r_[iu(t)] = 1.0
            add(r_ - mc_max * X_coef[s, 1], mc_max * (X_const[s, 1] - floor) - mg_ub)
            # u_ext,t >= mc_min (T_w,s - T_in_max)
            r_ = np.zeros(nz); r_[iu(t)] = -1.0
            add(r_ + mc_min * X_coef[s, 1], mc_min * (p.T_in_max - X_const[s, 1]) - mg_lb)
            if n == 3:
                # passive CDU (D-005): u_ext,t <= mc_max (T_w,s - T_f,s - delta_hx)
                r_ = np.zeros(nz); r_[iu(t)] = 1.0
                add(r_ - mc_max * (X_coef[s, 1] - X_coef[s, 2]),
                    mc_max * (X_const[s, 1] - X_const[s, 2] - p.delta_hx)
                    - mg([("u", t, 0, 1.0), ("x", s, 1, -mc_max),
                          ("x", s, 2, mc_max)],
                         tube.u_margin(t, 0)
                         + mc_max * (tube.x_margin(s, 1) + tube.x_margin(s, 2))))

    # ---- input channel bounds
    for t in range(N):
        r_ = np.zeros(nz); r_[iu(t)] = 1.0
        add(r_, spec.u_ext_abs[1])
        add(-r_, -spec.u_ext_abs[0])
        if n == 3:
            r_ = np.zeros(nz); r_[iu(t) + 1] = 1.0
            add(r_, p.q_rej_max - mg([("u", t, 1, 1.0)], tube.u_margin(t, 1)))
            # q_rej - mu_rej >= floor robustly; the downward deviation is its own row.
            # The floor is what a staged chiller plant can hold: each unit modulates
            # down to a fraction of its own capacity and stages off below that, so a
            # rate between zero and one unit's minimum is reachable only by cycling
            # faster than minimum on and off times allow. Zero restores the
            # continuously modulating plant the reported construction certifies.
            add(-r_, -rej_floor * p.q_rej_max
                - mg([("u", t, 1, -1.0)], tube.u_margin(t, 1)))

    # ---- ramp on q_ext between consecutive steps (first step free, D-021)
    # The two directions get separate supports: consecutive tube errors are strongly
    # correlated, so max(du_t - du_{t-1}) is far below mu_t + mu_{t-1}.
    for t in range(1, N):
        r_ = np.zeros(nz); r_[iu(t)] = 1.0; r_[iu(t - 1)] = -1.0
        add(r_, ramp - mg([("u", t, 0, 1.0), ("u", t - 1, 0, -1.0)],
                          tube.ramp_margin(t)))
        add(-r_, ramp - mg([("u", t, 0, -1.0), ("u", t - 1, 0, 1.0)],
                           tube.ramp_margin(t)))

    # ---- power-cut / delivery on the rejection channel (D-006 surrogate)
    # rejection variable: u_ext for n=2 (q_rej == q_ext), u_rej for n=3
    def rej_col(t):
        return iu(t) if n == 2 else iu(t) + 1

    if spec.delivery == "sustained":
        # q_rej,t + cop_ref * q <= cop_ref * chiller_share for activated steps
        for t in range(act_from, act_from + m_act):
            r_ = np.zeros(nz); r_[rej_col(t)] = 1.0; r_[iq] = cop_ref
            add(r_, cop_ref * chiller_share
                - mg([("u", t, rej_ch, 1.0)], tube.u_margin_del(t, rej_ch), "del"))
    elif spec.delivery == "cumulative":
        # Product semantics (D-048), BOTH required:
        # (i) depth during the activation window: P_t <= P_base - q for t < m_act
        #     (the physical DR promise "reduce by q for up to d minutes");
        # (ii) settlement energy over the WHOLE hour: sum_{t in T(h)} (P_base - P_t) dt
        #     >= r q DH (guide 5.3 sums the full hour — certifying the window alone is
        #     ANTI-conservative once in-hour recovery is possible: recovery's negative
        #     delivered cancels the window's positive delivered).
        # Delivery-class rows use the eps_del set (D-052): failures beyond W_del are
        # PRICED by the settlement, while safety rows keep the eps_safe set.
        for t in range(act_from, act_from + m_act):
            r_ = np.zeros(nz); r_[rej_col(t)] = 1.0; r_[iq] = cop_ref
            add(r_, cop_ref * chiller_share
                - mg([("u", t, rej_ch, 1.0)], tube.u_margin_del(t, rej_ch), "del"))
        r_ = np.zeros(nz)
        legacy_margin = 0.0
        energy_terms = []
        for t in range(N):
            r_[rej_col(t)] = dt / cop_ref
            legacy_margin += (dt / cop_ref) * tube.u_margin_del(t, rej_ch)
            energy_terms.append(("u", t, rej_ch, dt / cop_ref))
        r_[iq] = m_act * dt          # r*DH = m_act*dt by construction of m_act
        # One disturbance must drive the WHOLE hour's shortfall; summing per-step
        # maxima lets each step pick its own, which cannot happen (D-053).
        add(r_, N * dt * chiller_share - mg(energy_terms, legacy_margin, "del"))
    else:
        raise ValueError(spec.delivery)

    # ---- offer bounds
    r_ = np.zeros(nz); r_[iq] = -1.0
    add(r_, 0.0)                                  # q >= 0
    r_ = np.zeros(nz); r_[iq] = 1.0
    add(r_, chiller_share)                        # q <= chiller share

    # ---- terminal readiness constraint H x_N <= h_term
    if spec.terminal is not None:
        H, h_term = spec.terminal
        H = np.atleast_2d(np.asarray(H, dtype=float))
        for row, b in zip(H, np.atleast_1d(h_term)):
            terms = [("x", N, j, float(row[j])) for j in range(n)
                     if abs(row[j]) > 0.0]
            add(row @ X_coef[N],
                float(b) - row @ X_const[N]
                - mg(terms, tube.terminal_margin(row, N)))

    base = {"P_base_W": P_base, "P_pump_W": P_pump, "cop_ref": cop_ref,
            "chiller_share_W": chiller_share}
    return Lifted(G=np.array(rows), h=np.array(rhs), n=n, m=m, N=N, p=p, spec=spec,
                  q_ub=chiller_share, base=base, X_coef=X_coef, X_const=X_const)


def with_terminal(p: PlantParams, spec: EnvelopeSpec, H: np.ndarray, h: np.ndarray) -> Lifted:
    return build_lifted(p, replace(spec, terminal=(H, h)))
