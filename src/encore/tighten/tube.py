"""Tube margins with a fixed feedback gain (guide 6.3/6.5, D-027/D-046/D-047/D-049).

Error dynamics under the fallback policy u = u_nom + K (x - x_nom):

    e_{t+1} = (A_d + B_d K) e_t + E_d w_t,   -w_Q_lo <= w_t <= w_Q,
        sum_t [w_t]_+ dt <= E_budget,   sum_t [w_t]_- dt <= E_budget_lo

with e_0 in the +-e0_K componentwise ball (the pre-positioning accuracy, D-047).
Margins are the exact support function of this disturbance polytope (greedy
largest-coefficients-first fill, D-031) plus the decaying initial-error term:

    M_t[j]  = max_w sum_{i<t} |A_K^i E_d|_j w_i  +  (|A_K^t| e0)_j      [K]
    mu_t[c] = |K_c| M_t                                                  [W], per channel

Feasibility of the margin-tightened lifted LP is the fallback certificate (D-028).

Supports BOTH plant models (D-049 extends D-027's 2-state scoping):
  n=2: u = (q_ext,), K is 1x2
  n=3: u = (q_ext, q_rej), K is 2x3 — certifies the S2 facility-loop product
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from ..plant.dynamics import discrete_matrices
from ..plant.params import PlantParams


def _greedy_fill(c, w, n_budget: float) -> float:
    """max sum_i c_i v_i over 0 <= v_i <= w, sum_i v_i <= n_budget * w, c >= 0.

    The continuous (fractional) knapsack problem. Its greedy solution -- fill the
    largest coefficients at the amplitude bound until the budget is spent, then
    split the next one -- is globally optimal by the standard exchange argument,
    so the value is the support function of that face pair and not an
    approximation of it.
    """
    c = np.sort(np.asarray(c, dtype=float))[::-1]
    if c.size == 0 or w <= 0.0:
        return 0.0
    if not np.isfinite(n_budget):
        return float(w * c.sum())
    full = int(n_budget)
    total = w * c[:min(full, c.size)].sum()
    if full < c.size:
        total += w * (n_budget - full) * c[full]
    return float(total)


def frac_knapsack(coefs, w_Q: float, n_budget: float, w_lo: float = 0.0,
                  n_budget_lo: float = np.inf) -> float:
    """Exact maximum of sum_i c_i w_i over the budget polytope.

    Feasible set: -w_lo <= w_i <= w_Q for every i, sum_i [w_i]_+ <= n_budget *
    w_Q, and sum_i [w_i]_- <= n_budget_lo * w_lo. The energy faces are written
    over the positive and negative parts separately because those are the two
    quantities the calibration records, and they are expressed in units of
    full-amplitude steps on their own side.

    The maximization separates by sign, exactly, because the two energy faces are
    separate and no coordinate is positive and negative at once. A coordinate
    with c_i > 0 wants w_i as large as the upward faces jointly allow; a
    coordinate with c_i < 0 wants w_i as small as the downward faces jointly
    allow. Each side is its own fractional knapsack, and the two values add.

    With w_lo = 0 the downward side contributes nothing and this reduces to the
    one-sided form, which is correct for the set that is pinned at zero from
    below and only for that set. With n_budget_lo = inf the downward side is
    bounded by amplitude alone, which admits a residual that sits at its extreme
    for the whole horizon.
    """
    a = np.asarray(coefs, dtype=float)
    if a.size == 0:
        return 0.0
    up = _greedy_fill(np.maximum(a, 0.0), w_Q, n_budget)
    down = _greedy_fill(np.abs(np.minimum(a, 0.0)), max(0.0, w_lo), n_budget_lo)
    return float(up + down)


@dataclass
class TubeMargins:
    """Worst-case error margins consumed by reachability.build_lifted.

    TWO nested disturbance sets (D-052, mirroring Thm 2's two clauses):
      SAFETY set (eps_safe, larger):  drives state/input-bound/ramp/terminal margins —
        "safety holds for all w in W_safe";
      DELIVERY set (eps_del, smaller): drives the delivery/depth-row margins —
        "delivery holds for all w in W_del", failures beyond it are PRICED by the
        penalty-backed settlement.
    mu_del defaults to mu when no delivery set is given (single-box behavior)."""

    K: np.ndarray            # (m, n): u = u_nom + K e
    A_K: np.ndarray
    M: np.ndarray            # (N+1, n) SAFETY state margins [K]
    mu: np.ndarray           # (N+1, m) SAFETY input margins [W] per channel
    w_Q: float               # safety heat-deviation bound [W]
    w_D: float               # safety dew-point residual bound [K]
    mu_del: np.ndarray = None    # (N+1, m) DELIVERY input margins [W]

    # ---- exact per-row support (D-053, Round 5 blocker B2) -----------------
    # The componentwise arrays above take a SEPARATE worst-case disturbance for
    # each state component and each time step. A constraint row that touches
    # several of them at once therefore receives the sum of individual maxima,
    # which upper-bounds the true worst case instead of attaining it. The fields
    # below carry what `support` needs to maximize the row functional itself.
    E_d: np.ndarray = None       # (n, .) disturbance input matrix
    e0_vec: np.ndarray = None    # (n,) componentwise bound on the initial error
    n_budget: float = np.inf     # SAFETY energy face, in full-amplitude steps
    n_budget_del: float = np.inf  # DELIVERY energy face
    w_Q_del: float = None        # DELIVERY amplitude bound [W]
    N: int = None
    # Downward amplitude faces, as non-negative magnitudes. A row whose impulse
    # coefficients are negative -- the condensation floor is one, because it
    # reads the coolant temperature with a negative sign -- is at its worst when
    # the load comes in BELOW forecast, and only this face bounds that direction.
    w_Q_lo: float = 0.0
    w_Q_lo_del: float = None
    n_budget_lo: float = np.inf       # SAFETY negative-energy face
    n_budget_lo_del: float = None     # DELIVERY negative-energy face

    def __post_init__(self):
        if self.mu_del is None:
            self.mu_del = self.mu
        if self.w_Q_del is None:
            self.w_Q_del = self.w_Q
        if self.w_Q_lo_del is None:
            self.w_Q_lo_del = self.w_Q_lo
        if self.n_budget_lo_del is None:
            self.n_budget_lo_del = self.n_budget_lo
        if self.N is None:
            self.N = self.M.shape[0] - 1
        if self.E_d is not None:
            n = self.A_K.shape[0]
            self._P = np.stack([np.linalg.matrix_power(self.A_K, t)
                                for t in range(self.N + 1)])
            imp, v = [], np.asarray(self.E_d)[:, 0].copy()
            for _ in range(self.N):
                imp.append(v.copy())
                v = self.A_K @ v
            self._imp = np.stack(imp) if imp else np.zeros((0, n))

    def support(self, terms, which: str = "safe") -> float:
        """Exact worst-case value of a constraint row's deviation.

        `terms` lists the row's dependence on the tube error as tuples
        ("x", t, j, coef) for the j-th state at step t, or ("u", t, ch, coef)
        for the ch-th input channel at step t. The value returned is

            max over { xi in W, |e_0| <= e0_vec }  of  sum_k coef_k * term_k ,

        evaluated in closed form: the initial-error part is the support function
        of a box, the disturbance part is the fractional knapsack above, and the
        two add exactly because the row is affine and the two sets are
        independent.

        Signs are respected on both sides. A row functional that is negative on a
        disturbance coordinate is maximized by driving that coordinate down to
        the lower face, and this evaluation charges the row for it. The
        componentwise arrays cannot, because they discard the sign when they take
        absolute values, and the one-sided form of this function could not,
        because it treated the lower face as if it sat at zero.
        """
        if self.E_d is None or self.e0_vec is None:
            raise RuntimeError("TubeMargins built without E_d/e0_vec; "
                               "rebuild with build_tube to use support()")
        w_Q = self.w_Q if which == "safe" else self.w_Q_del
        nb = self.n_budget if which == "safe" else self.n_budget_del
        w_lo = self.w_Q_lo if which == "safe" else self.w_Q_lo_del
        nb_lo = self.n_budget_lo if which == "safe" else self.n_budget_lo_del
        n = self.A_K.shape[0]
        g0 = np.zeros(n)
        gw = np.zeros(self.N)
        for kind, t, idx, coef in terms:
            if kind == "x":
                sel = np.zeros(n)
                sel[idx] = 1.0
            elif kind == "u":
                sel = np.asarray(self.K)[idx]
            else:
                raise ValueError(f"unknown term kind {kind!r}")
            g0 += coef * (sel @ self._P[t])
            for i in range(t):
                gw[i] += coef * float(sel @ self._imp[t - 1 - i])
        return float(np.abs(g0) @ self.e0_vec
                     + frac_knapsack(gw, w_Q, nb, w_lo, nb_lo))

    @property
    def dew_shift(self) -> float:
        return self.w_D

    def x_margin(self, t: int, j: int) -> float:
        return float(self.M[t, j])

    def u_margin(self, t: int, ch: int = 0) -> float:
        return float(self.mu[t, ch])

    def u_margin_del(self, t: int, ch: int = 0) -> float:
        return float(self.mu_del[t, ch])

    def ramp_margin(self, t: int) -> float:
        return float(self.mu[t, 0] + self.mu[t - 1, 0]) if t >= 1 else float(self.mu[t, 0])

    def terminal_margin(self, H_row: np.ndarray, N: int) -> float:
        return float(np.abs(np.asarray(H_row)) @ self.M[N])


def lqr_gain(p: PlantParams, n_states: int = 2, q_T: float = 1.0,
             r_u: float = 1.0 / (5e4) ** 2) -> np.ndarray:
    """Fixed fallback gain via discrete LQR on the virtual-input model.

    r_u penalizes input use (per W^2) on every channel; chosen offline once.
    Returns K with the convention u = u_nom + K e (stabilizing).
    """
    Ad, Bud, _ = discrete_matrices(p, n_states, p.dt_ctrl)
    Q = q_T * np.eye(n_states)
    R = r_u * np.eye(Bud.shape[1])
    P = solve_discrete_are(Ad, Bud, Q, R)
    K_lqr = np.linalg.solve(R + Bud.T @ P @ Bud, Bud.T @ P @ Ad)
    return -K_lqr


def _margin_arrays(coefs, e0_term, K, w_Q, n_budget, N, n_states, dt, w_lo=0.0,
                   n_budget_lo=np.inf):
    """Componentwise margins: max over the set of |sum_i coef_i w_i|, per state.

    `coefs` already carries absolute impulse magnitudes, so the sign of each
    contribution is gone and the margin has to cover either direction. Driving
    every coordinate up is one fractional knapsack, driving every coordinate down
    is the other, and each respects the energy face of its own side. The
    deviation is largest at whichever of the two is larger, so the margin is
    their maximum and not their sum. The exact per-row value, which knows the
    signs, comes from `TubeMargins.support`.
    """
    M = np.zeros((N + 1, n_states))
    mu = np.zeros((N + 1, K.shape[0]))
    M[0] = e0_term[0]
    mu[0] = np.abs(K) @ M[0]
    for t in range(1, N + 1):
        for j in range(n_states):
            c = coefs[:t, j]
            M[t, j] = max(_greedy_fill(c, w_Q, n_budget),
                          _greedy_fill(c, max(0.0, w_lo), n_budget_lo)) \
                + e0_term[t, j]
        mu[t] = np.abs(K) @ M[t]
    return M, mu


def build_tube(p: PlantParams, n_states: int, N: int, w_Q: float, w_D: float,
               K: np.ndarray | None = None, E_budget: float | None = None,
               e0_K: float = 1.25,
               w_Q_del: float | None = None,
               E_del: float | None = None,
               w_Q_lo: float = 0.0,
               w_Q_lo_del: float | None = None,
               E_lo: float | None = None,
               E_lo_del: float | None = None) -> TubeMargins:
    """e0_K: componentwise bound [K] on the INITIAL state error e_0 — covers any event
    start within e0_K of the committed ready state (D-047/D-051). Derivation for the
    deployed sprint idle law (K_rec = 80 kW/K): transients decay in tau ~ 325 s (a
    15 K post-event excursion is gone within the recovery hour), so the binding term
    is the DISTURBANCE-driven steady error e_ss ~ w_typ/K_rec ~ 0.9 K; 1.25 K = e_ss
    + transient slack. (A 0.25 K transient-only bound was tried and broke the
    certificate premise in closed loop — warm-start rate 80%; D-051.)

    (w_Q_del, E_del): the DELIVERY disturbance set (D-052) — when given, the delivery
    rows are tightened from this (smaller, eps_del) set while safety rows keep the
    (w_Q, E_budget) eps_safe set."""
    Ad, Bud, Ed = discrete_matrices(p, n_states, p.dt_ctrl)
    K = lqr_gain(p, n_states) if K is None else np.asarray(K, dtype=float)
    A_K = Ad + Bud @ K

    coefs = np.zeros((N, n_states))
    Ai_Ed = Ed[:, 0].copy()
    A_pow = np.eye(n_states)
    e0_vec = np.full(n_states, float(e0_K))
    e0_term = np.zeros((N + 1, n_states))
    e0_term[0] = np.abs(A_pow) @ e0_vec
    for i in range(N):
        coefs[i] = np.abs(Ai_Ed)
        Ai_Ed = A_K @ Ai_Ed
        A_pow = A_K @ A_pow
        e0_term[i + 1] = np.abs(A_pow) @ e0_vec

    def nb(wq, eb):
        """Energy face expressed in full-amplitude steps.

        An unbounded disturbance set is a legitimate outcome, not an error. The
        adaptive layer returns one when its working level demands more coverage
        than the calibration sample can certify, and the honest response is a
        margin of infinity, which makes the tightened envelope infeasible and the
        hour uncommittable. Returning NaN instead would crash the margin loop,
        and clamping the level to keep the set finite would void the adaptive
        coverage bound. Both were tried; neither is correct.
        """
        if eb is None or not np.isfinite(eb) or not np.isfinite(wq):
            return np.inf
        return eb / (wq * p.dt_ctrl) if wq > 0 else 0.0

    lo_del = w_Q_lo if w_Q_lo_del is None else float(w_Q_lo_del)
    E_lo_d = E_lo if E_lo_del is None else E_lo_del
    nb_lo, nb_lo_del = nb(w_Q_lo, E_lo), nb(lo_del, E_lo_d)
    M, mu = _margin_arrays(coefs, e0_term, K, w_Q, nb(w_Q, E_budget), N, n_states,
                           p.dt_ctrl, w_lo=w_Q_lo, n_budget_lo=nb_lo)
    mu_del = None
    if w_Q_del is not None:
        _, mu_del = _margin_arrays(coefs, e0_term, K, w_Q_del, nb(w_Q_del, E_del),
                                   N, n_states, p.dt_ctrl, w_lo=lo_del,
                                   n_budget_lo=nb_lo_del)
    return TubeMargins(K=K, A_K=A_K, M=M, mu=mu, w_Q=w_Q, w_D=w_D, mu_del=mu_del,
                       E_d=Ed, e0_vec=e0_vec, N=N,
                       n_budget=nb(w_Q, E_budget),
                       n_budget_del=(nb(w_Q_del, E_del)
                                     if w_Q_del is not None else nb(w_Q, E_budget)),
                       w_Q_del=w_Q_del,
                       w_Q_lo=float(w_Q_lo), w_Q_lo_del=lo_del,
                       n_budget_lo=nb_lo, n_budget_lo_del=nb_lo_del)


def build_tube_for(p: PlantParams, n_states: int, N: int, box_safe, box_del=None,
                   K: np.ndarray | None = None, e0_K: float = 1.25) -> TubeMargins:
    """A tube from the disturbance sets themselves, rather than face by face.

    `build_tube` takes each face as a separate keyword, which puts the burden of
    remembering the full face list on every call site. That burden was not met:
    three experiments named the two upward faces and stopped, and each then
    certified against a set pinned at zero from below while the mainline
    certified against the calibrated one. Passing the box means the face list
    lives in one place, so a face added to `Box` reaches every caller.

    box_del defaults to box_safe, which is the single-set behaviour.
    """
    bd = box_safe if box_del is None else box_del
    return build_tube(p, n_states, N, w_Q=box_safe.w_Q_sym, w_D=box_safe.w_D, K=K,
                      E_budget=box_safe.E_hi, e0_K=e0_K,
                      w_Q_del=bd.w_Q_sym, E_del=bd.E_hi,
                      w_Q_lo=box_safe.w_Q_neg, E_lo=box_safe.E_neg,
                      w_Q_lo_del=bd.w_Q_neg, E_lo_del=bd.E_neg)


def corner_disturbance(box, N: int, dt_s: float) -> np.ndarray:
    """A harsh in-W trajectory: the per-step bound applied from t=0 until the energy
    budget is exhausted (the front-loaded extreme point of the polytope)."""
    w = np.zeros(N)
    if box.w_Q_sym <= 0:
        return w
    n_budget = box.E_hi / (box.w_Q_sym * dt_s)
    for t in range(N):
        if t + 1 <= n_budget:
            w[t] = box.w_Q_sym
        elif t < n_budget:
            w[t] = (n_budget - t) * box.w_Q_sym
    return w
