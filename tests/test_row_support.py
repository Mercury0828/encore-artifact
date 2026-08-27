"""Exactness of the per-row tube support function (Round 5, blocker B2).

The claim under test is that `TubeMargins.support` returns the true maximum of a
constraint row's deviation over the budget polytope and the initial-error ball,
not an upper bound on it. The decisive test solves the same maximization as an
explicit linear program and requires the two to agree.
"""

import numpy as np
import pytest
from scipy.optimize import linprog

from encore.envelope.geometry import max_q
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.plant.params import load_params
from encore.tighten.tube import build_tube, frac_knapsack, lqr_gain

N = 12
W_Q, E_BUD, E0 = 1.2e5, 2.4e8, 1.25
W_LO, W_LO_DEL = 0.5e5, 0.3e5
E_LO, E_LO_DEL = 1.2e8, 0.9e8


def _tube(n, w_lo=W_LO, w_lo_del=W_LO_DEL, e_lo=E_LO, e_lo_del=E_LO_DEL):
    p = load_params()
    return p, build_tube(p, n, N, w_Q=W_Q, w_D=3.0, K=lqr_gain(p, n),
                         E_budget=E_BUD, e0_K=E0,
                         w_Q_del=0.8e5, E_del=1.6e8,
                         w_Q_lo=w_lo, w_Q_lo_del=w_lo_del,
                         E_lo=e_lo, E_lo_del=e_lo_del)


def _brute_force(tb, terms, which="safe"):
    """max over (w, e_0) of the row functional, as an explicit LP.

    Variables: w_0..w_{N-1}, then the positive parts s_i = [w_i]_+ and the
    negative parts r_i = [w_i]_- that carry the two energy faces, then e_0 split
    into plus/minus parts. The LP is the literal definition of the support
    function over the polytope AS THE PAPER WRITES IT, both lower faces included,
    so agreement with `support` leaves no room for the greedy evaluation to be a
    heuristic and none for the set under test to be a narrower one than the
    theorem quantifies over.
    """
    n = tb.A_K.shape[0]
    w_Q = tb.w_Q if which == "safe" else tb.w_Q_del
    w_lo = tb.w_Q_lo if which == "safe" else tb.w_Q_lo_del
    nb = tb.n_budget if which == "safe" else tb.n_budget_del
    nb_lo = tb.n_budget_lo if which == "safe" else tb.n_budget_lo_del
    g0 = np.zeros(n)
    gw = np.zeros(N)
    for kind, t, idx, coef in terms:
        sel = np.zeros(n)
        if kind == "x":
            sel[idx] = 1.0
        else:
            sel = np.asarray(tb.K)[idx]
        g0 += coef * (sel @ np.linalg.matrix_power(tb.A_K, t))
        for i in range(t):
            g0_i = sel @ (np.linalg.matrix_power(tb.A_K, t - 1 - i)
                          @ np.asarray(tb.E_d)[:, 0])
            gw[i] += coef * float(g0_i)
    # maximize gw . w + g0 . e0  ->  minimize the negation.
    # s_i >= w_i and r_i >= -w_i, both nonnegative, make s and r the positive and
    # negative parts at the optimum, since each appears only in its own energy
    # face and is therefore pushed down.
    cols = 3 * N + 2 * n
    c = np.concatenate([-gw, np.zeros(2 * N), -g0, g0])
    A_ub = np.zeros((2 * N + 2, cols))
    b_ub = np.zeros(2 * N + 2)
    for i in range(N):
        A_ub[i, i], A_ub[i, N + i] = 1.0, -1.0            # w_i - s_i <= 0
        A_ub[N + i, i], A_ub[N + i, 2 * N + i] = -1.0, -1.0  # -w_i - r_i <= 0
    A_ub[2 * N, N:2 * N] = 1.0
    b_ub[2 * N] = nb * w_Q
    A_ub[2 * N + 1, 2 * N:3 * N] = 1.0
    b_ub[2 * N + 1] = (np.inf if not np.isfinite(nb_lo) else nb_lo * w_lo)
    keep = np.isfinite(b_ub)
    A_ub, b_ub = A_ub[keep], b_ub[keep]
    bounds = ([(-w_lo, w_Q)] * N + [(0, None)] * (2 * N) + [(0, E0)] * (2 * n))
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert r.status == 0
    return -r.fun


@pytest.mark.parametrize("n", [2, 3])
def test_single_state_term_matches_componentwise_array(n):
    """A row touching one state at one step is where the componentwise array is
    at its best: it must bound the exact value in both directions, and it must
    attain it in whichever direction the set is wider.

    The array carries absolute impulse magnitudes, so it cannot say which sign of
    the row is the binding one; it takes the larger of the two reaches. The exact
    support knows the sign, so it equals the array on that side and falls below
    it on the other."""
    _, tb = _tube(n)
    for t in range(N + 1):
        for j in range(n):
            up = tb.support([("x", t, j, 1.0)])
            down = tb.support([("x", t, j, -1.0)])
            assert up <= tb.M[t, j] + 1e-9
            assert down <= tb.M[t, j] + 1e-9
            assert max(up, down) == pytest.approx(tb.M[t, j], abs=1e-9)


@pytest.mark.parametrize("n", [2, 3])
def test_support_equals_explicit_lp(n):
    """The greedy support evaluation solves the LP exactly, on rows of every shape
    the envelope actually uses."""
    p, tb = _tube(n)
    rej = 0 if n == 2 else 1
    dt = p.dt_ctrl
    rows = [
        [("x", 7, 0, 1.0)],
        [("u", 5, 0, 1.0)],
        [("u", 5, 0, -1.0)],
        [("u", 6, 0, 1.0), ("x", 6, 1, -p.m_dot_max * p.cp)],
        [("u", 9, 0, 1.0), ("u", 8, 0, -1.0)],
        [("u", t, rej, dt / 3.8) for t in range(N)],
    ]
    if n == 3:
        rows.append([("u", 4, 0, 1.0), ("x", 4, 1, -50.0), ("x", 4, 2, 50.0)])
        rows.append([("x", N, j, v) for j, v in enumerate([0.3, -0.7, 1.1])])
    for terms in rows:
        for which in ("safe", "del"):
            got = tb.support(terms, which)
            want = _brute_force(tb, terms, which)
            assert got == pytest.approx(want, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("n", [2, 3])
def test_support_never_exceeds_legacy_sum(n):
    """The legacy per-component sum is a valid upper bound, so the exact value can
    only be smaller. A larger value would mean the old certificate was unsound."""
    _, tb = _tube(n)
    for t in range(1, N):
        exact = tb.support([("u", t, 0, 1.0), ("u", t - 1, 0, -1.0)])
        assert exact <= tb.ramp_margin(t) + 1e-9
    for ch in range(np.asarray(tb.K).shape[0]):
        for t in range(N + 1):
            assert tb.support([("u", t, ch, 1.0)]) <= tb.mu[t, ch] + 1e-9


@pytest.mark.parametrize("w_lo", [0.0, 0.4e5])
@pytest.mark.parametrize("nb_lo", [np.inf, 3.0])
def test_frac_knapsack_is_optimal_against_lp(w_lo, nb_lo):
    """The knapsack helper is the support function of the budget polytope."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = rng.normal(size=10)
        nb = float(rng.uniform(0.5, 12.0))
        got = frac_knapsack(c, W_Q, nb, w_lo, nb_lo)
        obj = np.concatenate([-c, np.zeros(20)])
        A = np.zeros((22, 30))
        b = np.zeros(22)
        for i in range(10):
            A[i, i], A[i, 10 + i] = 1.0, -1.0
            A[10 + i, i], A[10 + i, 20 + i] = -1.0, -1.0
        A[20, 10:20] = 1.0
        b[20] = nb * W_Q
        A[21, 20:] = 1.0
        b[21] = np.inf if not np.isfinite(nb_lo) else nb_lo * w_lo
        keep = np.isfinite(b)
        r = linprog(obj, A_ub=A[keep], b_ub=b[keep],
                    bounds=[(-w_lo, W_Q)] * 10 + [(0, None)] * 20,
                    method="highs")
        assert got == pytest.approx(-r.fun, rel=1e-9, abs=1e-6)


def test_frac_knapsack_charges_the_lower_face():
    """A negative coefficient is maximized at the lower face, not at zero.

    With w_lo = 0 the set is pinned at zero from below and the contribution is
    nothing. With a calibrated lower face the same coefficient pulls the
    disturbance down to -w_lo, which costs no positive-deviation energy, so the
    row is charged |c| * w_lo outright. A row that reads the coolant temperature
    with a negative sign, which is what the condensation floor does, is exactly
    this case, and it received a margin of zero before the face existed.
    """
    assert frac_knapsack([-1.0, -2.0], W_Q, 5.0) == 0.0
    assert frac_knapsack([-1.0, -2.0], W_Q, 5.0, 2.0e4) == pytest.approx(3.0 * 2.0e4)
    assert frac_knapsack([3.0, -2.0], W_Q, 1.0) == pytest.approx(3.0 * W_Q)
    assert frac_knapsack([3.0, -2.0], W_Q, 1.0, 2.0e4) == pytest.approx(
        3.0 * W_Q + 2.0 * 2.0e4)
    # The downward energy face curbs the downward side exactly as the upward one
    # curbs the upward side: one step at full amplitude, then nothing left.
    assert frac_knapsack([-1.0, -2.0], W_Q, 5.0, 2.0e4, 1.0) == pytest.approx(
        2.0 * 2.0e4)


def test_floor_row_gets_a_real_margin_once_the_face_is_calibrated():
    """The condensation floor row is unmargined while the set is pinned at zero.

    Its functional is u_ext,t - mc_max * T_w,t, whose disturbance coefficients on
    this plant are non-positive, because every impulse coefficient of the plant
    is non-negative and the row reads the coolant temperature with a negative
    sign. Under the one-sided set the greedy fill therefore returns the
    initial-error term alone and the row is tightened by nothing on the
    disturbance account, whatever the calibrated amplitude is.
    """
    p, pinned = _tube(3, w_lo=0.0, w_lo_del=0.0, e_lo=None, e_lo_del=None)
    _, calibrated = _tube(3)
    mc_max = p.m_dot_max * p.cp
    row = [("u", 8, 0, 1.0), ("x", 8, 1, -mc_max)]
    disturbance_only = [("x", 8, 1, -mc_max)]
    e0_part = float(np.abs(np.asarray([0.0, -mc_max, 0.0])
                           @ np.linalg.matrix_power(pinned.A_K, 8)) @ pinned.e0_vec)
    assert pinned.support(disturbance_only) == pytest.approx(e0_part, rel=1e-9)
    assert calibrated.support(disturbance_only) > e0_part * (1.0 + 1e-6)
    assert calibrated.support(row) > pinned.support(row)


def test_lower_face_is_enforced_by_containment():
    """A record outside the calibrated lower face is outside the set.

    Coverage measured with a containment test that skips a face is coverage of a
    larger set than the one the margins were computed from, which is how a
    certificate can read clean while the row it certifies carries no margin.
    """
    from encore.tighten.quantile_boxes import Box
    b = Box(w_Q_hi=1.0, E_hi=1.0, w_D_hi=1.0, w_Q_lo=0.5, E_lo=0.7)
    assert b.contains(0.5, 0.5, 0.5, 0.4, 0.6)
    assert not b.contains(0.5, 0.5, 0.5, 0.6, 0.6)
    assert not b.contains(0.5, 0.5, 0.5, 0.4, 0.8)
    assert Box(1.0, 1.0, 1.0).contains(0.5, 0.5, 0.5)
    assert not Box(1.0, 1.0, 1.0).contains(0.5, 0.5, 0.5, 0.1)


def test_exact_rows_is_inert_without_a_tube():
    """With no tube every margin is zero, so the flag must not move the envelope."""
    p = load_params()
    spec = EnvelopeSpec(n_states=3, T_dew=15.0, d_min=30.0, horizon_steps=N)
    x0 = np.array([70.0, 25.0, 22.0])
    a = max_q(build_lifted(p, spec, tube=None, exact_rows=False), x0)
    b = max_q(build_lifted(p, spec, tube=None, exact_rows=True), x0)
    assert a == pytest.approx(b)


def test_exact_rows_never_shrinks_the_envelope():
    """Loosening an over-tightened row can only widen the certified set."""
    p, tb = _tube(3)
    x0 = np.array([70.0, 25.0, 22.0])
    for dew in (5.0, 10.0, 15.0):
        spec = EnvelopeSpec(n_states=3, T_dew=dew, d_min=30.0, horizon_steps=N)
        legacy = max_q(build_lifted(p, spec, tube=tb, exact_rows=False), x0)
        exact = max_q(build_lifted(p, spec, tube=tb, exact_rows=True), x0)
        if np.isfinite(legacy):
            assert exact >= legacy - 1e-6
