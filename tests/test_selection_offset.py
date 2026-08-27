"""What the selection offset's update actually controls.

Proposition 5(c) states a bound on the miscoverage rate *pooled over committed
hours*. Telescoping a step that moves on the day's miss rate does not give that
bound: it gives the unweighted mean of daily rates, and the two agree only when
every day commits the same number of hours. On this replay a day commits between
one and six, so they do not agree.

These tests pin the step to the count form, which is the net effect of one unit
step per committed hour and therefore telescopes to the pooled rate.
"""
import numpy as np
import pytest

from encore.tighten.mondrian import AdaptiveMondrianBoxes


class Recorder(AdaptiveMondrianBoxes):
    """An offset that is told directly which committed hours missed.

    Only the update arithmetic is under test, so the covering test is replaced
    by a supplied outcome and nothing else about the class changes.
    """

    def __init__(self, eps, gamma_sel, delta_max=0.6):
        self.gamma_sel = float(gamma_sel)
        self.eps = float(eps)
        self.delta = 0.0
        self.delta_trace = []
        self._delta_max = float(delta_max)
        self._delta_issued = None
        self.delta_saturated_hi = 0
        self.delta_saturated_lo = 0
        self.delta_steps = 0

    def day(self, n, misses):
        raw = self.delta + self.gamma_sel * (misses - self.eps * n)
        self._delta_issued = self.delta
        self.delta = float(np.clip(raw, 0.0, self._delta_max))
        self.delta_steps += 1
        if raw > self._delta_max:
            self.delta_saturated_hi += 1
        elif raw < 0.0:
            self.delta_saturated_lo += 1
        return self.delta


def test_a_day_counts_for_the_hours_it_committed():
    """Six committed hours move the offset six times as far as one does."""
    one = Recorder(eps=0.3, gamma_sel=0.2, delta_max=1e9)
    six = Recorder(eps=0.3, gamma_sel=0.2, delta_max=1e9)
    one.day(n=1, misses=1)
    six.day(n=6, misses=6)
    assert six.delta == pytest.approx(6 * one.delta)


def test_the_rate_form_would_have_weighted_them_equally():
    """The form this replaced cannot separate those two days at all."""
    rate_step = lambda n, m, eps=0.3: 0.2 * (m / n - eps)
    assert rate_step(1, 1) == pytest.approx(rate_step(6, 6))


def test_telescoping_lands_on_the_pooled_rate():
    """Interior steps sum to the pooled miss count minus its budget.

    delta_D - delta_0 = beta * sum_d (m_d - eps * n_d)
                      = beta * (sum m) - beta * eps * (sum n),
    so bounding the left side bounds |pooled - eps| by delta_max / (beta * N).
    """
    rng = np.random.default_rng(0)
    # Both clips break telescoping, not only the upper one, so the offset is
    # started high enough that neither binds over the horizon.
    r = Recorder(eps=0.3, gamma_sel=0.02, delta_max=1e9)
    r.delta = 50.0
    start = r.delta
    tot_n = tot_m = 0
    for _ in range(400):
        n = int(rng.integers(1, 7))
        m = int(rng.binomial(n, 0.3))
        tot_n += n
        tot_m += m
        r.day(n=n, misses=m)
    lhs = r.delta - start
    rhs = r.gamma_sel * (tot_m - r.eps * tot_n)
    assert lhs == pytest.approx(rhs, abs=1e-9)
    pooled = tot_m / tot_n
    assert abs(pooled - r.eps) <= abs(lhs) / (r.gamma_sel * tot_n) + 1e-12


def test_saturation_is_counted_rather_than_assumed():
    """The bound holds while the offset is interior, so the clip is recorded."""
    r = Recorder(eps=0.3, gamma_sel=0.2, delta_max=0.5)
    for _ in range(20):
        r.day(n=6, misses=6)             # drives it hard into the upper clip
    assert r.delta == pytest.approx(0.5)
    assert r.delta_saturated_hi > 0
    assert r.delta_steps == 20
    r2 = Recorder(eps=0.3, gamma_sel=0.2, delta_max=0.5)
    for _ in range(20):
        r2.day(n=6, misses=0)            # and into the lower one
    assert r2.delta == pytest.approx(0.0)
    assert r2.delta_saturated_lo > 0


def test_a_day_with_no_committed_hour_does_not_move_it():
    r = Recorder(eps=0.3, gamma_sel=0.2)
    r.day(n=1, misses=1)
    before = r.delta
    r.day(n=0, misses=0)
    assert r.delta == pytest.approx(before)


class _Verdict:
    """A box whose membership answer is supplied rather than computed."""

    def __init__(self, inside):
        self.inside = bool(inside)

    def contains(self, *_args):
        return self.inside


def _drive(cal, days, monkeypatch):
    """Run the real update through a scripted sequence of (n, misses)."""
    state = {"inside": True}
    monkeypatch.setattr(cal, "_box_at_level",
                        lambda *a, **k: _Verdict(state["inside"]))
    tot_n = tot_m = 0
    for n, m in days:
        # The covered hours are fed first, then the missing ones, so the
        # method's own count of misses is what the script asked for.
        state["inside"] = True
        if n - m:
            cal.update_selection([0] * (n - m), [[0.0] * cal.n_faces] * (n - m))
        state["inside"] = False
        if m:
            cal.update_selection([0] * m, [[0.0] * cal.n_faces] * m)
        tot_n += n
        tot_m += m
    return tot_n, tot_m


def _real(eps=0.3, gamma_sel=0.2):
    """A calibrator built the way the replay builds one."""
    from test_mondrian import _draw, _feats
    rng = np.random.default_rng(3)
    hods = np.tile(np.arange(24), 40)
    X, Y = _feats(hods), _draw(rng, len(hods))
    return AdaptiveMondrianBoxes(X, Y, eps=eps, n_blocks=6, gamma=0.2,
                                 gamma_sel=gamma_sel)


def test_the_clipped_identity_of_proposition_5c_holds_on_the_real_update(
        monkeypatch):
    """beta*(M - eps*N) <= delta_bar + excess_hi, clip or no clip.

    The proposition no longer assumes the offset stays interior. It carries the
    upper clip's total removal, and this is the identity that carries it:

        delta_end - delta_0 = beta*(M - eps*N) + sum_d c_d,
        -sum_d c_d = excess_hi - excess_lo,

    so the accumulators the run reports are exactly the residual the bound
    needs. A run that clipped and did not record it would fail here.
    """
    cal = _real()
    start = cal.delta
    rng = np.random.default_rng(7)
    days = [(int(n), int(rng.binomial(n, 0.6)))
            for n in rng.integers(1, 7, size=200)]
    tot_n, tot_m = _drive(cal, days, monkeypatch)

    # The clip did fire, which is the case the old statement could not cover.
    assert cal.delta_saturated_hi > 0
    assert cal.delta_clip_excess_hi > 0.0

    beta = cal.gamma_sel
    moved = cal.delta - start
    residual = cal.delta_clip_excess_hi - cal.delta_clip_excess_lo
    assert moved == pytest.approx(beta * (tot_m - cal.eps * tot_n) - residual,
                                  abs=1e-9)
    assert (beta * (tot_m - cal.eps * tot_n)
            <= cal._delta_max + cal.delta_clip_excess_hi + 1e-9)


def test_the_lower_clip_alone_leaves_the_bound_valid(monkeypatch):
    """Covering better than budget drives the lower clip and never the bound."""
    cal = _real()
    tot_n, tot_m = _drive(cal, [(6, 0)] * 30, monkeypatch)
    assert cal.delta_saturated_lo > 0
    assert cal.delta_clip_excess_hi == 0.0
    assert (cal.gamma_sel * (tot_m - cal.eps * tot_n)
            <= cal._delta_max + cal.delta_clip_excess_hi)


def test_a_fresh_copy_inherits_no_clip_history():
    """Each seed is its own facility, so its diagnostics start at zero.

    The counters are zero on the fitted base today because nothing steps it.
    Resetting them in `fresh` means a copy cannot inherit another history's
    counts if that ever changes, which would silently double the pooled U that
    Proposition 5(c) carries.
    """
    from encore.tighten.provider import fresh

    base = _real()
    base.delta_steps = 7
    base.delta_saturated_hi = 3
    base.delta_clip_excess_hi = 1.5
    base.delta_committed_hours = 40
    base.delta_misses = 9

    out = fresh(base)
    assert out.delta_steps == 0
    assert out.delta_saturated_hi == 0
    assert out.delta_clip_excess_hi == 0.0
    assert out.delta_committed_hours == 0
    assert out.delta_misses == 0
    # and the parent is untouched
    assert base.delta_steps == 7
