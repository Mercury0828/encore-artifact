"""The delivery set has to sit inside the safety set on the pair actually issued.

Theorem 2 certifies the delivery rows against the safety set's error bound, which
is a statement about the two sets the offering hands the tightening, not about
the two nominal levels. The levels adapt on their own realized outcomes, so the
ordering eps_s < eps_d orders the sets only while both are frozen. These tests
pin the three things the repair rests on: that the check sees a crossing, that
`covering` produces a set containing both, and that widening the safety set is
what restores the inclusion.
"""
import numpy as np
import pytest

from encore.market.offering import nesting_ok
from encore.tighten.quantile_boxes import Box


def box(w_hi=100e3, E_hi=50e6, w_D=5.0, w_lo=90e3, E_lo=40e6):
    return Box(w_Q_hi=w_hi, E_hi=E_hi, w_D_hi=w_D, w_Q_lo=w_lo, E_lo=E_lo)


def test_the_nominal_ordering_passes():
    narrow = box(w_hi=80e3, E_hi=40e6, w_D=4.0, w_lo=70e3, E_lo=30e6)
    wide = box()
    assert nesting_ok(narrow, wide)


@pytest.mark.parametrize("kw", [{"w_hi": 120e3}, {"E_hi": 60e6}, {"w_D": 6.0},
                                {"w_lo": 95e3}, {"E_lo": 45e6}])
def test_a_crossing_on_any_single_face_is_caught(kw):
    """Every face carries the check, including the two downward ones."""
    assert not nesting_ok(box(**kw), box())


def test_covering_contains_both_and_restores_nesting():
    narrow = box(w_hi=120e3, w_D=6.0)          # crosses on two faces
    wide = box()
    assert not nesting_ok(narrow, wide)
    fixed = wide.covering(narrow)
    assert nesting_ok(narrow, fixed)
    # A superset of both, face by face, and no wider than it has to be.
    assert fixed.contains_box(narrow) and fixed.contains_box(wide)
    assert fixed.w_Q_hi == max(narrow.w_Q_hi, wide.w_Q_hi)
    assert fixed.w_D_hi == max(narrow.w_D_hi, wide.w_D_hi)


def test_covering_is_idempotent_when_nesting_already_holds():
    """The repair costs nothing on the hours that did not need it."""
    narrow = box(w_hi=80e3, E_hi=40e6, w_D=4.0, w_lo=70e3, E_lo=30e6)
    wide = box()
    fixed = wide.covering(narrow)
    for face in ("w_Q_hi", "E_hi", "w_D_hi", "w_Q_lo", "E_lo"):
        assert getattr(fixed, face) == getattr(wide, face)


def test_widening_never_narrows_the_safety_set():
    """The repair is paid for in depth, never in the safety statement.

    Whatever the delivery set does, the covering of the two contains the safety
    set, so every realization the safety set covered it still covers.
    """
    rng = np.random.default_rng(0)
    wide = box()
    for _ in range(200):
        narrow = box(w_hi=float(rng.uniform(40e3, 200e3)),
                     E_hi=float(rng.uniform(20e6, 100e6)),
                     w_D=float(rng.uniform(1.0, 12.0)),
                     w_lo=float(rng.uniform(30e3, 180e3)),
                     E_lo=float(rng.uniform(10e6, 90e6)))
        fixed = wide.covering(narrow)
        assert fixed.contains_box(wide)
        assert nesting_ok(narrow, fixed)
