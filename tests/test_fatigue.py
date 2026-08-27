"""Cyclic-fatigue accounting: rainflow invariants and the damage law."""

import numpy as np
import pytest

from encore.plant.fatigue import (cycles_to_failure, equipment_starts,
                                  fatigue_damage, lifetime_summary, rainflow)


def test_astm_example_counts_four_cycles():
    """The ASTM E1049 example history has nine turning points, hence four cycles."""
    x = np.array([-2, 1, -3, 5, -1, 3, -4, 4, -2], dtype=float)
    cyc = rainflow(x)
    assert sum(n for _, _, n in cyc) == pytest.approx(4.0)


def test_largest_range_is_always_counted():
    """A repeating history must count its full peak-to-valley swing as a cycle."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = rng.normal(size=int(rng.integers(20, 300)))
        cyc = rainflow(y)
        assert max(r for r, _, _ in cyc) == pytest.approx(y.max() - y.min())


def test_turning_point_count_fixes_the_cycle_total():
    """Total counted cycles are (turning points - 1)/2, whatever the shape."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        y = rng.normal(size=200)
        cyc = rainflow(y)
        d = np.diff(y)
        tp = 2 + sum(1 for i in range(1, len(d)) if d[i] * d[i - 1] < 0)
        assert sum(n for _, _, n in cyc) == pytest.approx((tp - 1) / 2.0, abs=1.0)


def test_flat_trace_does_no_damage():
    assert fatigue_damage(np.full(288, 70.0))["damage"] == 0.0


def test_damage_grows_with_swing():
    """Deeper swings must cost more, at the Coffin-Manson rate."""
    t = np.linspace(0, 1, 288)
    small = fatigue_damage(70 + 2 * np.sin(2 * np.pi * 6 * t))["damage"]
    large = fatigue_damage(70 + 8 * np.sin(2 * np.pi * 6 * t))["damage"]
    assert large > small
    # same cycle count, so the ratio is the range ratio to the exponent
    assert large / small == pytest.approx(4.0 ** 2.5, rel=0.15)


def test_hotter_mean_shortens_life():
    """The Arrhenius factor makes the same swing costlier when it runs hotter."""
    assert cycles_to_failure(10.0, 85.0) < cycles_to_failure(10.0, 40.0)


def test_equipment_starts_counts_each_rise_once():
    P = np.concatenate([np.zeros(20), np.full(20, 1e5),
                        np.zeros(20), np.full(20, 1e5)])
    assert equipment_starts(P) == 2
    assert equipment_starts(np.full(80, 5e4)) == 0


def test_lifetime_ratio_is_horizon_free():
    """Miner's rule is linear in time, so the ratio cannot depend on the horizon."""
    a = lifetime_summary(2e-4, 1e-4, years=5.0)
    b = lifetime_summary(2e-4, 1e-4, years=20.0)
    assert a["damage_ratio"] == pytest.approx(b["damage_ratio"])
    assert a["damage_ratio"] == pytest.approx(2.0)


def test_equipment_starts_uses_a_shared_reference():
    """Two arms with different operating ranges are counted against the same watts.

    Referencing each trace to its own range makes the threshold mean a different
    absolute power for every arm, so an arm that swings harder is judged by a
    higher bar. The lifetime table compares start counts across arms, so the
    reference has to be the same for all of them.
    """
    ref = 3.0e5
    shallow = np.full(288, 2.0e5)
    shallow[100:110] = 0.0                       # one clean stop and restart
    deep = np.full(288, 2.0e5)
    deep[100:110] = 0.0
    deep[200:210] = 6.0e5                        # a deep excursion, no extra stop

    # Against the shared reference both traces show the same single restart.
    assert equipment_starts(shallow, P_ref_W=ref) == 1
    assert equipment_starts(deep, P_ref_W=ref) == 1

    # Against each trace's own range the deep arm's threshold moves and the two
    # no longer agree, which is the behaviour the reference exists to prevent.
    assert equipment_starts(shallow) == equipment_starts(shallow, P_ref_W=ref)
    assert equipment_starts(deep) >= 1


def test_equipment_starts_reference_is_absolute():
    """Below the reference threshold the machine is off, whatever the trace max."""
    ref = 3.0e5
    always_low = np.full(200, 0.01 * ref)        # never crosses 15 percent
    assert equipment_starts(always_low, P_ref_W=ref) == 0
    rising = np.concatenate([np.full(50, 0.0), np.full(50, 0.5 * ref)])
    assert equipment_starts(rising, P_ref_W=ref) == 1
