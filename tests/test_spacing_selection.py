"""The commitment-spacing rule must be the exact one, not the greedy one.

Choosing non-adjacent hours of a day to maximise value is maximum-weight
independent set on a path. Taking hours in descending value is the usual
heuristic and it loses money on the shapes where one expensive hour sits between
two cheaper ones. The day has twenty-four hours, so the exact recursion is free
and there is no reason to approximate. These tests pin the exact value against
brute force and pin the two properties the certificate relies on.
"""
import itertools
import random

import pytest

from encore.market.offering import SPACING_STATS, HourPlan, _space_by_value


def plans(hours, values):
    return [HourPlan(hour=h, q_W=1.0, F_W=1.0, spec=None, tube=None,
                     x_ready=None, expected_value_usd=v)
            for h, v in zip(hours, values)]


def brute_force(hours, values):
    best = 0.0
    for r in range(len(hours) + 1):
        for pick in itertools.combinations(range(len(hours)), r):
            chosen = [hours[i] for i in pick]
            if any(b - a == 1 for a, b in zip(chosen, chosen[1:])):
                continue
            best = max(best, sum(values[i] for i in pick))
    return best


def value_of(hours, values, kept):
    return sum(v for h, v in zip(hours, values) if h in kept)


@pytest.mark.parametrize("trial", range(60))
def test_matches_brute_force(trial):
    rng = random.Random(trial)
    n = rng.randint(0, 9)
    hours = sorted(rng.sample(range(24), n))
    values = [round(rng.uniform(0.01, 5.0), 3) for _ in hours]
    kept = _space_by_value(plans(hours, values))
    assert value_of(hours, values, kept) == pytest.approx(
        brute_force(hours, values), abs=1e-9)


@pytest.mark.parametrize("trial", range(40))
def test_selection_is_always_spaced(trial):
    rng = random.Random(10_000 + trial)
    hours = sorted(rng.sample(range(24), rng.randint(0, 12)))
    values = [rng.uniform(0.01, 5.0) for _ in hours]
    kept = _space_by_value(plans(hours, values))
    assert not any(h + 1 in kept for h in kept)
    assert kept <= set(hours)


def test_beats_greedy_on_the_shape_that_defeats_it():
    """One expensive hour between two cheaper ones: greedy takes it and loses."""
    hours, values = [3, 4, 5], [0.9, 1.0, 0.9]
    kept = _space_by_value(plans(hours, values))
    assert kept == {3, 5}
    assert value_of(hours, values, kept) == pytest.approx(1.8)


def test_ties_keep_the_earlier_hour():
    hours, values = [7, 9], [1.0, 1.0]
    assert _space_by_value(plans(hours, values)) == {7, 9}
    hours, values = [7, 8], [1.0, 1.0]
    assert _space_by_value(plans(hours, values)) == {7}


def test_zero_depth_hours_are_not_candidates():
    ps = plans([1, 2, 3], [5.0, 5.0, 5.0])
    ps[1].q_W = 0.0
    assert _space_by_value(ps) == {1, 3}


def test_disagreements_are_counted():
    """The manuscript reports how often the two rules differ, so it is measured."""
    before = dict(SPACING_STATS)
    _space_by_value(plans([3, 4, 5], [0.9, 1.0, 0.9]))
    assert SPACING_STATS["days"] == before["days"] + 1
    assert SPACING_STATS["disagreements"] == before["disagreements"] + 1
    assert SPACING_STATS["value_gain_usd"] > before["value_gain_usd"]
