"""The start premise as an operating rule, not a settlement adjustment.

Theorem 2 is conditional on the hour starting inside the design ball or on the
committed depth being certifiable from the carried state. `run_day` can enforce
that condition at activation, and enforcing it has to do three things: decline
exactly the hours that fail both sufficient forms, decline nothing when it is
switched off, and let the decision reach the rest of the day, because a declined
hour runs unoffered and hands a different state to every hour after it.
"""
import numpy as np
import pytest

from encore.envelope.reachability import EnvelopeSpec
from encore.market.dayrun import run_day
from encore.market.offering import HourPlan, ready_state_for
from encore.plant.params import load_params
from encore.tighten.tube import lqr_gain


@pytest.fixture(scope="module")
def plant():
    return load_params()


@pytest.fixture(scope="module")
def gain(plant):
    return lqr_gain(plant, n_states=3)


def _plans(plant, q_kW=40.0):
    spec = EnvelopeSpec(n_states=3, T_dew=8.0, T_wb=22.0, d_min=30.0)
    x_ready = np.asarray(ready_state_for(plant, 8.0, 3), float)
    return [HourPlan(hour=h, q_W=q_kW * 1e3, F_W=q_kW * 1e3, spec=spec,
                     tube=None, x_ready=x_ready, expected_value_usd=1.0)
            for h in range(24)]


def _day(rng):
    w = rng.normal(0.0, 12e3, size=(24, 12))
    dew = rng.normal(0.0, 0.5, size=24)
    return w, dew


def test_switched_off_declines_nothing(plant, gain):
    plans = _plans(plant)
    w, dew = _day(np.random.default_rng(0))
    run = run_day(plant, plans, np.ones(24, bool), w, dew, gain)
    assert run["declined_hours"] == []


def test_a_zero_ball_declines_at_least_as_much_as_a_wide_one(plant, gain):
    """The rule is monotone in the ball: a tighter premise declines more hours."""
    plans = _plans(plant)
    w, dew = _day(np.random.default_rng(1))
    act = np.ones(24, bool)
    tight = run_day(plant, plans, act, w, dew, gain, premise_ball=0.0)
    wide = run_day(plant, plans, act, w, dew, gain, premise_ball=50.0)
    assert set(wide["declined_hours"]) <= set(tight["declined_hours"])


def test_a_declined_hour_carries_no_obligation_and_changes_the_rest_of_the_day(
        plant, gain):
    """Declining is an operating decision, so its effect outlives its own hour."""
    plans = _plans(plant, q_kW=70.0)
    w, dew = _day(np.random.default_rng(2))
    act = np.ones(24, bool)
    off = run_day(plant, plans, act, w, dew, gain)
    on = run_day(plant, plans, act, w, dew, gain, premise_ball=0.0)
    if not on["declined_hours"]:
        pytest.skip("this draw meets the premise everywhere")
    first = min(on["declined_hours"])
    # The declined hour is run as an unoffered hour, so the two trajectories
    # separate from that hour onward and agree before it.
    steps = off["P_cool_W"].size // 24
    assert np.allclose(off["P_cool_W"][: first * steps],
                       on["P_cool_W"][: first * steps])
    assert not np.allclose(off["P_cool_W"][first * steps:],
                           on["P_cool_W"][first * steps:])


def test_the_ball_form_alone_can_clear_an_hour(plant, gain):
    """A wide enough ball clears every hour without consulting the second form."""
    plans = _plans(plant)
    w, dew = _day(np.random.default_rng(3))
    run = run_day(plant, plans, np.ones(24, bool), w, dew, gain,
                  premise_ball=1e6)
    assert run["declined_hours"] == []
