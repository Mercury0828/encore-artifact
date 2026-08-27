"""Two things the lifted program has to be able to say about a real plant.

The first is when inside the hour the call lands. The reported product places the
window at the hour boundary, and that is a choice, so the program has to be able
to place it anywhere and the paper has to report what the choice is worth.

The second is how far down the chiller plant can actually modulate. A rate
between zero and one unit's minimum is reachable only by cycling faster than
minimum on and off times allow, so the program has to be able to carry a floor
and the paper has to report what respecting it costs.
"""
import importlib
import os
from dataclasses import replace

import numpy as np
import pytest

from encore.envelope.geometry import max_q
from encore.envelope.reachability import EnvelopeSpec, activation_steps, build_lifted
from encore.market.offering import ready_state_for
from encore.plant.params import load_params


@pytest.fixture(scope="module")
def plant():
    return load_params()


@pytest.fixture(scope="module")
def x_ready(plant):
    return np.asarray(ready_state_for(plant, 8.0, 3), float)


def spec(**kw):
    return EnvelopeSpec(n_states=3, T_dew=8.0, T_wb=22.0, d_min=30.0, **kw)


def test_every_onset_that_fits_is_accepted(plant, x_ready):
    base = spec()
    m = activation_steps(base)
    for s in range(base.horizon_steps - m + 1):
        L = build_lifted(plant, replace(base, act_start=s), tube=None)
        assert np.isfinite(max_q(L, x_ready))


def test_an_onset_with_no_room_is_refused(plant):
    base = spec()
    m = activation_steps(base)
    with pytest.raises(ValueError, match="leaves no room"):
        build_lifted(plant, replace(base, act_start=base.horizon_steps - m + 1),
                     tube=None)


def test_the_hour_boundary_is_the_worst_onset(plant, x_ready):
    """A later call leaves more of the hour banked, so it can never certify less.

    This is what lets the reported product fix the window at the boundary and
    still carry a certificate that does not depend on the call time.
    """
    base = spec()
    m = activation_steps(base)
    depths = []
    for s in range(base.horizon_steps - m + 1):
        L = build_lifted(plant, replace(base, act_start=s), tube=None)
        depths.append(max_q(L, x_ready))
    assert depths[0] == min(depths)
    assert depths[0] == pytest.approx(min(depths), rel=1e-12)


def _depth_at_floor(plant, x_ready, frac):
    os.environ["ENCORE_REJ_FLOOR"] = str(frac)
    import encore.envelope.reachability as R
    importlib.reload(R)
    try:
        L = R.build_lifted(plant, R.EnvelopeSpec(n_states=3, T_dew=8.0, T_wb=22.0,
                                                 d_min=30.0), tube=None)
        return max_q(L, x_ready)
    finally:
        os.environ["ENCORE_REJ_FLOOR"] = "0.0"
        importlib.reload(R)


def test_turndown_floor_only_ever_costs_depth(plant, x_ready):
    depths = [_depth_at_floor(plant, x_ready, f)
              for f in (0.0, 0.02, 0.05, 0.10, 0.20)]
    assert all(a >= b - 1e-6 for a, b in zip(depths, depths[1:])), depths
    assert depths[0] > depths[-1], "a fifth of rated capacity has to bite"


def test_zero_floor_is_the_reported_construction(plant, x_ready):
    """The default has to leave the program byte-identical to the reported one."""
    L = build_lifted(plant, spec(), tube=None)
    assert _depth_at_floor(plant, x_ready, 0.0) == pytest.approx(max_q(L, x_ready))
