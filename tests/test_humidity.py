"""Hall humidity and dehumidification power (Round 5, reviewer #1 comment 2)."""

import numpy as np
import pytest

from encore.plant.humidity import (HumiditySpec, dehum_power,
                                   dew_from_humidity_ratio, headroom_gain,
                                   humidity_ratio, sat_pressure, supply_floor,
                                   tradeoff_curve)
from encore.plant.params import load_params


def test_saturation_pressure_matches_reference_points():
    """Magnus against reference tables, to within the 0.3 percent the module claims."""
    for T, p_ref in ((0.0, 611.2), (20.0, 2339.0), (30.0, 4247.0)):
        assert sat_pressure(T) == pytest.approx(p_ref, rel=3e-3)


def test_dew_point_round_trip():
    for T in (-20.0, -5.0, 5.0, 15.0, 22.0, 30.0):
        assert dew_from_humidity_ratio(humidity_ratio(T)) == pytest.approx(T, abs=1e-6)


def test_humidity_ratio_increases_with_dew_point():
    T = np.linspace(-10, 30, 41)
    assert np.all(np.diff(humidity_ratio(T)) > 0)


def test_drying_costs_power_and_never_credits_it():
    spec = HumiditySpec()
    assert dehum_power(spec, 22.0, 22.0) == pytest.approx(0.0)
    assert dehum_power(spec, 22.0, 16.0) > 0
    # a hall already drier than ambient needs no removal, and gets no refund
    assert dehum_power(spec, 10.0, 16.0) == pytest.approx(0.0)


def test_power_scales_with_makeup_airflow():
    a = dehum_power(HumiditySpec(m_dot_air=1.0), 24.0, 16.0)
    b = dehum_power(HumiditySpec(m_dot_air=2.0), 24.0, 16.0)
    assert b == pytest.approx(2.0 * a)


def test_floor_follows_the_hall_dew_point_until_the_equipment_limit():
    p = load_params()
    assert supply_floor(20.0, p.T_in_min, p.delta_cond) == pytest.approx(22.0)
    # below the knee the equipment limit takes over and drying stops helping
    knee = p.T_in_min - p.delta_cond
    assert supply_floor(knee - 3.0, p.T_in_min, p.delta_cond) == pytest.approx(p.T_in_min)


def test_headroom_gain_is_linear_then_saturates():
    p = load_params()
    ref = 24.0
    g1 = headroom_gain(p, 22.0, ref, p.T_in_min, p.delta_cond)
    g2 = headroom_gain(p, 20.0, ref, p.T_in_min, p.delta_cond)
    assert g2 == pytest.approx(2.0 * g1)                 # linear regime
    assert g1 == pytest.approx(2.0 * p.m_dot_max * p.cp)  # 2 K times the capacity rate
    knee = p.T_in_min - p.delta_cond
    deep = headroom_gain(p, knee - 5.0, ref, p.T_in_min, p.delta_cond)
    at_knee = headroom_gain(p, knee, ref, p.T_in_min, p.delta_cond)
    assert deep == pytest.approx(at_knee)                 # saturated


def test_tradeoff_curve_is_monotone_in_power_and_bounded_in_gain():
    p = load_params()
    spec = HumiditySpec()
    targets = np.arange(24.0, 12.0, -1.0)
    r = tradeoff_curve(p, spec, 24.0, targets)
    assert np.all(np.diff(r["P_dehum_W"]) >= -1e-9)       # drier costs more
    assert np.all(np.diff(r["headroom_gain_W"]) >= -1e-9)  # and never buys less
    assert r["headroom_gain_W"][0] == pytest.approx(0.0)   # undried is the reference


def test_hall_dryer_absorbs_the_outdoor_miss():
    """Above the setpoint an outdoor forecast miss must not move the floor.

    The dryer holds the hall dew point at the setpoint whenever the outdoor dew
    point is above it, so what reaches the coolant loop is the drying duty and
    not the miss. Below the setpoint the hall follows the weather and the miss
    passes through unchanged. The boundary case, where the forecast already sits
    at the setpoint, is read conservatively: the outdoor value is only known to be
    at or above the setpoint, so the hall is held there and no downward credit is
    taken.
    """
    from encore.market.dayrun import _hall_residual
    S = 16.0
    # forecast pinned at the setpoint: nothing passes through, either sign
    assert _hall_residual(S, +3.0, S) == 0.0
    assert _hall_residual(S, -3.0, S) == 0.0
    # forecast below the setpoint: the miss passes through, capped at the setpoint
    assert _hall_residual(12.0, 2.0, S) == pytest.approx(2.0)
    assert _hall_residual(12.0, 9.0, S) == pytest.approx(4.0)      # capped
    assert _hall_residual(12.0, -2.0, S) == pytest.approx(-2.0)
    # no dryer: everything passes through
    assert _hall_residual(20.0, 3.0, float("inf")) == pytest.approx(3.0)


def test_hall_dryer_never_lowers_the_floor_below_reality():
    """The clamp may only raise the dew point the loop is certified against.

    A residual that made the hall drier than it is would hand the envelope
    headroom the plant does not have.
    """
    from encore.market.dayrun import _hall_residual
    S = 16.0
    rng = np.random.default_rng(0)
    for _ in range(500):
        amb = float(rng.uniform(-5.0, 30.0))
        res = float(rng.normal(0.0, 3.0))
        fc = min(amb, S)                         # the hall dew the offer used
        truth = min(amb + res, S)                # what the hall actually holds
        used = fc + _hall_residual(fc, res, S)
        assert used >= truth - 1e-9, (
            f"amb={amb:.2f} res={res:.2f}: certified against {used:.3f} C but the "
            f"hall sits at {truth:.3f} C")
