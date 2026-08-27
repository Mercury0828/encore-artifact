"""The settled shortfall is capped at the obligation, as the rule is written.

An hour that draws more power than its baseline delivers negative reduction. Left
uncapped, its shortfall exceeds the obligation and the penalty exceeds what the
delivery clause bounds, which would make that bound a claim about a settlement
rule the experiments do not implement. The rebound energy is not lost delivery in
any case: it is already priced through the real-time term.
"""

import numpy as np
import pytest

from encore.market.settlement import settle_day

STEPS = 288
DT = 300.0


def _day(delivered_frac: float, q_kW: float = 100.0):
    """A day with one activated hour delivering `delivered_frac` of its obligation."""
    q = np.zeros(24)
    q[10] = q_kW * 1e3
    r = np.zeros(24)
    r[10] = 0.5
    P_base = np.full(STEPS, 3.0e5)
    P_cool = P_base.copy()
    sl = slice(10 * 12, 11 * 12)
    # deliver `delivered_frac` of r*q*3600 over the hour
    P_cool[sl] = P_base[sl] - delivered_frac * r[10] * q[10] * 3600.0 / (12 * DT)
    return settle_day(q, r, np.full(24, 50.0), P_cool, P_base,
                      np.full(STEPS, 20.0), np.full(STEPS, 60.0), dt_s=DT)


def test_full_delivery_has_no_shortfall():
    led = _day(1.0)
    assert led["shortfall_J"][10] == pytest.approx(0.0, abs=1e-6)


def test_partial_delivery_is_the_gap():
    led = _day(0.25)
    obligation = 0.5 * 100e3 * 3600.0
    assert led["shortfall_J"][10] == pytest.approx(0.75 * obligation, rel=1e-9)


def test_rebound_cannot_exceed_the_obligation():
    """Drawing far above baseline must not be charged more than was promised."""
    led = _day(-4.0)                      # four obligations' worth of extra draw
    obligation = 0.5 * 100e3 * 3600.0
    assert led["shortfall_J"][10] == pytest.approx(obligation, rel=1e-9)
    # and the penalty is exactly the bound the delivery clause names
    assert led["penalty_usd"] == pytest.approx(
        2.0 * 50.0 * obligation / 3.6e9, rel=1e-9)


def test_unactivated_hours_never_settle():
    led = _day(0.0)
    assert float(np.sum(led["shortfall_J"][:10])) == 0.0
    assert float(np.sum(led["shortfall_J"][11:])) == 0.0
