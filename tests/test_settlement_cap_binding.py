"""The ledger has to say when the shortfall cap bound, not only that it caps.

The delivery clause bounds a capped shortfall. An hour on which the cap binds is
an hour where the settled penalty and the bounded one are different quantities,
so the count has to leave the ledger with the numbers it belongs to.
"""
import numpy as np

from encore.market.settlement import J_PER_MWH, settle_day


def _ledger(delivered_frac: float, rebound_frac: float = 0.0) -> dict:
    """One activated hour at hour 0, delivering `delivered_frac` of what it owes.

    `rebound_frac` pushes the plant ABOVE its baseline, which is the only way
    the raw shortfall can exceed the obligation and the cap can bind.
    """
    steps_h = 12
    q = np.zeros(24)
    q[0] = 100e3
    r = np.zeros(24)
    r[0] = 0.5
    pi = np.full(24, 10.0)
    P_base = np.full(24 * steps_h, 500e3)
    P_cool = P_base.copy()
    # Deliver `delivered_frac` of the obligation over the hour, then optionally
    # draw above baseline for the rest of it.
    P_cool[:steps_h] = P_base[:steps_h] - q[0] * r[0] * delivered_frac
    if rebound_frac:
        P_cool[:steps_h] += q[0] * rebound_frac
    return settle_day(q, r, pi, P_cool, P_base, np.full(24 * steps_h, 20.0),
                      np.full(24 * steps_h, 60.0))


def test_cap_does_not_bind_on_a_partial_delivery():
    led = _ledger(delivered_frac=0.5)
    assert led["cap_binding_hours"] == 0
    assert led["shortfall_J"][0] > 0.0


def test_cap_does_not_bind_on_a_full_delivery():
    led = _ledger(delivered_frac=1.0)
    assert led["cap_binding_hours"] == 0
    assert led["shortfall_J"][0] <= 1e-6


def test_cap_binds_and_is_counted_when_the_hour_draws_above_baseline():
    """Drawing above baseline makes the raw shortfall exceed the obligation."""
    led = _ledger(delivered_frac=0.0, rebound_frac=2.0)
    assert led["cap_binding_hours"] == 1
    obligation = 0.5 * 100e3 * 3600.0
    assert led["shortfall_J"][0] == obligation


def test_capped_shortfall_never_exceeds_the_obligation():
    for frac in (-1.0, 0.0, 0.5, 1.0, 2.0):
        led = _ledger(delivered_frac=frac)
        assert led["shortfall_J"][0] <= 0.5 * 100e3 * 3600.0 + 1e-6


def test_penalty_matches_the_capped_shortfall():
    led = _ledger(delivered_frac=0.0, rebound_frac=2.0)
    expected = 2.0 * 10.0 * led["shortfall_J"][0] / J_PER_MWH
    assert abs(led["penalty_usd"] - expected) < 1e-9
