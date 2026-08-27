"""Cyclic thermal fatigue and equipment cycling, for the lifetime accounting.

The settlement model prices hotspot time above a threshold, which is the standard
linear proxy for Arrhenius-type wear. Reviewer #2 asked for the second mechanism a
thermal engineer worries about, namely fatigue driven by the temperature swing
itself, and for the mechanical cost of cycling the cooling equipment. This module
supplies both from the same simulated traces, so no extra experiment is needed to
score a run.

Thermal fatigue
---------------
Damage is accumulated by rainflow counting (ASTM E1049) on the junction trace,
followed by Miner's rule with a Coffin-Manson life law,

.. math:: N_f(\\Delta T, T_m) = A\\,(\\Delta T)^{-m} \\exp\\!\\big(E_a / (k_B T_m)\\big),

which is the Norris-Landzberg form used for die-attach and solder-joint life. Only
ratios matter for the comparison the paper makes, so the pre-factor :math:`A` cancels
and every result is reported as damage relative to the non-participating plant.

Equipment cycling
-----------------
A chiller or pump start is a mechanical event with its own maintenance cost, and the
count is read directly from the cooling-power trace by hysteresis, so the same run
that produces revenue also produces its cycling bill. The cost per start is a site
quantity, so it is carried as a coefficient and swept rather than asserted.
"""

from __future__ import annotations

import numpy as np

K_B_EV = 8.617333262e-5          # Boltzmann constant [eV/K]
COFFIN_MANSON_M = 2.5            # [est] solder/die-attach exponent, standard range 1.9-2.7
ACTIVATION_EV = 0.123            # [est] Norris-Landzberg activation energy for SnAgCu
DT_REF_K = 10.0                  # reference swing, so damage is O(1) per reference cycle


def _turning_points(x: np.ndarray) -> np.ndarray:
    """Alternating peaks and valleys, with plateaus collapsed."""
    x = np.asarray(x, dtype=float)
    v = [x[0]]
    for y in x[1:]:
        if y != v[-1]:
            v.append(y)
    if len(v) < 3:
        return np.asarray(v, dtype=float)
    out = [v[0]]
    for a, b, c in zip(v, v[1:], v[2:]):
        if (b - a) * (c - b) < 0:
            out.append(b)
    out.append(v[-1])
    return np.asarray(out, dtype=float)


def _extract(tp):
    """ASTM E1049 three-point reduction. Returns (closed cycles, residual stack)."""
    out, stack = [], []
    for v in tp:
        stack.append(v)
        while len(stack) >= 3:
            a, b, c = stack[-3], stack[-2], stack[-1]
            if abs(b - a) > abs(c - b):
                break
            out.append((abs(b - a), (a + b) / 2.0, 1.0))
            del stack[-3:-1]              # remove a and b, keep c
    return out, stack


def rainflow(x: np.ndarray) -> list[tuple[float, float, float]]:
    """Rainflow cycle count of a trace, as (range, mean, count) triples.

    ASTM E1049 simplified rainflow for a repeating history (the standard choice for
    periodic loading, and a hall repeats its operating day). The turning-point
    sequence is rotated to begin at its largest peak, which makes the reduction close
    exactly and guarantees that the full peak-to-valley swing is counted as a cycle
    rather than lost to the residual. Ranges are in the units of `x`.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return []
    tp = _turning_points(x)
    if tp.size < 3:
        return []
    tp = np.roll(tp, -int(np.argmax(tp)))
    tp = _turning_points(np.append(tp, tp[0]))   # close, then clean the seam
    out, left = _extract(tp)
    out += [(abs(b - a), (a + b) / 2.0, 0.5)
            for a, b in zip(left[:-1], left[1:]) if abs(b - a) > 0.0]
    return out


def cycles_to_failure(dT: float, T_mean_C: float, m: float = COFFIN_MANSON_M,
                      Ea: float = ACTIVATION_EV) -> float:
    """Norris-Landzberg cycles to failure, up to the pre-factor A."""
    if dT <= 0.0:
        return np.inf
    T_m = max(T_mean_C + 273.15, 1.0)
    return (dT / DT_REF_K) ** (-m) * np.exp(Ea / (K_B_EV * T_m))


def fatigue_damage(T_j: np.ndarray, m: float = COFFIN_MANSON_M,
                   Ea: float = ACTIVATION_EV) -> dict:
    """Miner's-rule damage of one junction trace, in reference-cycle units.

    The value is dimensionless and only comparable across runs of the same trace
    length, which is how every caller uses it.
    """
    cyc = rainflow(np.asarray(T_j, dtype=float))
    dmg = 0.0
    ranges = []
    for r, mu, n in cyc:
        if r <= 1e-9:
            continue
        ranges.append(r)
        dmg += n / cycles_to_failure(r, mu, m, Ea)
    ranges = np.array(ranges) if ranges else np.zeros(1)
    return {"damage": float(dmg),
            "n_cycles": float(sum(n for _, _, n in cyc)),
            "dT_max_K": float(ranges.max()),
            "dT_mean_K": float(ranges.mean()),
            "dT_p95_K": float(np.quantile(ranges, 0.95))}


def equipment_starts(P_cool_W: np.ndarray, frac_on: float = 0.15,
                     hysteresis: float = 0.05,
                     P_ref_W: float | None = None) -> int:
    """Chiller and pump starts in one trace, counted by hysteresis on cooling power.

    A start is a rising crossing of `frac_on` of the reference power, and the
    machine is not counted as started again until it has fallen below
    `frac_on - hysteresis` of it.

    `P_ref_W` must be a scale the compared arms share, and the baseline cooling
    draw is the natural one. Falling back on each trace's own range, as this did
    before, makes the threshold mean a different number of watts for every arm:
    an arm that offers deeper has a wider range, so the same relative threshold
    sits higher, and the start counts stop being comparable across exactly the
    comparison the lifetime table makes.
    """
    P = np.asarray(P_cool_W, dtype=float)
    if P.size == 0:
        return 0
    lo = 0.0 if P_ref_W is not None else float(P.min())
    hi = float(P_ref_W) if P_ref_W is not None else float(P.max())
    if hi - lo < 1e-9:
        return 0
    z = (P - lo) / (hi - lo)
    on_hi, on_lo = frac_on, max(0.0, frac_on - hysteresis)
    starts, running = 0, z[0] >= on_hi
    for v in z[1:]:
        if not running and v >= on_hi:
            starts += 1
            running = True
        elif running and v < on_lo:
            running = False
    return starts


def lifetime_summary(damage_per_day: float, damage_per_day_idle: float,
                     years: float = 10.0, days_per_year: float = 365.0) -> dict:
    """Accumulated fatigue over a multi-year horizon, against the idle plant.

    Miner's rule is linear in the number of days, so the horizon enters as a factor
    and the informative number is the ratio, which is the fraction of design life the
    participation consumes relative to not participating.
    """
    tot = damage_per_day * years * days_per_year
    tot_idle = damage_per_day_idle * years * days_per_year
    ratio = tot / tot_idle if tot_idle > 0 else np.inf
    return {"years": years, "damage_total": tot, "damage_total_idle": tot_idle,
            "damage_ratio": float(ratio),
            "life_fraction_delta": float(ratio - 1.0)}
