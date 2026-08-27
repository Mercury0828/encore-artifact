"""Hall humidity, dehumidification power, and what they do to the envelope.

Why this module exists (Round 5)
--------------------------------
The first submission took the ambient dew point as the hall dew point and treated
it as exogenous. A reviewer asked three questions that the model could not
answer: what the dehumidification equipment does, how its electricity draw is
represented, and how it moves the computed flexibility envelope.

Representing it changes the character of the constraint. The anti-condensation
floor is

    vartheta(c) = max{ vartheta_min , T_dew_in + delta_c } ,

and once the hall dew point T_dew_in is something equipment controls rather than
something weather dictates, the floor becomes a variable the operator can buy
down. Every kelvin of dew-point reduction lowers the floor by a kelvin, and while
the floor sits above the equipment limit that kelvin converts directly into
extraction headroom:

    d(u_ext_max) / d(T_dew_in) = - m_dot_max * c_p .

Against that stands the electricity the drying costs. The two together make a
trade-off curve rather than a fixed boundary, which is the object this module
computes.

Model
-----
Moisture enters with makeup and infiltration air at rate m_dot_air. Holding the
hall at T_dew_in while the outside sits at T_dew_amb means condensing the
difference in humidity ratio:

    Q_lat = m_dot_air * h_fg * [ w(T_dew_amb) - w(T_dew_in) ]_+
    P_dehum = Q_lat / COP_lat

with the humidity ratio w obtained from the dew point through the saturation
pressure. Sensible cooling of the same airstream is already carried by the
facility loop and is not double counted here.

The saturation pressure uses the Magnus form in the Alduchov and Eskridge
coefficients, which track reference tables to within 0.3 percent over the -40 to
+50 C range this study spans. That is far below the uncertainty in the makeup
airflow, which is the parameter the results are reported against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

P_ATM = 101325.0          # Pa
H_FG = 2.45e6             # J/kg, latent heat of vaporisation near room temperature
EPS_MW = 0.62198          # ratio of molar masses, water to dry air


def sat_pressure(T_C):
    """Saturation vapour pressure over water [Pa] (Magnus)."""
    T = np.asarray(T_C, dtype=float)
    return 610.94 * np.exp(17.625 * T / (T + 243.04))


def humidity_ratio(T_dew_C, p_atm: float = P_ATM):
    """Humidity ratio [kg water / kg dry air] of air at a given dew point."""
    pv = sat_pressure(T_dew_C)
    pv = np.minimum(pv, 0.99 * p_atm)
    return EPS_MW * pv / (p_atm - pv)


def dew_from_humidity_ratio(w, p_atm: float = P_ATM):
    """Inverse of `humidity_ratio`: the dew point that gives ratio w [degC]."""
    w = np.maximum(np.asarray(w, dtype=float), 1e-12)
    pv = w * p_atm / (EPS_MW + w)
    z = np.log(np.maximum(pv, 1e-6) / 610.94)
    return 243.04 * z / (17.625 - z)


@dataclass(frozen=True)
class HumiditySpec:
    """Air-side parameters of the hall.

    m_dot_air is the makeup and infiltration airflow that carries moisture in. A
    direct-to-chip hall recirculates most of its air, so this is small compared
    with an air-cooled facility; it is the quantity a commissioning test would
    measure, and every result here is reported against a sweep of it.

    cop_lat is the coefficient of performance of the moisture removal path,
    whether that is a cooling coil below dew point or a dedicated unit.
    """

    m_dot_air: float = 1.2        # kg/s of outside air per MW of IT load
    cop_lat: float = 3.0          # latent coefficient of performance
    p_atm: float = P_ATM


def latent_load(spec: HumiditySpec, T_dew_amb, T_dew_in):
    """Moisture removal duty [W] needed to hold the hall at T_dew_in."""
    dw = humidity_ratio(T_dew_amb, spec.p_atm) - humidity_ratio(T_dew_in, spec.p_atm)
    return spec.m_dot_air * H_FG * np.maximum(dw, 0.0)


def dehum_power(spec: HumiditySpec, T_dew_amb, T_dew_in):
    """Electric draw of the dehumidification path [W]."""
    return latent_load(spec, T_dew_amb, T_dew_in) / spec.cop_lat


def supply_floor(T_dew_in, T_in_min: float, delta_c: float):
    """The anti-condensation floor, as a function of the hall dew point."""
    return np.maximum(T_in_min, np.asarray(T_dew_in, dtype=float) + delta_c)


def headroom_gain(p, T_dew_in, T_dew_ref, T_in_min: float, delta_c: float):
    """Extra extraction headroom [W] bought by drying the hall from a reference.

    Zero once the floor has reached the equipment limit, because drying further
    buys nothing the equipment can use.
    """
    f0 = supply_floor(T_dew_ref, T_in_min, delta_c)
    f1 = supply_floor(T_dew_in, T_in_min, delta_c)
    return p.m_dot_max * p.cp * np.maximum(f0 - f1, 0.0)


def tradeoff_curve(p, spec: HumiditySpec, T_dew_amb: float, T_dew_targets,
                   T_in_min: float | None = None, delta_c: float | None = None):
    """Dehumidification power against extraction headroom, over target dew points.

    Returns a dict of arrays keyed by target dew point, power, floor, headroom
    gain, and the marginal exchange rate. The reference is the undried hall,
    whose dew point equals the ambient one.
    """
    T_in_min = p.T_in_min if T_in_min is None else T_in_min
    delta_c = p.delta_cond if delta_c is None else delta_c
    T = np.asarray(T_dew_targets, dtype=float)
    P = dehum_power(spec, T_dew_amb, T)
    floor = supply_floor(T, T_in_min, delta_c)
    gain = headroom_gain(p, T, T_dew_amb, T_in_min, delta_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(P > 0, gain / P, np.nan)
    return {"T_dew_in_C": T, "P_dehum_W": P, "floor_C": floor,
            "headroom_gain_W": gain, "W_headroom_per_W_dehum": rate}
