"""B11 — a two-stage stochastic bid, solved by sample average approximation.

Reviewer #2 asked for a comparison against the bidding formulation the flexibility
literature uses, in which the bid is the first-stage variable and the dispatch is
recourse. This module implements exactly that, on the same plant, the same product,
the same prices, and the same disturbance sample the certified sets are built from.

The programme
-------------
First stage, at the offer deadline, choose a depth :math:`q_h` for each hour. Second
stage, after the disturbance :math:`w` is revealed, the plant dispatches as deeply as
it can and the operator pays for whatever it could not deliver.

.. math::

    \\max_{q_h \\ge 0} \\;\\; \\pi^{\\mathrm{cap}}_h q_h
      - p_{\\mathrm{act}} \\Big( r q_h \\Delta H \\, \\delta \\pi^{\\mathrm{rt}}_h
        + \\mathbb{E}_w[\\, \\mathrm{deg}\\,]
        + \\gamma \\pi^{\\mathrm{cap}}_h r \\, \\mathbb{E}_w[(q_h - F(w))_+] \\Big)

The recourse value :math:`F(w)` is the deepest cut the plant can hold for the
sustained duration once :math:`w` is known, which is the same envelope map the
certified offer uses, evaluated at the realized disturbance instead of at a budget
set. Taking the expectation over a sample of :math:`S` scenarios drawn from the fit
half is the sample average approximation of the two-stage programme, and the inner
maximization is solved exactly by the recourse LP, so the pair is a bi-level
programme whose lower level is solved to optimality.

What the comparison isolates
----------------------------
This bidder optimizes the expected settlement directly and prices its shortfall risk
at the true penalty rate, so it is not a strawman. What it does not carry is a
statement that holds for the realized hour rather than on average, because an
expectation over a sample says nothing about the tail that a single activation lands
in. The head-to-head therefore separates expected-value optimality from per-hour
validity, on identical data.
"""

from __future__ import annotations

import numpy as np

from ..plant.params import PlantParams
from ..tighten.quantile_boxes import Box
from ..envelope.reachability import EnvelopeSpec
from .offering import (J_PER_MWH, HourPlan, degradation_usd, envelope_for,
                       ready_state_for)


def scenario_records(pool, hour: int, n_scen: int, rng) -> np.ndarray:
    """`n_scen` realized records for one hour of day, on all five channels.

    The two-stage bidder holds no uncertainty set, but the hours it draws are
    real hours, and a real hour travels downward as well as upward. Recording
    only the upward channels would hand this arm an envelope computed as though
    the load never ran below forecast, which would make the comparison about the
    channels each arm was given rather than about the two offer rules.
    """
    vecs = pool.heat["vectors"][pool.heat["hod"] == hour]
    if len(vecs) == 0:
        vecs = pool.heat["vectors"]
    idx = rng.choice(len(vecs), size=n_scen, replace=len(vecs) < n_scen)
    out = np.empty((n_scen, 5))
    for i, j in enumerate(idx):
        v = vecs[j]
        out[i] = (float(v.max()),
                  float(np.maximum(v, 0.0).sum() * pool.dt),
                  pool._draw_dew(hour),
                  float(max(0.0, -v.min())),
                  float(np.maximum(-v, 0.0).sum() * pool.dt))
    return out


def recourse_envelope(p: PlantParams, spec: EnvelopeSpec, x_ready, rec, K):
    """F(w): the deepest sustained cut the plant holds once the hour is realized.

    The realized record is a degenerate budget set, so the same tightened envelope
    map that certifies a set answers the recourse question for a point.
    """
    rec = np.asarray(rec, dtype=float)
    box = Box(w_Q_hi=float(rec[0]), E_hi=float(max(rec[1], 0.0)),
              w_D_hi=float(rec[2]),
              w_Q_lo=float(rec[3]) if rec.size > 3 else 0.0,
              E_lo=float(rec[4]) if rec.size > 4 else np.inf)
    F, _ = envelope_for(p, spec, x_ready, "saa", box=box, K=K, box_safe=box)
    return max(float(F), 0.0)


def stochastic_offers(p: PlantParams, contexts: list[dict], pool, K, *,
                      d_min: float = 30.0, p_act: float = 0.15,
                      c_deg_per_Kh: float = 2.0, T_thr: float = 70.0,
                      n_grid: int = 15, n_states: int = 3,
                      gamma_mult: float = 2.0, n_scen: int = 20,
                      seed: int = 0) -> list[HourPlan]:
    """One HourPlan per hour, from the sample-average two-stage programme."""
    rng = np.random.default_rng(seed)
    r_act = d_min / 60.0
    plans = []
    for h, c in enumerate(contexts):
        # The bidder pre-cools to the nominal floor, because it holds no dew budget
        # to robustify against. That is the modelling choice the formulation makes.
        x_ready = ready_state_for(p, c["T_dew_fc"], n_states)
        spec = EnvelopeSpec(n_states=n_states, T_dew=c["T_dew_fc"], T_wb=c["T_wb"],
                            d_min=d_min)
        recs = scenario_records(pool, h, n_scen, rng)
        F_s = np.array([recourse_envelope(p, spec, x_ready, r, K) for r in recs])
        F_hi = float(F_s.max())
        if F_hi <= 0.0:
            plans.append(HourPlan(hour=h, q_W=0.0, F_W=0.0, spec=spec, tube=None,
                                  x_ready=x_ready, expected_value_usd=0.0))
            continue
        # A tube at the sample's own worst case, so degradation is priced on a
        # trajectory the plant could actually run.
        worst = Box(w_Q_hi=float(recs[:, 0].max()),
                    E_hi=float(np.maximum(recs[:, 1], 0.0).max()),
                    w_D_hi=float(recs[:, 2].max()),
                    w_Q_lo=float(recs[:, 3].max()) if recs.shape[1] > 3 else 0.0,
                    E_lo=float(recs[:, 4].max()) if recs.shape[1] > 4 else np.inf)
        _, tube = envelope_for(p, spec, x_ready, "saa", box=worst, K=K,
                               box_safe=worst)
        shift = (c["pi_rt_recovery"] - c["pi_rt_event"]) / J_PER_MWH
        pen = gamma_mult * c["pi_cap"] * r_act * 3600.0 / J_PER_MWH
        best_q, best_v = 0.0, 0.0
        for q in np.linspace(0.0, F_hi, n_grid)[1:]:
            deg = degradation_usd(p, spec, tube, x_ready, q, c_deg_per_Kh, T_thr)
            if not np.isfinite(deg):
                continue
            short = float(np.maximum(q - F_s, 0.0).mean())      # E[(q - F(w))_+]
            value = (c["pi_cap"] * q * 3600.0 / J_PER_MWH
                     - p_act * (r_act * q * 3600.0 * shift + deg)
                     - p_act * pen * short)
            if value > best_v:
                best_q, best_v = float(q), float(value)
        plans.append(HourPlan(hour=h, q_W=best_q, F_W=F_hi, spec=spec, tube=tube,
                              x_ready=x_ready, expected_value_usd=best_v))

    # Same whole-hour adjacency rule the certified offer obeys, because it is a
    # property of the settlement interval rather than of the calibration.
    kept = set()
    for pl in sorted(plans, key=lambda x: -x.expected_value_usd):
        if pl.q_W > 0 and (pl.hour - 1) not in kept and (pl.hour + 1) not in kept:
            kept.add(pl.hour)
    for pl in plans:
        if pl.q_W > 0 and pl.hour not in kept:
            pl.q_W = 0.0
    return plans
