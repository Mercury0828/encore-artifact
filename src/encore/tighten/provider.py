"""Selecting which calibration builds the disturbance sets (Round 5, D-053).

Three constructions are available, and the replay can run under any of them so
that the choice is an experimental variable rather than a hidden default.

"knn"       `quantile_boxes.ConditionalBoxes`, the construction of the first
            submission. Its calibration records are the k nearest neighbours of
            the *test* context, which is what breaks exchangeability between the
            calibration scores and the test score. Kept so that every earlier
            number stays reproducible and so the comparison has a baseline.

"mondrian"  `mondrian.MondrianBoxes` on a fixed hour-of-day partition. The
            partition is chosen before the data is seen, so the split-conformal
            coverage statement applies, conditional on the stratum.

"aci"       `mondrian.AdaptiveMondrianBoxes`: Mondrian sets whose level is
            updated online from realized outcomes. This is the construction that
            reaches its nominal level on the held-out replay, because the
            disturbance process changes regime between the fit and evaluation
            blocks and a frozen level cannot follow it.

Measured on the held-out evaluation block (384 hours, heat channels):

    construction   target 0.95   target 0.70
    knn            0.964         0.789
    mondrian       0.914         0.456
    aci            0.951         0.693
"""

from __future__ import annotations

import copy
import os

import numpy as np

from .mondrian import AdaptiveMondrianBoxes, MondrianBoxes
from .quantile_boxes import ConditionalBoxes

KINDS = ("knn", "mondrian", "aci", "aci_raw")
# "aci_raw" is "aci" with the conformal order statistic replaced by the plain
# empirical quantile of the same calibration half. It is the ablation that
# isolates what the finite-sample step buys, holding the stratification and
# the adaptive level fixed.


def hourly_record(w_vec, dew_resid: float, dt_s: float = 300.0,
                  lower_face: bool | None = None) -> np.ndarray:
    """The channel summary of one realized hour, as the sets are calibrated.

    Matches `data.residuals.RealRecordPool.features_records`: peak step residual,
    positive-residual energy, dew-point forecast residual, and -- when the lower
    faces are calibrated -- the hour's downward peak and negative-deviation
    energy. A replayed record has to carry every channel the set was built on, or
    the coverage it reports is the coverage of a different set.
    """
    if lower_face is None:
        lower_face = os.environ.get("ENCORE_LOWER_FACE", "1") not in ("0", "")
    w = np.asarray(w_vec, dtype=float)
    rec = [float(w.max()),
           float(np.maximum(w, 0.0).sum() * dt_s),
           float(dew_resid)]
    if lower_face:
        rec.append(max(0.0, -float(w.min())))
        rec.append(float(np.maximum(-w, 0.0).sum() * dt_s))
    return np.array(rec)


def make_calibrators(features, records, eps_del: float, eps_safe: float,
                     kind: str = "knn", *, k: int = 80, k_cal: int = 150,
                     n_blocks: int = 6, gamma_del: float | None = None,
                     gamma_safe: float | None = None, days=None, hods=None,
                     split_seed: int = 0, gamma_sel: float = 0.0):
    """Build the (delivery, safety) box providers for one replay.

    Every returned provider answers `.box(hour_features(h))`, so the offering code
    does not change with the construction. Adaptive providers additionally accept
    an optional `day` argument and expose `.update`.

    For "aci" the step sizes come from `select_gamma_on_fit` when `days` and `hods`
    are supplied, so the choice is made on fit-block data alone.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "knn":
        return (ConditionalBoxes(features, records, eps=eps_del, k=k, k_cal=k_cal,
                                 split_seed=split_seed),
                ConditionalBoxes(features, records, eps=eps_safe, k=k, k_cal=k_cal,
                                 split_seed=split_seed))
    if kind == "mondrian":
        return (MondrianBoxes(features, records, eps=eps_del, n_blocks=n_blocks,
                              mode="maxscore", split_seed=split_seed),
                MondrianBoxes(features, records, eps=eps_safe, n_blocks=n_blocks,
                              mode="maxscore", split_seed=split_seed))

    def _gamma(given, eps):
        if given is not None:
            return given
        if days is None or hods is None:
            return 0.20
        return AdaptiveMondrianBoxes.select_gamma_on_fit(
            features, records, days, hods, eps=eps, n_blocks=n_blocks)

    conformal = kind != "aci_raw"
    return (AdaptiveMondrianBoxes(features, records, eps=eps_del, n_blocks=n_blocks,
                                  gamma=_gamma(gamma_del, eps_del),
                                  split_seed=split_seed, gamma_sel=gamma_sel,
                                  conformal=conformal),
            AdaptiveMondrianBoxes(features, records, eps=eps_safe, n_blocks=n_blocks,
                                  gamma=_gamma(gamma_safe, eps_safe),
                                  split_seed=split_seed, gamma_sel=gamma_sel,
                                  conformal=conformal))


def fresh(provider):
    """A copy of `provider` with its online state reset.

    Each Monte-Carlo seed is a separate facility with its own operating history,
    so each seed must start from the nominal level and learn from what it alone
    observes. Non-adaptive providers are stateless and are returned unchanged.
    """
    if not isinstance(provider, AdaptiveMondrianBoxes):
        return provider
    out = copy.copy(provider)                 # the fitted base is read-only, share it
    out.alpha = {b: float(provider.eps) for b in range(provider.n_blocks)}
    out.alpha_trace = []
    for name in ("alpha_steps", "alpha_sat_hi", "alpha_sat_lo"):
        setattr(out, name, {b: 0 for b in range(provider.n_blocks)})
    for name in ("alpha_errs", "alpha_clip_hi", "alpha_clip_lo"):
        setattr(out, name, {b: 0.0 for b in range(provider.n_blocks)})
    out.delta = 0.0
    out.delta_trace = []
    out._delta_issued = None
    # The clip diagnostics are per facility too. They are zero on the fitted
    # base today because nothing steps it, and resetting them here means a copy
    # cannot inherit another history's counts if that ever changes.
    out.delta_steps = 0
    out.delta_saturated_hi = 0
    out.delta_saturated_lo = 0
    out.delta_clip_excess_hi = 0.0
    out.delta_clip_excess_lo = 0.0
    out.delta_committed_hours = 0
    out.delta_misses = 0
    return out


def observe_day(provider, w_day, dew_resid_hourly, dt_s: float = 300.0,
                day=None) -> int:
    """Feed one operating day's realized disturbances back to an adaptive provider.

    Returns the number of hours that fell inside the set. Non-adaptive providers
    ignore the call, which lets the replay loop stay identical across constructions.
    """
    if not isinstance(provider, AdaptiveMondrianBoxes):
        return 0
    dew = np.asarray(dew_resid_hourly, dtype=float)
    hods = list(range(len(w_day)))
    recs = [hourly_record(w_day[h], dew[h], dt_s) for h in hods]
    # One step per stratum per day, evaluated at the level the day's offers were
    # made at. See `AdaptiveMondrianBoxes.update_day`.
    return provider.update_day(hods, recs, day)


def observe_committed(provider, w_day, dew_resid_hourly, committed,
                      dt_s: float = 300.0, day=None) -> int:
    """Feed back only the hours the offering committed.

    The market picks hours by value, and a tighter set yields a deeper offer, so
    the committed hours are not a neutral sample of the day. This call drives the
    selection offset that keeps their coverage on target. Non-adaptive providers
    ignore it.
    """
    if not isinstance(provider, AdaptiveMondrianBoxes):
        return 0
    dew = np.asarray(dew_resid_hourly, dtype=float)
    hods = [h for h in range(len(w_day)) if bool(committed[h])]
    if not hods:
        return 0
    recs = [hourly_record(w_day[h], dew[h], dt_s) for h in hods]
    return provider.update_selection(hods, recs, day)
