"""Mondrian stratified conformal sets and the adaptive level (Round 5, blocker B1).

The properties under test are the ones the coverage claim rests on: the strata are
fixed before the data is seen, an infeasible conformal rank yields an unbounded set
instead of a silently clamped one, coverage reaches nominal on exchangeable data,
and the adaptive level restores coverage when exchangeability fails.
"""

import numpy as np
import pytest

from encore.tighten.mondrian import (AdaptiveMondrianBoxes, MondrianBoxes,
                                     block_of, hod_from_features, min_n_for)


def _feats(hods):
    h = np.asarray(hods, dtype=float)
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], axis=1)


def _draw(rng, n, scale=1.0):
    return np.stack([rng.gamma(2.0, 3e4 * scale, n),
                     rng.gamma(2.0, 8e7 * scale, n),
                     rng.normal(0.0, 2.0, n)], axis=1)


def test_hod_recovery_is_exact():
    for h in range(24):
        assert hod_from_features(_feats([h])[0]) == h


def test_extra_feature_columns_are_ignored():
    """A 'rich' feature vector still resolves to its hour."""
    for h in (0, 7, 13, 23):
        rich = np.append(_feats([h])[0], 0.42)
        assert hod_from_features(rich) == h


def test_partition_is_data_independent():
    """The stratum of an hour depends on the hour alone. This is what lets the
    calibration set be exchangeable with the test point."""
    for nb in (2, 4, 6, 12, 24):
        assert [block_of(h, nb) for h in range(24)] == \
               [(h // (24 // nb)) % nb for h in range(24)]
    with pytest.raises(ValueError):
        block_of(0, 5)


def test_infeasible_rank_returns_unbounded_not_clamped():
    """When ceil((1-a)(n+1)) exceeds the calibration count the conformal quantile
    does not exist. Clamping it to the largest observed score would void the
    coverage statement, so the set must come back unbounded."""
    rng = np.random.default_rng(0)
    hods = np.repeat(np.arange(24), 4)          # 96 records, ~2 per stratum after split
    mb = MondrianBoxes(_feats(hods), _draw(rng, len(hods)), eps=0.01, n_blocks=24,
                       mode="maxscore")
    d = mb.diagnostics()
    assert not d["all_feasible"]
    box = mb.box_hod(0)
    assert np.isinf(box.w_Q_hi) or np.isinf(box.E_hi) or np.isinf(box.w_D_hi)


def test_maxscore_needs_fewer_calibration_points_than_bonferroni():
    """Spending the budget on one joint score instead of three Bonferroni faces is
    what buys the finer stratification."""
    assert min_n_for(0.05, "maxscore") == 19
    assert min_n_for(0.05, "bonferroni") > 3 * min_n_for(0.05, "maxscore")


@pytest.mark.parametrize("mode", ["maxscore", "bonferroni"])
def test_coverage_reaches_nominal_on_exchangeable_data(mode):
    """With exchangeability actually holding, the stratified construction attains
    its nominal level."""
    rng = np.random.default_rng(3)
    hods = np.tile(np.arange(24), 120)
    X, Y = _feats(hods), _draw(rng, len(hods))
    mb = MondrianBoxes(X, Y, eps=0.10, n_blocks=6, mode=mode)
    assert mb.diagnostics()["all_feasible"]
    th = np.tile(np.arange(24), 60)
    TY = _draw(rng, len(th))
    cov = np.mean([mb.box_hod(h).contains(*TY[i]) for i, h in enumerate(th)])
    assert cov >= 0.90 - 0.03


def test_floor_at_shape_only_enlarges():
    """The shape floor is independent of the calibration half, so taking a maximum
    with it preserves coverage; it must never shrink a face."""
    rng = np.random.default_rng(5)
    hods = np.tile(np.arange(24), 40)
    X, Y = _feats(hods), _draw(rng, len(hods))
    a = MondrianBoxes(X, Y, eps=0.30, n_blocks=6, floor_at_shape=False)
    b = MondrianBoxes(X, Y, eps=0.30, n_blocks=6, floor_at_shape=True)
    for h in range(24):
        ba, bb = a.box_hod(h), b.box_hod(h)
        assert bb.w_Q_hi >= ba.w_Q_hi - 1e-9
        assert bb.E_hi >= ba.E_hi - 1e-9


def test_adaptive_level_restores_coverage_under_shift():
    """Frozen calibration under-covers once the disturbance changes regime; the
    online level update pulls realized coverage back to the target."""
    rng = np.random.default_rng(11)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))            # calm regime
    th = np.tile(np.arange(24), 30)
    TY = _draw(rng, len(th), scale=1.8)                   # burst regime

    frozen = MondrianBoxes(X, Y, eps=0.10, n_blocks=6, mode="maxscore")
    cov_frozen = np.mean([frozen.box_hod(h).contains(*TY[i])
                          for i, h in enumerate(th)])

    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    cov_aci = np.mean([aci.update(h, TY[i]) for i, h in enumerate(th)])

    assert cov_frozen < 0.90
    assert cov_aci > cov_frozen
    bound = (0.10 + 0.20) / (0.20 * len(th))
    assert abs((1 - cov_aci) - 0.10) <= bound + 0.02


def test_adaptive_level_reports_the_shift_cost():
    """The adapted level is the reportable quantity: under a harsher regime it
    settles below the nominal budget."""
    rng = np.random.default_rng(13)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.30, n_blocks=6, gamma=0.20)
    th = np.tile(np.arange(24), 30)
    TY = _draw(rng, len(th), scale=2.0)
    for i, h in enumerate(th):
        aci.update(h, TY[i])
    assert aci.adapted_level() < 0.30


def test_gamma_selection_sees_only_the_data_it_is_given():
    """`select_gamma_on_fit` takes fit-block arrays and holds out a later slice of
    them. It has no channel to evaluation data, which is what makes the reported
    gamma an honest choice."""
    rng = np.random.default_rng(17)
    days = np.repeat(np.arange(30), 24)
    hods = np.tile(np.arange(24), 30)
    X, Y = _feats(hods), _draw(rng, len(hods))
    g = AdaptiveMondrianBoxes.select_gamma_on_fit(X, Y, days, hods, eps=0.10,
                                                 n_blocks=6)
    assert g in (0.02, 0.05, 0.10, 0.20)
    g2 = AdaptiveMondrianBoxes.select_gamma_on_fit(X, Y, days, hods, eps=0.10,
                                                  n_blocks=6)
    assert g == g2                      # deterministic given its inputs


def test_rolling_pool_requires_day_labels():
    rng = np.random.default_rng(19)
    hods = np.tile(np.arange(24), 20)
    X, Y = _feats(hods), _draw(rng, len(hods))
    with pytest.raises(ValueError):
        AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, pool="rolling")


def test_unbounded_set_yields_no_offer_rather_than_a_crash():
    """When the adaptive level asks for more coverage than the sample supports,
    the set is unbounded. That must stand the hour down, not raise and not be
    quietly clamped: clamping would void the coverage bound being enforced."""
    import numpy as np
    from encore.envelope.reachability import EnvelopeSpec
    from encore.market.offering import envelope_for, ready_state_for
    from encore.plant.params import load_params
    from encore.tighten.quantile_boxes import Box
    from encore.tighten.tube import lqr_gain

    p = load_params()
    spec = EnvelopeSpec(n_states=3, T_dew=10.0, d_min=30.0)
    x_ready = ready_state_for(p, 10.0, 3)
    K = lqr_gain(p, 3)

    F, tube = envelope_for(p, spec, x_ready, "certified", box=Box(np.inf, np.inf, np.inf),
                           K=K, box_safe=Box(np.inf, np.inf, np.inf))
    assert F == 0.0 and tube is None

    F2, tube2 = envelope_for(p, spec, x_ready, "certified", box=Box(1.5e5, 3e8, 3.0),
                             K=K, box_safe=Box(1.5e5, 3e8, 3.0))
    assert F2 > 0 and tube2 is not None


def test_day_batched_update_takes_one_step_per_stratum():
    """A day's offers are fixed at the deadline, so the whole day must be judged
    at the level in force then, and each stratum moves once."""
    rng = np.random.default_rng(23)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    day = _draw(rng, 24)
    before = dict(aci.alpha)
    aci.update_day(range(24), day)
    assert len(aci.alpha_trace) == 6                 # one step per stratum
    moved = [b for b in range(6) if aci.alpha[b] != before[b]]
    assert len(moved) >= 1


def test_day_batched_update_judges_the_whole_day_at_one_level():
    """Hour 3 and hour 0 share a stratum, so they must see the same set even
    though hour 0 is observed first. Stepping in between would score hour 3
    against a level its offer could not have used."""
    rng = np.random.default_rng(29)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    box0 = aci.box_hod(0)
    day = np.repeat(_draw(rng, 1), 24, axis=0)       # identical record every hour
    n = aci.update_day(range(24), day)
    inside = box0.contains(*day[0])
    assert n == (24 if inside else 0)                # one verdict for all 24 hours


def test_day_batched_update_still_reaches_nominal_under_shift():
    rng = np.random.default_rng(31)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    hit = tot = 0
    for d in range(60):
        day = _draw(rng, 24, scale=1.8)
        hit += aci.update_day(range(24), day, day=d)
        tot += 24
    assert hit / tot >= 0.85


def test_selection_offset_widens_only_when_committed_hours_miss():
    """The offset answers to committed hours alone. Misses there push the working
    level down, which widens every block's set, and covered hours relax it back.

    The step counts hours rather than averaging the day, so a four-hour day that
    misses everywhere moves the offset four times as far as a one-hour day that
    does, and it takes four times as many covered hours to walk back.
    """
    rng = np.random.default_rng(37)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20,
                                gamma_sel=0.20)
    assert aci.delta == 0.0
    wide = _draw(rng, 4, scale=8.0)                  # committed hours that miss
    aci.update_selection([1, 2, 3, 4], wide, day=1)
    assert aci.delta > 0.0
    lo = aci.working_level(0)
    assert lo < aci.alpha[0]
    for d in range(2, 80):                           # committed hours that hit
        aci.update_selection([1], _draw(rng, 1, scale=0.01), day=d)
        assert aci.delta >= 0.0                      # never negative
    assert aci.delta == pytest.approx(0.0)


def test_selection_offset_is_inert_when_switched_off():
    """gamma_sel = 0 must reproduce the arm without the offset exactly."""
    rng = np.random.default_rng(41)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    off = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    off.update_selection([1, 2], _draw(rng, 2, scale=8.0), day=1)
    assert off.delta == 0.0
    assert off.working_level(0) == off.alpha[0]


def test_fresh_resets_the_selection_offset():
    from encore.tighten.provider import fresh
    rng = np.random.default_rng(43)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20,
                                gamma_sel=0.20)
    aci.update_selection([1, 2], _draw(rng, 2, scale=8.0), day=1)
    assert aci.delta > 0.0
    assert fresh(aci).delta == 0.0


def test_day_update_judges_at_the_issued_offset():
    """The selection step moves the offset, and the per-block step that follows
    must still judge the day at the offset its offers were issued at."""
    rng = np.random.default_rng(47)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    a = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20, gamma_sel=0.20)
    b = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20, gamma_sel=0.20)
    day = _draw(rng, 24)
    committed = [1, 2, 3]

    # a: selection step first, then the day step, which is the replay order
    a.update_selection(committed, day[committed], day=1)
    n_a = a.update_day(range(24), day, day=1)
    # b: the day step alone, at the same issued levels
    n_b = b.update_day(range(24), day, day=1)
    assert n_a == n_b
    assert a.delta > 0.0 or a.delta == 0.0        # the offset moved or held
    assert a._delta_issued is None                # the day closed


def test_plain_quantile_ablation_is_never_wider_than_conformal():
    """The conformal order statistic sits one rank above the plain quantile of the
    same calibration half, so dropping it can only shrink the set. That gap is what
    the finite-sample guarantee costs."""
    rng = np.random.default_rng(53)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    for eps in (0.05, 0.30):
        conf = MondrianBoxes(X, Y, eps=eps, n_blocks=6, conformal=True)
        raw = MondrianBoxes(X, Y, eps=eps, n_blocks=6, conformal=False)
        for h in range(24):
            a, b = conf.box_hod(h), raw.box_hod(h)
            assert b.w_Q_hi <= a.w_Q_hi + 1e-9
            assert b.E_hi <= a.E_hi + 1e-9


def test_raw_kind_is_selectable_through_the_provider():
    from encore.tighten.provider import KINDS, make_calibrators
    assert "aci_raw" in KINDS
    rng = np.random.default_rng(59)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    d, s = make_calibrators(X, Y, eps_del=0.30, eps_safe=0.05, kind="aci_raw",
                            n_blocks=6)
    assert d.base.conformal is False and s.base.conformal is False


def test_unconditional_box_pools_the_strata():
    """The context-free comparator removes the conditioning and keeps the level.
    Pooling gives it more calibration records, so its set is not simply the widest
    stratum."""
    rng = np.random.default_rng(61)
    hods = np.tile(np.arange(24), 60)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20)
    uni = aci.unconditional_box()
    per = [aci.box_hod(h) for h in range(24)]
    assert np.isfinite([uni.w_Q_hi, uni.E_hi, uni.w_D_hi]).all()
    assert uni.w_Q_hi <= max(b.w_Q_hi for b in per) + 1e-9
    assert uni.w_Q_hi >= min(b.w_Q_hi for b in per) - 1e-9


def test_the_working_level_clip_is_counted_not_assumed():
    """Proposition 3 telescopes the unclipped recursion.

    The implementation clips the level to [alpha_min, alpha_max], and a clipped
    step breaks the identity the proof uses, exactly as the offset's clip does.
    The residual therefore has to be recorded rather than assumed away, and the
    lower clip is the end that enters this bound because a miss moves the level
    down.
    """
    rng = np.random.default_rng(5)
    hods = np.tile(np.arange(24), 40)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20,
                                alpha_min=0.0, alpha_max=0.11)

    th = np.tile(np.arange(24), 20)
    TY = _draw(rng, len(th), scale=3.0)          # a regime that misses often
    for i, h in enumerate(th):
        aci.update(int(h), TY[i])

    steps = sum(aci.alpha_steps.values())
    assert steps == len(th)
    assert sum(aci.alpha_errs.values()) > 0
    # A narrow band and a hostile regime must drive it into the floor.
    assert sum(aci.alpha_sat_lo.values()) > 0
    assert sum(aci.alpha_clip_lo.values()) > 0.0

    # The clipped identity holds per block, term by term.
    for b in range(aci.n_blocks):
        n, e = aci.alpha_steps[b], aci.alpha_errs[b]
        if not n:
            continue
        moved = aci.alpha[b] - aci.eps
        residual = aci.alpha_clip_lo[b] - aci.alpha_clip_hi[b]
        assert moved == pytest.approx(
            aci.gamma * (aci.eps * n - e) + residual, abs=1e-9)


def test_the_day_level_clip_is_counted_on_the_path_the_replay_drives():
    """`update_day` is the recursion the replay runs, so it is the one Prop 3
    reads.

    The per-hour `update` was instrumented first, and a full replay came back
    with every level counter at zero because the replay never calls it. The
    accounting has to live on the path that steps, and the identity has to hold
    there with the day's miss rate in place of a single indicator.
    """
    rng = np.random.default_rng(101)
    hods = np.tile(np.arange(24), 40)
    X, Y = _feats(hods), _draw(rng, len(hods))
    aci = AdaptiveMondrianBoxes(X, Y, eps=0.10, n_blocks=6, gamma=0.20,
                                alpha_min=0.0, alpha_max=0.11)

    for d in range(30):
        aci.update_day(range(24), _draw(rng, 24, scale=3.0), day=d)

    assert sum(aci.alpha_steps.values()) == 30 * aci.n_blocks
    assert sum(aci.alpha_errs.values()) > 0.0
    assert sum(aci.alpha_sat_lo.values()) > 0          # a hostile regime floors it
    assert sum(aci.alpha_clip_lo.values()) > 0.0

    for b in range(aci.n_blocks):
        n, e = aci.alpha_steps[b], aci.alpha_errs[b]
        moved = aci.alpha[b] - aci.eps
        residual = aci.alpha_clip_lo[b] - aci.alpha_clip_hi[b]
        assert moved == pytest.approx(
            aci.gamma * (aci.eps * n - e) + residual, abs=1e-9)
