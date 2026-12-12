"""Phase 6 — main table + F2 (portfolio positioning), 20 seeds (guide §8/§11).

Reuses the Phase-5 day pipeline (imported, single source of truth) with SEEDS = 0..19
on the same 3 real weeks. Produces:
  results/phase6/main_table.csv      controllers x metrics x weeks, mean +/- std
  results/phase6/metrics_20seed.csv  per day x seed raw
  results/phase6/F2_portfolio.{pdf,png}
Metrics per guide §8: market value (profit vs B1), sum q, delivery ratio, shortfall
penalty, rebound energy cost (RT-cost delta vs B1), hotspot violations (count/magnitude),
condensation-floor clip events, certificate validity (B4 empirical delivery-failure
rate vs eps), MPC switches, infeasible starts.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import phase5_weeks as p5
import encore.data.loaders as loaders_mod
import encore.market.offering as offering_mod
from encore.data.loaders import load_day_prices, load_day_weather, rtm_to_5min
from encore.data.price_forecast import offering_prices
from encore.data.residuals import RealRecordPool
from encore.market.baseline import baseline_day
from encore.market.dayrun import run_day
from encore.market.portfolio import battery_day, curtailment_day, load_market_config
from encore.market.settlement import settle_day
from encore.plant.params import load_params
from encore.tighten.quantile_boxes import ConditionalBoxes  # noqa: F401
from encore.tighten.provider import (fresh, hourly_record, make_calibrators,
                                     observe_committed, observe_day)
from encore.tighten.tube import lqr_gain
from encore.utils.plotting import savefig, use_style
from encore.utils.provenance import write_manifest
from encore.utils.stats import (clopper_pearson, cluster_bootstrap_ci,
                                stable_seed)

# Revision runs (APEN-D-26-20356 r1, experiments/run_revision.sh) set
# ENCORE_REVISION=1: every file they write goes to results/revision_r1/runs/,
# so no revision run can overwrite a file of the submitted replay, and their
# run-level manifests carry the selected configurations (run_suffix).
REVISION = os.environ.get("ENCORE_REVISION", "") == "1"
OUT = (REPO / "results" / "revision_r1" / "runs" if REVISION
       else REPO / "results" / "phase6")
SEED = 20260610
SEEDS = tuple(range(20))
EPS = 0.1
# Final configurations (D-051/D-052): the REAL PAI trace with the causal job-aware DA
# forecast, at two design points on the penalty-backed DELIVERY-eps frontier
# (eps_safe = 0.05 fixed in both).
CONFIGS = [("alibaba_jobaware", 1.0, "jobaware_eps03", 0.3),
           ("alibaba_jobaware", 1.0, "jobaware_eps01", 0.1)]
# ENCORE_CONFIGS selects a subset by label, so the two design points can run as
# two processes. ENCORE_SEEDS shortens the Monte-Carlo count for a smoke run and
# stamps the count into the output names, so a short run can never be mistaken
# for the reported one.
# Configurations selectable only by name through ENCORE_CONFIGS (revision E9,
# APEN-D-26-20356 r1): the PAI trace and the AcmeTrace Seren 2023 measured
# server power, both under the hour-of-day climatology forecast of
# `heat_residual_hours`. The default run never touches them.
EXTRA_CONFIGS = [("alibaba", 1.0, "pai_clim_eps03", 0.3),
                 ("acme_seren", 1.0, "seren_clim_eps03", 0.3),
                 # E9 amendment (JUDGMENT.md, 01:17): the 46 usable PAI days of
                 # the main replay under the hour-of-day climatology forecast.
                 ("alibaba_clim_matched", 1.0, "paitrim_clim_eps03", 0.3)]
_WANT = os.environ.get("ENCORE_CONFIGS", "").strip()
if _WANT:
    keep = {w.strip() for w in _WANT.split(",")}
    CONFIGS = [c for c in CONFIGS + EXTRA_CONFIGS if c[2] in keep]
    if not CONFIGS:
        raise SystemExit(f"ENCORE_CONFIGS={_WANT!r} matches no configuration")
_N_SEEDS = int(os.environ.get("ENCORE_SEEDS", str(len(SEEDS))))
if _N_SEEDS != len(SEEDS):
    SEEDS = tuple(range(_N_SEEDS))
# ENCORE_SEED_SET="a:b" replays seeds a..b-1 only (revision r1, after the reboot of
# 2026-12-11). Each seed is its own facility with its own calibrators, random
# stream and workload draws, so a run split into seed sets and merged by
# experiments/rev_merge_seeds.py reproduces the unsplit run row for row (checked
# byte for byte before use). Outputs carry the set in their tag.
_SEED_SET = os.environ.get("ENCORE_SEED_SET", "").strip()
if _SEED_SET:
    _a, _b = (int(v) for v in _SEED_SET.split(":"))
    SEEDS = tuple(range(_a, _b))
_WEEKS_WANT = os.environ.get("ENCORE_WEEKS", "").strip()
# ENCORE_ALL_WEEKS replays every week of the market year instead of the ten
# sampled ones, which is what answers how much the choice of weeks is worth.
# The ten reported weeks are a stratified sample of the same year, so the full
# year is the same experiment with the sampling removed.
_ALL_WEEKS = os.environ.get("ENCORE_ALL_WEEKS", "0") not in ("0", "", "false", "False")
# Revision knobs (APEN-D-26-20356 r1). Both are off by default.
# ENCORE_C_TANK_MJK adds a chilled-water storage tank of that thermal capacity
# [MJ/K] to the facility-water capacitance (`plant.params.with_extra_facility_mass`)
# and tags every output it changes (revision E7).
C_TANK_MJK = float(os.environ.get("ENCORE_C_TANK_MJK", "0"))
# ENCORE_TANK_KEEP_GAIN=1 (E7 diagnosis, revision r1): with a tank, keep the
# fallback gain the design rule gives the base plant instead of re-deriving it
# for the plant with the tank (tag suffix "kb"). Off by default.
TANK_KEEP_GAIN = os.environ.get("ENCORE_TANK_KEEP_GAIN", "0") not in ("0", "", "false", "False")
# ENCORE_DUMP_OFFERS also writes the hourly offers of B2-B4 per (date, seed). It is
# an extra output only and changes no other file (revision E4).
DUMP_OFFERS = os.environ.get("ENCORE_DUMP_OFFERS", "0") not in ("0", "", "false", "False")
# ENCORE_D_MIN and ENCORE_P_ACT override the product duration [min] and the hourly
# activation probability of config/market.yaml; ENCORE_ACT_CALENDAR names a CSV of
# recorded deployment events (columns date, start_local HH:MM) whose start hours
# replace the Bernoulli calls. Revision E3 (ERCOT ECRS assessment); each tags
# its outputs.
D_MIN = os.environ.get("ENCORE_D_MIN", "").strip()
P_ACT = os.environ.get("ENCORE_P_ACT", "").strip()
ACT_CALENDAR = os.environ.get("ENCORE_ACT_CALENDAR", "").strip()
# ENCORE_CALL_METRICS adds, for every call on a B4 obligation, the response the
# ERCOT performance rule reads: the reduction at ten minutes and the lowest
# 15-minute interval average over the call, each against the cooling power of the
# five minutes before the call and against the replay's baseline (revision E3).
# Extra columns of the obligations file only.
CALL_METRICS = os.environ.get("ENCORE_CALL_METRICS", "0") not in ("0", "", "false", "False")
# ENCORE_RESP_CAP (read by encore.market.dayrun): cut capped at deployment; tags outputs.
from encore.market.dayrun import RESP_CAP  # noqa: E402


def _calendar_hours(path: str) -> dict:
    cal = pd.read_csv(path, dtype=str)
    out: dict = {}
    for _, r in cal.iterrows():
        out.setdefault(r["date"], set()).add(int(r["start_local"].split(":")[0]))
    return out


CALENDAR = _calendar_hours(ACT_CALENDAR) if ACT_CALENDAR else None
if ACT_CALENDAR:
    import hashlib
    CALENDAR_SHA256 = hashlib.sha256(Path(ACT_CALENDAR).read_bytes()
                                     .replace(b"\r\n", b"\n")).hexdigest()
else:
    CALENDAR_SHA256 = ""


def _year_weeks(year: int = 2024) -> dict:
    # Every Monday of the year whose full week lands inside it.
    from datetime import date, timedelta
    d = date(year, 1, 1)
    d += timedelta(days=(7 - d.weekday()) % 7)
    out = {}
    while (d + timedelta(days=6)).year == year:
        key = "y%02d-%s" % (d.isocalendar().week, d.strftime("%b").lower())
        out[key] = d.isoformat()
        d += timedelta(days=7)
    return out


# ENCORE_WEEKS keeps the first N weeks, in order. Order matters: the adaptive
# level is learned along the replay, so a subset must be a prefix, never a
# sample.
# ENCORE_MARKET_YEAR picks the year that ENCORE_ALL_WEEKS replays (revision E2);
# ENCORE_PERIOD="YYYY-MM-DD:YYYY-MM-DD" replays every Monday-started week inside
# that span instead (revision E3-B, the first year of ERCOT's RTC+B market).
MARKET_YEAR = int(os.environ.get("ENCORE_MARKET_YEAR", "2024"))
PERIOD = os.environ.get("ENCORE_PERIOD", "").strip()


def _period_weeks(span: str) -> dict:
    from datetime import date, timedelta
    a, b = (date.fromisoformat(x) for x in span.split(":"))
    d = a + timedelta(days=(7 - a.weekday()) % 7)
    out = {}
    while d + timedelta(days=6) <= b:
        out["p%s-%s" % (d.strftime("%y%m%d"), d.strftime("%b").lower())] = d.isoformat()
        d += timedelta(days=7)
    return out


_BASE_WEEKS = (_period_weeks(PERIOD) if PERIOD else
               _year_weeks(MARKET_YEAR) if _ALL_WEEKS else p5.WEEKS)
WEEKS = (dict(list(_BASE_WEEKS.items())[:int(_WEEKS_WANT)]) if _WEEKS_WANT
         else _BASE_WEEKS)


def variant_tag() -> str:
    """Everything this run differs by from the reported design point.

    Empty for the reported run, so its file names are unchanged. Anything else
    carries a tag, which is what keeps a variant from replacing a reported file
    and, through the manifest below, from replacing a reported manifest.
    """
    tag = ""
    if p5.PRICE_MODE != "causal":
        tag += f"_{p5.PRICE_MODE}px"
    if loaders_mod.PRICE_SCALE != 1.0:
        tag += f"_px{loaders_mod.PRICE_SCALE:g}".replace(".", "p")
    if p5.T_DEW_SET != 8.0:
        tag += ("_nodry" if not np.isfinite(p5.T_DEW_SET)
                else f"_dew{p5.T_DEW_SET:g}".replace(".", "p"))
    if p5.EPS_START > 0:
        tag += f"_ps{p5.EPS_START:g}".replace(".", "p")
    if p5.PREMISE_BALL > 0:
        tag += "_premise"
    if not offering_mod.NEST_PROJECT:
        tag += "_nonest"
    if C_TANK_MJK > 0:
        tag += f"_tank{C_TANK_MJK:g}".replace(".", "p")
        if TANK_KEEP_GAIN:
            tag += "kb"
    if D_MIN:
        tag += f"_d{float(D_MIN):g}".replace(".", "p")
    if P_ACT:
        tag += f"_pa{float(P_ACT):g}".replace(".", "p")
    if ACT_CALENDAR:
        tag += "_cal" + CALENDAR_SHA256[:6]
    if RESP_CAP > 0:
        tag += f"_cap{RESP_CAP:g}".replace(".", "p")
    if _ALL_WEEKS and not PERIOD:
        tag += "_yr" if MARKET_YEAR == 2024 else f"_yr{MARKET_YEAR}"
    if PERIOD:
        tag += "_p" + PERIOD.replace("-", "").replace(":", "-")
    if _SEED_SET:
        tag += f"_sd{SEEDS[0]}-{SEEDS[-1] + 1}"
    elif len(SEEDS) != 20:
        tag += f"_s{len(SEEDS)}"
    if _WEEKS_WANT:
        tag += f"_w{len(WEEKS)}"
    return tag


def suffix_for(label: str) -> str:
    """The tag every output of this configuration carries.

    Callers that read these files back, `phase20_scale_volatility` among them,
    must ask for the tag rather than rebuild it, or a configuration knob added
    here silently sends them looking for a file that no longer exists under that
    name.
    """
    suffix = f"_{label}" if p5.CALIB == "knn" else f"_{label}_{p5.CALIB}"
    if p5.GAMMA_SEL > 0:
        suffix += "_sel"
    return suffix + variant_tag()


def run_suffix() -> str:
    """The tag for outputs that cover the whole run rather than one configuration.

    The calibration and the selection offset are chosen per run and belong in the
    name for the same reason the per-configuration suffix carries them: without
    them the control run that switches the offset off writes its manifest over
    the reported one, and two runs that computed different things end up
    indistinguishable under one file name.
    """
    tag = "" if p5.CALIB == "knn" else f"_{p5.CALIB}"
    if p5.GAMMA_SEL > 0:
        tag += "_sel"
    tag += variant_tag()
    if REVISION and _WANT:      # revision runs that select configurations
        tag += "_" + "+".join(c[2] for c in CONFIGS)
    return tag


def _is_clock_change(date: str) -> bool:
    """True on the two days a year the ERCOT clock moves (23- or 25-hour days)."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("America/Chicago")
    d0 = datetime.fromisoformat(date).replace(tzinfo=tz)
    d1 = (datetime.fromisoformat(date) + timedelta(days=1)).replace(tzinfo=tz)
    return d0.utcoffset() != d1.utcoffset()


def _call_metrics(P_cool_W, P_base_W, h: int, q_W: float, d_min: float) -> dict:
    """What the ERCOT ECRS performance rule reads for one call (revision E3).

    The call starts at the top of hour h (the replay's onset) and lasts d_min
    minutes on the 5-minute grid. ERCOT measures a load's response against its
    average consumption in the five minutes before the instruction, requires at
    least 95 % of the instructed MW by minute ten, and requires the response to be
    held until recall, read on 15-minute settlement-interval averages. Both are
    reported against that pre-call reading and against the replay's baseline.
    """
    P = np.asarray(P_cool_W, dtype=float)
    Pb = np.asarray(P_base_W, dtype=float)
    i0 = 12 * h
    m = int(round(d_min / 5.0))
    # The pre-call reading is the last 5-minute bin before the call. A call at
    # midnight would need the previous day's 23:55-24:00 bin, which this day's
    # replay does not hold, so such a call has no pre-call reading and is scored
    # against the replay baseline only (its pre-call fields are NaN / None).
    pre = float(P[i0 - 1]) if i0 > 0 else float("nan")
    red_pre = pre - P[i0:i0 + m]
    red_base = Pb[i0:i0 + m] - P[i0:i0 + m]
    k = max(1, m // 3)
    iv_pre = [float(red_pre[3 * j:3 * j + 3].mean()) for j in range(k)]
    iv_base = [float(red_base[3 * j:3 * j + 3].mean()) for j in range(k)]
    q_kW = q_W / 1e3
    r10_pre = float(red_pre[min(1, m - 1)]) / 1e3
    r10_base = float(red_base[min(1, m - 1)]) / 1e3
    return {"pre_call_kW": pre / 1e3,
            "resp10_vs_precall_kW": r10_pre,
            "min_interval_vs_precall_kW": min(iv_pre) / 1e3,
            "resp10_vs_baseline_kW": r10_base,
            "min_interval_vs_baseline_kW": min(iv_base) / 1e3,
            "ercot_pass_precall": (None if i0 == 0 else
                                   bool(r10_pre >= 0.95 * q_kW
                                        and min(iv_pre) / 1e3 >= 0.95 * q_kW)),
            "ercot_pass_baseline": bool(r10_base >= 0.95 * q_kW
                                        and min(iv_base) / 1e3 >= 0.95 * q_kW),
            # the full band of ERCOT's ten-minute criterion (at least 95 %, at most
            # 150 % of the instruction), read against the pre-call reading
            "ercot_pass_band_precall": (None if i0 == 0 else
                                        bool(0.95 * q_kW <= r10_pre <= 1.5 * q_kW * (1 + 1e-9) + 1e-9
                                             and min(iv_pre) / 1e3 >= 0.95 * q_kW))}


def run_source(source: str, scale: float, label: str, eps: float, p, cfg, K):
    pr = cfg["product"]
    # Outputs carry the calibration so the E0 comparison runs coexist; the
    # k-NN run keeps the original filenames and stays byte-comparable to the
    # frozen results.
    suffix = suffix_for(label)
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=source,
                              scale=scale)
    feats, recs = pool_fit.features_records()
    cb, cb_safe = make_calibrators(feats, recs, eps_del=eps, eps_safe=p5.EPS_SAFE,
                                   kind=p5.CALIB, k=80, k_cal=150,
                                   n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    print(f"[{label}] W(c) fit on {len(recs)} records ({source} x {scale}, "
          f"eps_del={eps}, eps_safe={p5.EPS_SAFE}, calib={p5.CALIB}); evaluation "
          "replays the held-out trace-day block (D-046/D-050/D-051/D-052)")

    rows = []
    offer_rows = []
    # One record per obligation hour, carrying the trace day it drew. The
    # certificate interval is clustered on this column.
    obl_rows = []
    seed_calib = {}          # each seed is its own facility with its own history
    ADAPTIVE = hasattr(cb, "update")
    day_index = 0
    skipped = []
    skipped_intervals = {}
    for week, start in WEEKS.items():
        for DATE in p5.week_dates(start):
            try:
                prices = load_day_prices(DATE)
            except ValueError as exc:
                # A clock-change day has 23 or 25 hours and no 24-hour price
                # vector. The ten reported weeks hold none, so this can only
                # fire in year mode, and it is counted rather than hidden.
                if (not (_ALL_WEEKS or PERIOD) or "incomplete market day" not in str(exc)
                        or not _is_clock_change(DATE)):
                    raise
                skipped.append(DATE)
                # DAM hours / ECRS hours / real-time 15-minute intervals found
                skipped_intervals[DATE] = str(exc).rsplit(": ", 1)[-1]
                continue
            weather = load_day_weather(DATE)
            pi_rt5 = rtm_to_5min(prices["rtm_15min"])
            rtm_h = prices["rtm_15min"].reshape(24, 4).mean(axis=1)
            base = baseline_day(p, p5.T_WB)
            day_index += 1
            offers_st = p5.offers_static(p, cfg,
                                         RealRecordPool(p.Q_IT_nom, seed=SEED + 1,
                                                        role="fit", source=source,
                                                        scale=scale),
                                         prices, weather, K, eps=eps)
            # A stateless calibration certifies identically for every seed; an
            # adaptive one differs because each seed has seen a different history.
            day_cert = (None if ADAPTIVE else
                        p5.offers_certified(p, cfg, cb, prices, weather, K, eps=eps,
                                            cb_safe=cb_safe, day=day_index))
            for seed in SEEDS:
                cbd_s, cbs_s = seed_calib.setdefault(seed,
                                                     (fresh(cb), fresh(cb_safe)))
                offers = dict(offers_st)
                offers.update(day_cert if day_cert is not None else
                              p5.offers_certified(p, cfg, cbd_s, prices, weather, K,
                                                  eps=eps, cb_safe=cbs_s,
                                                  day=day_index))
                b4_boxes = [cbd_s.box(RealRecordPool.hour_features(h))
                            for h in range(24)]
                b4_boxes_safe = [cbs_s.box(RealRecordPool.hour_features(h))
                                 for h in range(24)]
                rng = np.random.default_rng(stable_seed(DATE, seed))
                pool = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed),
                                      role="eval", source=source, scale=scale)
                activations = rng.uniform(size=24) < pr["p_act"]
                if CALENDAR is not None:
                    activations = np.zeros(24, dtype=bool)
                    for h_c in CALENDAR.get(DATE, ()):
                        activations[h_c] = True
                w_day = np.zeros((24, 12))
                trace_day = np.zeros(24, dtype=int)
                dew_res = np.asarray(weather["dew_resid_hourly"], dtype=float)  # REAL
                for h in range(24):
                    w_day[h], _, trace_day[h] = pool.draw_hour_with_day(h)
                # Today's realized disturbances are tomorrow's calibration
                # evidence; the offers above were already fixed.
                # The committed hours are read first, so both updates judge the
                # day at the levels its offers were issued at.
                observe_committed(cbd_s, w_day, dew_res,
                                  np.array([pl.q_W for pl in offers["B4"]]) > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_committed(cbs_s, w_day, dew_res,
                                  np.array([pl.q_W for pl in offers["B4"]]) > 0,
                                  dt_s=pool.dt, day=day_index)
                observe_day(cbd_s, w_day, dew_res, dt_s=pool.dt, day=day_index)
                observe_day(cbs_s, w_day, dew_res, dt_s=pool.dt, day=day_index)

                for name, plans, ctl in (("B1", offers["B4"], "idle"),
                                         ("B2", offers["B2"], "mpc"),
                                         ("B3", offers["B3"], "mpc"),
                                         ("B4", offers["B4"], "mpc")):
                    run = run_day(p, plans, activations, w_day, dew_res, K,
                                  controller=ctl,
                                  premise_ball=(p5.PREMISE_BALL if
                                                (name == "B4" and p5.PREMISE_BALL > 0)
                                                else None))
                    q = np.zeros(24) if name == "B1" else np.array([pl.q_W for pl in plans])
                    # The offered depth is what the day-ahead certificate is about
                    # and it is reported as such. A declared-unavailable hour is
                    # not an obligation and earns no availability payment, so the
                    # settlement sees a different vector from the offer.
                    q_offer = q.copy()
                    # Two settlement rules for a declared-unavailable hour, and
                    # the replay carries both. Under an availability update the
                    # hour simply earns nothing, which is what the ledger below
                    # settles. Under a strict non-performance rule the declined
                    # capacity is charged at the same multiple of the capacity
                    # price a shortfall pays, so the charge is computed here from
                    # the offer the hour walked away from.
                    declined_penalty = 0.0
                    if run["declined_hours"]:
                        r_full = (pr["d_min"] / 60.0)
                        for h_d in run["declined_hours"]:
                            declined_penalty += float(
                                pr["gamma_mult"] * prices["pi_cap_hourly"][h_d]
                                * r_full * q_offer[h_d] * 3600.0 / 3.6e9)
                        q = q.copy()
                        q[run["declined_hours"]] = 0.0
                    r = activations.astype(float) * (pr["d_min"] / 60.0) * (q > 0)
                    led = settle_day(q, r, prices["pi_cap_hourly"], run["P_cool_W"],
                                     base["P_base_W"], pi_rt5, run["T_j"],
                                     gamma_mult=pr["gamma_mult"],
                                     c_deg_per_Kh=pr["c_deg_per_Kh"], T_thr=pr["T_thr_C"])
                    req = r * q * 3600.0
                    act_committed = req > 0
                    # failure attribution for the certificate claim (D-047): a delivery
                    # failure is theory-relevant only if the hour was IN the DELIVERY
                    # box and the event started inside the e0-ball (cold start)
                    n_fail_warm = n_fail_outbox = n_fail_clean = 0
                    n_safety_epi = n_safety_epi_inbox = 0
                    safety_epi_max = 0.0
                    if name == "B4":
                        for h in np.where(act_committed)[0]:
                            in_box = b4_boxes[h].contains(
                                *hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                            warm = h in run["infeasible_hours"]
                            failed = bool(led["shortfall_J"][h] > 1e-6)
                            cause = ("none" if not failed else
                                     "warm_start" if warm else
                                     "out_of_box" if not in_box else "clean_in_box")
                            obl_rows.append({
                                "week": week, "date": DATE, "seed": seed, "hour": h,
                                "trace_day": int(trace_day[h]),
                                "q_kW": float(q[h] / 1e3), "in_box": bool(in_box),
                                "warm_start": bool(warm), "failed": failed,
                                "cause": cause,
                                "shortfall_kWh": float(led["shortfall_J"][h] / 3.6e6),
                                **(_call_metrics(run["P_cool_W"], base["P_base_W"],
                                                 h, float(q[h]), pr["d_min"])
                                   if CALL_METRICS else {})})
                            if not failed:
                                continue
                            if warm:
                                n_fail_warm += 1
                            elif not in_box:
                                n_fail_outbox += 1
                            else:
                                n_fail_clean += 1
                        # SAFETY attribution (D-052): a violation EPISODE is a
                        # contiguous run of violating hours, attributed to its START
                        # hour (later hours only carry the decaying excursion through
                        # the recovery hour). Thm-2's safety clause is conditional on
                        # W_safe: an episode starting in an in-safe-box hour breaks
                        # the certificate; beyond-box episodes are the (<= eps_safe)
                        # DVFS-backstop domain and are reported with magnitudes.
                        tv = run["T_viol_hourly"]
                        for h in range(24):
                            if tv[h] > 1e-6 and (h == 0 or tv[h - 1] <= 1e-6):
                                n_safety_epi += 1
                                safety_epi_max = max(safety_epi_max,
                                                     max(tv[h:][:next(
                                                         (k for k in range(1, 25 - h)
                                                          if h + k > 23 or tv[h + k] <= 1e-6),
                                                         1)]))
                                bs_h = b4_boxes_safe[h]
                                # An unbounded set is what the adaptive layer
                                # returns when it stands the stratum down. The
                                # hour then carries no obligation and no
                                # certificate, so it cannot be an in-domain
                                # break; `contains` would otherwise answer True
                                # for every disturbance and manufacture one.
                                bounded = np.isfinite([bs_h.w_Q_hi, bs_h.E_hi,
                                                       bs_h.w_D_hi]).all()
                                in_safe = bounded and bs_h.contains(*hourly_record(w_day[h], dew_res[h], p.dt_ctrl))
                                # Theorem 2's safety clause speaks about COMMITTED
                                # hours run from a certified start. An excursion in
                                # an hour that was never offered is the plant's own
                                # business, not a statement about the certificate.
                                if (in_safe and act_committed[h]
                                        and h not in run["infeasible_hours"]):
                                    n_safety_epi_inbox += 1
                    rows.append({
                        "week": week, "date": DATE, "seed": seed, "controller": name,
                        "sum_q_kW": float(q_offer.sum() / 1e3),
                        "sum_q_settled_kW": float(q.sum() / 1e3),
                        "declined_penalty_usd": declined_penalty,
                        "revenue_usd": led["revenue_usd"],
                        "rt_cost_usd": led["rt_cost_usd"],
                        "penalty_usd": led["penalty_usd"],
                        "degradation_usd": led["degradation_usd"],
                        "profit_usd": led["profit_usd"],
                        "shortfall_kWh": led["shortfall_kWh_total"],
                        "cap_binding_hours": led["cap_binding_hours"],
                        "delivery_ratio": float(1.0 - led["shortfall_J"].sum() / req.sum())
                                          if req.sum() > 0 else np.nan,
                        "n_obligations": int(act_committed.sum()),
                        "n_delivery_failures": int((led["shortfall_J"][act_committed]
                                                    > 1e-6).sum()),
                        "n_fail_warm_start": n_fail_warm,
                        "n_fail_out_of_box": n_fail_outbox,
                        "n_fail_clean_in_box": n_fail_clean,
                        "n_warm_starts": run["infeasible_starts"],
                        "n_declined": len(run["declined_hours"]),
                        "n_safety_episodes": n_safety_epi,
                        "n_safety_episodes_in_safe_box": n_safety_epi_inbox,
                        "safety_episode_max_K": safety_epi_max,
                        "T_viol_K": float(max(0.0, run["T_j"].max() - p.T_max)),
                        "clip_events": run["clip_events"],
                        "mpc_switches": run["switches"],
                        "infeasible_starts": run["infeasible_starts"],
                        # Holding the hall at its dew-point setpoint is a standing
                        # facility load, present for every arm including the
                        # non-participating one, so it cancels out of the market
                        # value and is reported here rather than netted anywhere.
                        "drying_kW": float(np.mean(
                            p5.drying_power_W(weather["T_dew_fc_hourly"])) / 1e3),
                    })
                if DUMP_OFFERS:
                    for h_o in range(24):
                        offer_rows.append({
                            "week": week, "date": DATE, "seed": seed, "hour": h_o,
                            "q_B2_kW": float(offers["B2"][h_o].q_W / 1e3),
                            "q_B3_kW": float(offers["B3"][h_o].q_W / 1e3),
                            "q_B4_kW": float(offers["B4"][h_o].q_W / 1e3)})
                # Same information split as the certified arm: the offer is
                # decided on the forecast, the day settles at the realization.
                pfc = offering_prices(DATE, prices, mode=p5.PRICE_MODE)
                # The two comparators hold the same product as the hall: a call
                # exercises d_min/60 of the hour (0.5 at the reported design).
                r_act = pr["d_min"] / 60.0
                for led in (battery_day(cfg, prices["pi_cap_hourly"], rtm_h,
                                        activations, pr["p_act"], r_act=r_act,
                                        pi_cap_fc=pfc["pi_cap_hourly"],
                                        rtm_fc=pfc["rtm_hourly"]),
                            curtailment_day(cfg, p, prices["pi_cap_hourly"],
                                            activations, pr["p_act"], r_act=r_act,
                                            pi_cap_fc=pfc["pi_cap_hourly"])):
                    rows.append({"week": week, "date": DATE, "seed": seed,
                                 "controller": led["controller"],
                                 "sum_q_kW": led["sum_q_kW"],
                                 "sum_q_settled_kW": led["sum_q_kW"],
                                 "declined_penalty_usd": 0.0,
                                 "revenue_usd": led["revenue_usd"],
                                 "rt_cost_usd": led["rt_cost_usd"],
                                 "penalty_usd": 0.0, "degradation_usd": 0.0,
                                 "profit_usd": led["profit_usd"],
                                 # B5/B6 settle through their own ledgers,
                                 # which have no capped-shortfall clause.
                                 "cap_binding_hours": led.get("cap_binding_hours", 0),
                                 "shortfall_kWh": 0.0, "delivery_ratio": 1.0,
                                 "n_obligations": 0, "n_delivery_failures": 0,
                                 "n_fail_warm_start": 0, "n_fail_out_of_box": 0,
                                 "n_fail_clean_in_box": 0, "n_warm_starts": 0,
                                 "n_declined": 0,
                                 "n_safety_episodes": 0,
                                 "n_safety_episodes_in_safe_box": 0,
                                 "safety_episode_max_K": 0.0,
                                 "T_viol_K": 0.0, "clip_events": 0,
                                 "mpc_switches": 0, "infeasible_starts": 0})
            print(f"  [{label}] {week} {DATE} done ({len(SEEDS)} seeds)", flush=True)

    if skipped:
        print(f"[{label}] skipped {len(skipped)} clock-change day(s): "
              + ", ".join(skipped))
    df = pd.DataFrame(rows)
    b1 = df[df.controller == "B1"].set_index(["date", "seed"])["profit_usd"]
    b1rt = df[df.controller == "B1"].set_index(["date", "seed"])["rt_cost_usd"]
    df["market_value_usd"] = df.apply(
        lambda r: r["profit_usd"] if r["controller"] in ("B5", "B6")
        else r["profit_usd"] - b1.loc[(r["date"], r["seed"])], axis=1)
    df["rebound_energy_usd"] = df.apply(
        lambda r: 0.0 if r["controller"] in ("B5", "B6")
        else r["rt_cost_usd"] - b1rt.loc[(r["date"], r["seed"])], axis=1)
    df["source"] = source
    df["scale"] = scale
    df.to_csv(OUT / f"metrics_20seed{suffix}.csv", index=False)
    if DUMP_OFFERS:
        pd.DataFrame(offer_rows).to_csv(OUT / f"offers_hourly{suffix}.csv", index=False)

    tab = df.groupby(["week", "controller"]).agg(
        mv_mean=("market_value_usd", "mean"), mv_std=("market_value_usd", "std"),
        sum_q_kW=("sum_q_kW", "mean"),
        delivery_ratio=("delivery_ratio", "mean"),
        penalty_usd=("penalty_usd", "mean"),
        rebound_usd=("rebound_energy_usd", "mean"),
        viol_days=("T_viol_K", lambda s: int((s > 1e-6).sum())),
        viol_max_K=("T_viol_K", "max"),
        clip_events=("clip_events", "mean"),
        switches=("mpc_switches", "mean"),
        infeas=("infeasible_starts", "mean"),
    ).reset_index()
    tab.to_csv(OUT / f"main_table{suffix}.csv", index=False)
    print("\n", tab.round(2).to_string(index=False))

    obl = pd.DataFrame(obl_rows)
    obl.to_csv(OUT / f"obligations{suffix}.csv", index=False)

    # certificate validity (D-046/D-047): the Thm-2 claim covers COLD-start obligations
    # (event begins inside the e0-ball) — its eps budget is the out-of-box probability.
    # Warm starts are outside the theory and reported separately with attribution.
    b4 = df[df.controller == "B4"]
    n_obl = int(b4["n_obligations"].sum())
    n_warm = int(b4["n_warm_starts"].sum())
    n_fail = int(b4["n_delivery_failures"].sum())
    n_fail_warm = int(b4["n_fail_warm_start"].sum())
    n_fail_out = int(b4["n_fail_out_of_box"].sum())
    n_fail_clean = int(b4["n_fail_clean_in_box"].sum())
    n_cold = max(n_obl - n_warm, 1)
    cold_fail = n_fail - n_fail_warm
    ci_lo, ci_hi = clopper_pearson(cold_fail, n_cold)
    # The same rate, with the interval taken over the independent unit. The
    # replay resamples a held-out block of 16 real trace days, so obligations
    # that drew the same day are repeat readings of one observation. The
    # obligation-level interval answers "how often did the replay fail"; this one
    # answers "how much independent evidence stands behind that rate", which is
    # what the certificate claim needs.
    cold = obl[~obl["warm_start"]] if len(obl) else obl
    if len(cold):
        cl_lo, cl_hi = cluster_bootstrap_ci(cold["failed"].to_numpy(dtype=float),
                                            cold["trace_day"].to_numpy())
        n_clusters = int(cold["trace_day"].nunique())
    else:
        cl_lo, cl_hi, n_clusters = 0.0, 1.0, 0
    # The theorem bounds a CAPPED shortfall, so an hour on which the cap binds
    # is an hour where the settled penalty and the bounded one part company. The
    # count belongs beside the certificate rather than in a comment.
    cap_hours = (int(b4["cap_binding_hours"].sum())
                 if "cap_binding_hours" in b4 else None)
    cert = {"eps": eps, "n_obligations": n_obl, "n_warm_starts": n_warm,
            "cap_binding_hours": cap_hours,
            "n_failures_total": n_fail,
            "failures_by_cause": {"warm_start": n_fail_warm,
                                  "out_of_box": n_fail_out,
                                  "clean_in_box": n_fail_clean},
            "cold_start_failure_rate": float(cold_fail / n_cold),
            "cold_start_ci95": [ci_lo, ci_hi],
            "cold_start_ci95_by_trace_day": [cl_lo, cl_hi],
            "n_trace_days": n_clusters,
            "overall_failure_rate": float(n_fail / max(n_obl, 1)),
            "safety": {
                "episodes_total": int(b4["n_safety_episodes"].sum()),
                "episodes_in_safe_box": int(b4["n_safety_episodes_in_safe_box"].sum()),
                "episode_max_K": float(b4["safety_episode_max_K"].max()),
                "eps_safe": p5.EPS_SAFE,
                "day_seeds": int(len(b4)),
                "note": "beyond-W_safe episodes = DVFS-backstop domain (guide 6.2)"},
            "method": "Clopper-Pearson exact over obligations; cluster bootstrap "
                      "over the trace days the obligations drew",
            "source": source, "scale": scale,
            "label": label, "n_states": p5.N_STATES}
    if skipped:      # year and period runs: every skipped date, with its reason
        cert["skipped_dates"] = list(skipped)
        cert["skipped_reason"] = "clock-change day (23 or 25 market hours)"
        cert["skipped_intervals_dam_ecrs_rtm15"] = dict(skipped_intervals)
    if CALENDAR_SHA256:
        cert["call_calendar"] = {"path": ACT_CALENDAR, "sha256": CALENDAR_SHA256}
    (OUT / f"certificate_validity{suffix}.json").write_text(json.dumps(cert, indent=2),
                                                            encoding="utf-8")
    print("\ncertificate validity:", json.dumps(cert, indent=2))

    # ---- acceptance-style assertions ----
    v = df.groupby("controller")["T_viol_K"].max()
    # SAFETY gates (D-052, theory-faithful): Thm-2's safety clause is conditional on
    # W_safe — (i) NO violation episode may START in an in-safe-box clean-start hour
    # (that would be a broken certificate); (ii) beyond-box episodes are the
    # <= eps_safe DVFS-backstop domain: reported, bounded magnitude, and far below the
    # uncertified B2. (B1 catches exogenous workload-tail days outside any market
    # participation; PAI summer sustained-overloads are documented in D-050.)
    assert cert["safety"]["episodes_in_safe_box"] == 0, \
        f"CERTIFICATE BROKEN: {cert['safety']['episodes_in_safe_box']} in-safe-box episodes"
    # Beyond-W_safe magnitude is REPORTED, not gated. Removing the excess
    # conservatism of the per-component margins deepens the offers, and deeper
    # offers deepen the excursions that happen outside the certified domain.
    # Which magnitude is acceptable there is a judgement about the hardware
    # backstop, not something this script should settle on its own.
    if cert['safety']['episodes_total'] > 0:
        print(f"[REPORT] beyond-W_safe max excursion "
              f"{cert['safety']['episode_max_K']:.2f} K over "
              f"{cert['safety']['episodes_total']} episodes")
        # Measured against the non-participating hall, because at high workload
        # volatility B1 itself runs past the limit and every arm inherits that.
        idle = float(v.get("B1", 0.0))
        add_b4 = max(0.0, cert["safety"]["episode_max_K"] - idle)
        add_b2 = max(0.0, float(v["B2"]) - idle)
        print(f"[REPORT] excursion depth added over Idle: "
              f"B4 {add_b4:.2f} K, B2 {add_b2:.2f} K (Idle alone {idle:.2f} K)")
        assert add_b2 > 2 * add_b4 or add_b2 <= 1e-6, \
            (f"B4 adds {add_b4:.2f} K over Idle, B2 adds {add_b2:.2f} K: the "
             "certified arm is not clearly below the uncertified one")
    if v["B2"] <= 1e-6:
        print("NOTE: B2 shows no violations in this configuration")
    # Thm-2 gate (D-047): no clean in-box cold-start failure may exist (that would be a
    # broken certificate), and the data must not reject "cold-start failure prob <= eps".
    # where B4 rationally never offers (n_obligations = 0) the gate is vacuous.
    assert cert["failures_by_cause"]["clean_in_box"] == 0, \
        f"CERTIFICATE BROKEN: {cert['failures_by_cause']['clean_in_box']} in-box cold-start failures"
    if n_obl > 0:
        assert cert["cold_start_ci95"][0] <= eps, \
            f"data rejects cold-start failure-rate <= eps: CP lower {cert['cold_start_ci95'][0]:.3f}"
        # The clustered interval is the one the evidence supports. Whether its
        # upper limit clears eps is reported rather than gated, because with 16
        # trace days it can exceed a small eps while the point estimate is zero,
        # and that is a statement about how much trace there is, not about the
        # construction.
        print(f"[REPORT] cold-start failure rate "
              f"{cert['cold_start_failure_rate']:.4f}; obligation-level CP95 "
              f"[{ci_lo:.4f}, {ci_hi:.4f}] over {n_cold} obligations; clustered on "
              f"{n_clusters} trace days [{cl_lo:.4f}, {cl_hi:.4f}] "
              f"(eps = {eps})")
    else:
        print("NOTE: B4 has zero obligations on this source — certificate gate vacuous "
              "(rational no-offer regime)")
    # Every participant must be scored on every day that was replayed, and on the
    # same days. A week holding a skipped clock-change day is short by one, so
    # the expectation is the days that week actually ran rather than seven.
    expected = {w: (7 - sum(d in skipped for d in p5.week_dates(s))) * len(SEEDS)
                for w, s in WEEKS.items()}
    counts = df.groupby(["week", "controller"])["date"].count()
    bad = {k: int(v) for k, v in counts.items() if v != expected[k[0]]}
    assert not bad, f"incomplete cells: {bad} against {expected}"

    # ---- F2 figure (per-week scatter, error bars over seeds) ----
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    colors = {"B1": "0.5", "B2": "C3", "B3": "C1", "B4": "C0", "B5": "C2", "B6": "C4"}
    markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<", ">"]
    weeks_sorted = sorted(tab["week"].unique())
    for c, color in colors.items():
        for wi, wk in enumerate(weeks_sorted):
            sub = tab[(tab.controller == c) & (tab.week == wk)]
            ax.errorbar(sub["viol_max_K"] + 0.01, sub["mv_mean"], yerr=sub["mv_std"],
                        fmt=markers[wi % len(markers)], color=color, ms=5, lw=1,
                        capsize=2, label=c if wi == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("worst hotspot violation over the week [K] (log scale, +0.01 offset)")
    ax.set_ylabel("market value vs no-market [$/day]")
    ax.set_title(f"F2 — portfolio positioning, {len(WEEKS)} real weeks × "
                 f"{len(SEEDS)} seeds ({label}, S2 product)\n"
                 "(markers by week; bars: ±1σ over seeds)")
    ax.legend(fontsize=7.5, ncol=3)
    fig.tight_layout()
    savefig(fig, OUT / f"F2_portfolio{suffix}")
    plt.close(fig)

    # The clip diagnostics Section 4.3 promises. Proposition 5(c) carries the
    # upper clip's total removal U in its bound, so U is accumulated by the run
    # rather than assumed away, and the bound it implies is recorded beside the
    # rate it bounds. Both clauses run their own offset, so both are reported.
    # Each seed is its own facility with its own offset, so counts pool over
    # seeds and so does the committed-hour denominator N.
    def _clip_stats(idx):
        """One clause's clip record, aggregated over the trajectories it ran.

        Each seed is its own facility running its own offset recursion from
        zero. Telescoping one recursion puts that recursion's endpoint drift in
        the numerator, so summing over seeds puts the sum of endpoint drifts
        there, not a single delta_bar. The drift is recorded rather than bounded
        by `n_traj * delta_bar`, which is the same bound at its loosest.
        """
        hi = lo = steps = n_committed = misses = n_traj = 0
        dmax = exc_hi = exc_lo = drift = 0.0
        cal = None
        for pair in seed_calib.values():
            cal = pair[idx]
            n_traj += 1
            hi += getattr(cal, "delta_saturated_hi", 0)
            lo += getattr(cal, "delta_saturated_lo", 0)
            steps += getattr(cal, "delta_steps", 0)
            exc_hi += getattr(cal, "delta_clip_excess_hi", 0.0)
            exc_lo += getattr(cal, "delta_clip_excess_lo", 0.0)
            n_committed += int(getattr(cal, "delta_committed_hours", 0))
            misses += int(getattr(cal, "delta_misses", 0))
            # Every trajectory starts at zero, so its drift is where it ended.
            drift += float(getattr(cal, "delta", 0.0))
            tr = getattr(cal, "delta_trace", [])
            if tr:
                dmax = max(dmax, max(d for _day, d in tr))
        dbar = float(getattr(cal, "_delta_max", 0.0))
        beta = float(getattr(cal, "gamma_sel", 0.0))
        ok = beta > 0 and n_committed
        return {"steps": steps, "saturated_hi": hi, "saturated_lo": lo,
                "max_delta": dmax, "excess_hi": exc_hi, "excess_lo": exc_lo,
                "delta_bar": dbar, "beta_sel": beta, "n_trajectories": n_traj,
                "endpoint_drift": drift, "misses": misses,
                "committed_hours": n_committed,
                "rate_slack": ((drift + exc_hi) / (beta * n_committed)
                               if ok else float("nan")),
                "rate_slack_loose": ((n_traj * dbar + exc_hi)
                                     / (beta * n_committed)
                                     if ok else float("nan")),
                "miss_rate": (misses / n_committed if n_committed
                              else float("nan"))}

    def _level_stats(idx):
        """What the clip on the working level did, pooled over blocks and seeds.

        Proposition 3's telescoping needs the same projection residual the
        offset's does. The lower clip is the end that enters this bound.
        """
        steps = hi = lo = 0
        errs = c_hi = c_lo = drift = 0.0
        cal = None
        for pair in seed_calib.values():
            cal = pair[idx]
            steps += sum(getattr(cal, "alpha_steps", {}).values())
            errs += sum(getattr(cal, "alpha_errs", {}).values())
            hi += sum(getattr(cal, "alpha_sat_hi", {}).values())
            lo += sum(getattr(cal, "alpha_sat_lo", {}).values())
            c_hi += sum(getattr(cal, "alpha_clip_hi", {}).values())
            c_lo += sum(getattr(cal, "alpha_clip_lo", {}).values())
            # Every block starts its recursion at the clause's budget, so the
            # numerator carries the sum of the endpoint drifts, the same way
            # the offset's pooled bound does. The span is the bound on one
            # drift that needs no measurement.
            drift += sum(float(cal.eps) - float(a)
                         for a in getattr(cal, "alpha", {}).values())
        span = float(getattr(cal, "_hi", 0.0) - getattr(cal, "_lo", 0.0))
        gamma = float(getattr(cal, "gamma", 0.0))
        n_traj = len(seed_calib) * int(getattr(cal, "n_blocks", 1))
        ok = gamma > 0 and steps
        return {"steps": steps, "errs": errs, "saturated_hi": hi,
                "saturated_lo": lo, "clip_hi": c_hi, "clip_lo": c_lo,
                "alpha_span": span, "gamma": gamma, "n_recursions": n_traj,
                "endpoint_drift": drift,
                "err_rate": (errs / steps if steps else float("nan")),
                "rate_slack": ((drift + c_lo) / (gamma * steps)
                               if ok else float("nan")),
                "rate_slack_loose": ((n_traj * span + c_lo) / (gamma * steps)
                                     if ok else float("nan"))}

    cert["offset"] = {"delivery": _clip_stats(0), "safety": _clip_stats(1)}
    cert["level"] = {"delivery": _level_stats(0), "safety": _level_stats(1)}
    for clause in ("delivery", "safety"):
        d = cert["level"][clause]
        print(f"  [REPORT] {clause} level: {d['n_recursions']} recursions, "
              f"{d['steps']} steps, upper clip {d['saturated_hi']}, lower clip "
              f"{d['saturated_lo']} (residual {d['clip_lo']:.3f}), err rate "
              f"{d['err_rate']:.4f}, slack {d['rate_slack']:.4f}")
    for clause in ("delivery", "safety"):
        d = cert["offset"][clause]
        print(f"  [REPORT] {clause} offset: {d['n_trajectories']} traj, "
              f"{d['steps']} steps, upper clip {d['saturated_hi']} "
              f"(U {d['excess_hi']:.3f}), lower clip {d['saturated_lo']}, "
              f"max delta {d['max_delta']:.3f}, drift {d['endpoint_drift']:.3f}, "
              f"N {d['committed_hours']}, M/N {d['miss_rate']:.4f}, "
              f"slack {d['rate_slack']:.4f} (loose "
              f"{d['rate_slack_loose']:.4f})")
    # Rewritten so the per-configuration file carries the offset block too; the
    # first write above happens before the certificate assertions so that a
    # broken certificate still leaves its evidence on disk.
    (OUT / f"certificate_validity{suffix}.json").write_text(json.dumps(cert, indent=2),
                                                            encoding="utf-8")
    return cert


def main():
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    if C_TANK_MJK > 0:
        from encore.plant.params import with_extra_facility_mass
        p_base_gain = p
        p = with_extra_facility_mass(p, C_TANK_MJK * 1e6)
    cfg = load_market_config()
    if D_MIN:
        cfg["product"]["d_min"] = float(D_MIN)
    if P_ACT:
        cfg["product"]["p_act"] = float(P_ACT)
    K = lqr_gain(p_base_gain if (C_TANK_MJK > 0 and TANK_KEEP_GAIN) else p,
                 p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    certs = {}
    for source, scale, label, eps in CONFIGS:
        certs[label] = run_source(source, scale, label, eps, p, cfg, K)
    # How often the exact spacing rule and the greedy one it replaced disagree on
    # this replay. Recorded rather than assumed, because the manuscript reports it.
    from encore.market.offering import NESTING_STATS, SPACING_STATS
    write_manifest(OUT / f"provenance_F2_table{run_suffix()}.json", seed=SEED,
                   extra={"experiment": "phase6_F2_table", "seeds": len(SEEDS),
                          "weeks": WEEKS, "configs": CONFIGS,
                          "n_states": p5.N_STATES, "certificate_validity": certs,
                          "spacing": dict(SPACING_STATS),
                          "nesting": dict(NESTING_STATS),
                          **({"c_tank_MJ_per_K": C_TANK_MJK} if C_TANK_MJK > 0
                             else {}),
                          **({"product_override": {"d_min": D_MIN, "p_act": P_ACT,
                                                   "calendar": ACT_CALENDAR}}
                             if (D_MIN or P_ACT or ACT_CALENDAR) else {})})
    print("\nphase6 F2 + main table complete (both configurations).")


if __name__ == "__main__":
    main()
