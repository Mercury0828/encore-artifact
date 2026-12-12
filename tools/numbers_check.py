"""Check every reported number against the file the experiment wrote.

A manuscript number can go wrong in two ways, and they need different checks. It
can be stale, meaning it no longer matches what the code produces; or it can be
absent, meaning the registry claims the paper says something it does not. Both
are silent failures: nothing in a LaTeX build notices either.

Each entry below names a claim, the expression that computes it from a result
file, and the string the manuscript should contain. The tool evaluates the
expression against the results on disk, formats it the way the paper formats it,
and requires that the formatted value appear in the named section. A mismatch
reports both values so the fix is obvious; a value that computes but does not
appear reports the string it looked for.

    python tools/numbers_check.py                # check every entry
    python tools/numbers_check.py --update       # print the corrected strings
    python tools/numbers_check.py --only humidity

Adding a number to the paper without adding it here is how the next stale figure
gets in, so the registry is meant to grow with the manuscript.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
# Some registry entries read a constant out of the implementation, which is
# the only way to keep the manuscript's copy of it from drifting.
sys.path.insert(0, str(REPO / "src"))
SECTIONS = REPO / "paper_apen" / "sections"

# --------------------------------------------------------------------- loading

_CACHE: dict[str, object] = {}


def csv(rel: str) -> pd.DataFrame:
    """A result table, by path relative to the repository root."""
    key = "csv:" + rel
    if key not in _CACHE:
        f = REPO / rel
        if not f.exists():
            raise FileNotFoundError(rel)
        _CACHE[key] = pd.read_csv(f)
    return _CACHE[key]


def js(rel: str) -> dict:
    """A result manifest, by path relative to the repository root."""
    key = "json:" + rel
    if key not in _CACHE:
        f = REPO / rel
        if not f.exists():
            raise FileNotFoundError(rel)
        _CACHE[key] = json.loads(f.read_text(encoding="utf-8"))
    return _CACHE[key]


# The design point's own files. Named here so a suffix change is one edit.
# The design point, and the shorter suffix the single-configuration
# experiments use.
CALIB_TAG = "aci"
SUFFIX = "_jobaware_eps03_aci_sel"
SUFFIX_S = "_aci_sel"
M = f"results/phase6/main_table{SUFFIX}.csv"
C = f"results/phase6/certificate_validity{SUFFIX}.json"
OBL = f"results/phase6/obligations{SUFFIX}.csv"
MET = f"results/phase6/metrics_20seed{SUFFIX}.csv"
# The same replay with the delivery day's own prices.
MP = f"results/phase6/main_table{SUFFIX}_perfectpx.csv"

CLIM = f"results/phase17/multiclimate_summary{SUFFIX_S}.csv"
F3 = f"results/phase6/F3_cdeg{SUFFIX_S}.csv"
SENS = f"results/phase6/revision_sensitivity{SUFFIX_S}.csv"
ABL = f"results/phase6/revision_ablation{SUFFIX_S}.csv"
MISM = f"results/phase6/revision_mismatch{SUFFIX_S}.csv"
PROD = f"results/phase6/revision_product{SUFFIX_S}.csv"
STRESS = f"results/phase6/stress_summary{SUFFIX_S}.csv"
DUR = f"results/phase11/duration_revenue{SUFFIX_S}.csv"
RULES = f"results/phase18/r26_summary{SUFFIX_S}_s20.csv"
LIFE_F = f"results/phase19/lifetime_summary{SUFFIX_S}.csv"
PREM = f"results/phase14/premise_enforced_summary{SUFFIX_S}.csv"
VOL = f"results/phase20/volatility_sweep{SUFFIX_S}.csv"
PXS = f"results/phase22/price_scale{SUFFIX_S}.csv"
SCALE = f"results/phase20/portfolio_scale{SUFFIX_S}.csv"
TURN = "results/phase23/turndown.csv"
ONSET = "results/phase23/onset.csv"
EXTR = "results/phase23/extremes.csv"
PENV = "results/phase24/param_envelope.csv"
PCL = "results/phase24/param_closed_loop_summary.csv"
PINT = "results/phase24/param_interior.csv"
BASE = f"results/phase14/baseline_error{SUFFIX_S}.csv"
YRM = f"results/phase6/main_table{SUFFIX}_yr_s5.csv"
YRC = f"results/phase6/certificate_validity{SUFFIX}_yr_s5.json"
# The premise-priced arm has to be replayed at the premise-miss rate the
# corrected replay produces, which phase14 lands at 106/190. A run at an
# earlier rate would book a bound it was never offered under.
PSM = f"results/phase6/main_table{SUFFIX}_ps0p56_s5.csv"
PSC = f"results/phase6/certificate_validity{SUFFIX}_ps0p56_s5.json"
PAIR = f"results/phase25/paired_mv{SUFFIX}.csv"
PROV6 = "results/phase6/provenance_F2_table_aci_sel.json"
LPT = "results/phase6/activation_lp_timing.json"
REAL = "results/phase15b/provenance_realization.json"
CALIB = os.environ.get("ENCORE_CALIB", "aci")
GAIN = f"results/phase6/F1_jobaware_gain{SUFFIX_S}.csv"
KAPPA_F = f"results/phase6/F1_kappa{SUFFIX_S}.csv"


def md_cov(path: str, subset: str, kind: str) -> float:
    """One coverage number out of a phase-12 selection table.

    The report is the artifact; parsing it here keeps the manuscript's ladder
    tied to the file the experiment wrote rather than to a transcription.
    """
    import re as _re
    text = (REPO / path).read_text(encoding="utf-8")
    m = _re.search(r"^\|\s*" + _re.escape(subset) + r"\s*\|\s*"
                   + _re.escape(kind) + r"\s*\|\s*([0-9.]+)", text, _re.M)
    if not m:
        raise KeyError(f"{subset}/{kind} not in {path}")
    return float(m.group(1))


def CODE(module: str, name: str):
    """A constant read straight out of the implementation."""
    import importlib
    return getattr(importlib.import_module(module), name)


def SITE(code, col):
    """One climate's entry, by station code."""
    return csv(CLIM).set_index("site")[col][code]


def ARM(name, col):
    """One offer rule's entry, by arm label."""
    return csv(RULES).set_index("arm")[col][name]


def LIFE(name, col):
    return csv(LIFE_F).set_index("arm")[col][name]


def VAR(variant, col, agg="mean", seeds=5):
    """One ablation arm, read at the seed count the table compares at.

    The nested arm was replayed at twenty seeds and the others at five, so a
    like-for-like row has to take the same prefix of seeds from each.
    """
    a = csv(ABL)
    a = a[(a["variant"] == variant) & (a["seed"] < seeds)]
    if col == "viol_days":
        return float((a["viol_K"] > 0).sum())
    return float(getattr(a[col], agg)())


def PARMAX(eps_safe):
    """Deepest beyond-set excursion on one row of the risk-budget grid.

    The paragraph orders excursion depth by the safety budget, so what it reads
    off each row is the row's worst point and not any single grid cell.
    """
    a = csv("results/phase16/risk_pareto_aci_sel_5seed.csv")
    return float(a[a["eps_safe"] == eps_safe]["episode_max_K"].max())


def WEAR(arm, week=None):
    """The linear hotspot-exceedance proxy, against the same hall running idle.

    The claim is a difference, so the reference row is subtracted here rather
    than in the manuscript, and a week restricts both sides to that week.
    """
    a = csv("results/phase19/lifetime_daily" + SUFFIX_S + ".csv")
    if week is not None:
        a = a[a["week"] == week]
    m = a.groupby("controller")["degradation_usd"].mean()
    return float(m[arm] - m["B1"])


def WEAR20(arm):
    """The same wear difference on the 20-seed headline ledger (revision r1, D22).

    The main text sets the wear numbers beside the 20-seed Table tab:summary, so
    they are read from the same 1,400 day-seeds per arm (Supplementary Table S6
    reports these values); WEAR above reads the five-seed lifetime replay.
    """
    a = csv(MET)
    m = a.groupby("controller")["degradation_usd"].mean()
    return float(m[arm] - m["B1"])


def VIOLRATIO():
    """How many times the certified arm removes the uncertified envelope's
    hotspot exposure, counted in violating day-seeds on the same replay."""
    a = csv(MET)
    enc = (a.query('controller=="B4"')["T_viol_K"] > 1e-6).sum()
    det = (a.query('controller=="B2"')["T_viol_K"] > 1e-6).sum()
    return float(det) / max(1, float(enc))






def PREMISE_MISS_ENV():
    """Displaced starts, and the population they are counted out of."""
    a = csv(f"results/phase14/premise_enforced_obligations{SUFFIX_S}.csv")
    return int(a["warm"].astype(bool).sum()), int(len(a))


def COMMITTED_HOURS():
    """Held-out hours the offering sold, the denominator coverage uses."""
    a = csv(f"results/phase12/coverage_selection{SUFFIX_S}.csv")
    return int(a[(a["subset"] == "committed") & (a["set"] == "delivery")]
               ["n"].iat[0])


def COVSEL(subset, clause):
    a = csv(f"results/phase12/coverage_selection{SUFFIX_S}.csv")
    return float(a[(a["subset"] == subset) & (a["set"] == clause)]
                 ["coverage"].iat[0])


def COVBLOCK(clause):
    """Lowest and highest block coverage for one clause."""
    a = csv(f"results/phase12/coverage_stratified{SUFFIX_S}.csv")
    b = a[a["stratum"].str.startswith("block_") & (a["set"] == clause)]
    return float(b["coverage"].min()), float(b["coverage"].max())


def LIFESC(weeks, col):
    a = csv(f"results/phase19/lifetime_scenarios{SUFFIX_S}.csv")
    return float(a[a["scarcity_weeks_per_year"] == weeks][col].iat[0])


def YEAR_MW_YR():
    """The full-year replay stated as revenue per MW-year."""
    a = csv(f"results/phase6/main_table_jobaware_eps03{SUFFIX_S}_yr_s5.csv")
    return float(a[a["controller"] == "B4"]["mv_mean"].mean()) * 365.0


def PSCALE(col, agg):
    """One end of the price-level sweep."""
    a = csv("results/phase22/price_scale_" + CALIB_TAG + "_sel.csv")
    return float(getattr(a[col], agg)())


def CLIP(clause, key):
    """One field of one clause's selection-offset clip record."""
    return float(js(C)["offset"][clause][key])


def LVL(clause, key):
    """One field of one clause's working-level projection record."""
    return float(js(C)["level"][clause][key])


def PREM_MODE(mode, key):
    """One statistic of one start-premise mode.

    Mode B is the envelope form of the premise, which the online layer settles
    with a feasibility solve from the carried state. Mode A is the e0 ball,
    which reuses the day-ahead nominal. They are reported as a partition of the
    certified starts, so Mode A counts the obligations the envelope form does
    not already carry.
    """
    a = csv(f"results/phase14/premise_enforced_obligations{SUFFIX_S}.csv")
    warm = a["warm"].astype(bool)
    sel = (~warm) if mode == "B" else (warm & (a["start_err_K"] <= 1.25))
    if key == "n":
        return int(sel.sum())
    if key == "fail":
        return int(a.loc[sel, "failed"].astype(bool).sum())
    if key == "domain":
        return int((sel & a["in_certified_domain"].astype(bool)).sum())
    if key == "maxerr":
        return float(a.loc[sel, "start_err_K"].max())
    raise KeyError(key)


def SENS_AT(param, col):
    """One perturbation of the envelope-level sensitivity sweep."""
    return csv(SENS).set_index("param")[col][param]


def STRESS_AT(scenario, arm, col):
    """One adversarial stress day, for one arm."""
    a = csv(STRESS)
    a = a[(a["scenario"] == scenario) & (a["controller"] == arm)]
    return a[col].iat[0]


def DMIN(d, col, agg="mean"):
    """One product duration on the full replay, aggregated as the table is."""
    a = csv(DUR)
    a = a[a["d_min"] == d]
    return getattr(a[col], agg)()


def KAPPA(k, col):
    """One row of the closed-loop volatility sweep, by the scaling factor."""
    return csv(VOL).set_index("kappa")[col][k]


def MW(n, col):
    """One campus size, per megawatt."""
    return csv(SCALE).set_index("campus_MW")[col][n]


def TD(dew, floor, col="certified_kW"):
    """One chiller turn-down floor at one hall dew point."""
    a = csv(TURN)
    return a[(a["T_dew_C"] == dew) & (a["floor_frac"] == floor)][col].iat[0]


def ON(dew, step, col="certified_kW"):
    """The envelope with the activation window starting at one step of the hour."""
    a = csv(ONSET)
    return a[(a["T_dew_C"] == dew) & (a["act_start_step"] == step)][col].iat[0]


def EX(dew, col):
    """One extreme the certified program admits at its deepest offer."""
    a = csv(EXTR)
    return a[a["T_dew_C"] == dew][col].iat[0]


def PI(spread, col):
    """One width of the interior search over the plant-parameter box."""
    a = csv(PINT)
    return a[a["spread"] == spread][col].iat[0]


def PE(spread, dew, col):
    """One width of the plant-parameter box, at one hall dew point."""
    a = csv(PENV)
    return a[(a["spread"] == spread) & (a["T_dew_C"] == dew)][col].iat[0]


def PC(offer, plant, col):
    """One arm of the parameter-robust closed loop."""
    a = csv(PCL)
    return a[(a["offer"] == offer) & (a["plant"] == plant)][col].iat[0]


def BL(delta, col):
    """The replay re-settled against a baseline off by `delta`."""
    a = csv(BASE)
    return a[np.isclose(a["baseline_error"], delta)][col].iat[0]


def PAR(eps_safe, eps_del, col):
    """One point of the joint risk-budget grid."""
    a = csv("results/phase16/risk_pareto_aci_sel_5seed.csv")
    return a[(a["eps_safe"] == eps_safe)
             & (a["eps_del"] == eps_del)][col].iat[0]


def PD(arm, col):
    """One arm's paired difference against ENCORE, with its interval."""
    return csv(PAIR).set_index("arm")[col][arm]


def B4W(tag, col, agg="mean", seeds=5):
    """ENCORE's own column from one replay variant, at a common seed prefix.

    The variants are replayed at five seeds and the design point at twenty.
    Common random numbers make seeds 0..4 the same days and the same activation
    calls in both, so restricting to that prefix is what makes the comparison
    matched rather than merely similar.
    """
    a = csv(f"results/phase6/metrics_20seed{SUFFIX}{tag}.csv")
    a = a[(a["controller"] == "B4") & (a["seed"] < seeds)]
    return float(getattr(a[col], agg)())


def PREMISE_MISS():
    """How many obligations missed the start premise, and out of how many."""
    a = csv(f"results/phase14/premise_enforced_obligations{SUFFIX_S}.csv")
    return int(len(a) - a["certified_start"].sum()), int(len(a))


def YRDAYS():
    """Days the year replay actually ran, and day-seeds, after the DST skips."""
    a = csv(f"results/phase6/metrics_20seed{SUFFIX}_yr_s5.csv")
    a = a[(a["controller"] == "B4") & (a["seed"] < 5)]
    return int(a["date"].nunique()), int(len(a))


WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
         6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
         15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
         19: "nineteen", 20: "twenty"}

ENV = {"csv": csv, "js": js, "np": np, "pd": pd, "M": M, "C": C, "OBL": OBL, "MP": MP,
       "CLIM": CLIM, "RULES": RULES, "PREM": PREM, "GAIN": GAIN, "MET": MET,
       "VOL": VOL, "SCALE": SCALE, "F3": F3, "DUR": DUR, "DMIN": DMIN,
       "PXS": PXS,
       "KAPPA_F": KAPPA_F,
       "SENS": SENS, "MISM": MISM, "PROD": PROD, "STRESS": STRESS,
       "ABL": ABL, "VAR": VAR,
       "TURN": TURN, "ONSET": ONSET, "EXTR": EXTR, "PENV": PENV, "PCL": PCL, "PINT": PINT, "PI": PI,
       "BASE": BASE, "PAIR": PAIR, "PD": PD, "PAR": PAR, "PARMAX": PARMAX, "WEAR": WEAR, "WEAR20": WEAR20, "VIOLRATIO": VIOLRATIO,
       "PREMISE_MISS_ENV": PREMISE_MISS_ENV,
       "COMMITTED_HOURS": COMMITTED_HOURS, "COVSEL": COVSEL,
       "COVBLOCK": COVBLOCK, "LIFESC": LIFESC, "PSCALE": PSCALE,
       "CLIP": CLIP, "LVL": LVL, "PREM_MODE": PREM_MODE, "LPT": LPT,
       "REAL": REAL,
       "YEAR_MW_YR": YEAR_MW_YR, "B4W": B4W,
       "PREMISE_MISS": PREMISE_MISS, "YRDAYS": YRDAYS,
       "YRM": YRM, "YRC": YRC, "PSM": PSM, "PSC": PSC,
       "PROV6": PROV6,
       "TD": TD, "ON": ON, "EX": EX, "PE": PE, "PC": PC, "BL": BL,
       "SENS_AT": SENS_AT, "STRESS_AT": STRESS_AT,
       "CODE": CODE, "SITE": SITE, "ARM": ARM, "LIFE": LIFE, "KAPPA": KAPPA, "MW": MW,
       "md_cov": md_cov}


# -------------------------------------------------------------------- registry
# (tag, section file, expression, format, the exact string the section carries)
#
# The format string is the paper's own rendering, so a claim written to one
# decimal is checked to one decimal and not to the precision of the CSV.

REGISTRY = [
    # ---- humidity, Table 5 and its discussion -----------------------------
    ("humidity.undried14", "results.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==14 and m_dot_air_kg_s==1.2')['q_undried_kW'].iat[0]", "{:.1f}", "tab:humidity"),
    ("humidity.best26.net", "results.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==26 and m_dot_air_kg_s==1.2')['q_best_net_kW'].iat[0]", "{:.1f}", "tab:humidity"),
    ("humidity.best26.power", "results.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==26 and m_dot_air_kg_s==1.2')['P_dehum_at_best_kW'].iat[0]",
     "{:.1f}", "tab:humidity"),
    ("humidity.best26.dew", "results.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==26 and m_dot_air_kg_s==1.2')['T_dew_in_best_C'].iat[0]", "{:.0f}", "tab:humidity"),
    ("humidity.airflow_double", "sweeps.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==26 and m_dot_air_kg_s==2.4')['q_best_net_kW'].iat[0]", "{:.1f}", "app:drying"),
    ("humidity.airflow_half", "sweeps.tex",
     "csv('results/phase15/humidity_airflow_sweep.csv').query("
     "'T_dew_amb_C==26 and m_dot_air_kg_s==0.6')['q_best_net_kW'].iat[0]", "{:.1f}", "app:drying"),

    # ---- the premise as an operating rule, run in closed loop --------------
    # The overlay held the plant fixed and so could not see the wear the
    # declined hours would have caused. These read the closed-loop replay.
    ("enf.mv", "supp_results.tex", "B4W('_premise', 'market_value_usd', seeds=20)",
     "{:.2f}", "tab:enforce"),
    ("enf.mv_scarcity", "supp_results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_premise.csv')"
     ".query('controller==\"B4\" and week==\"w03-jan-scarcity\"')"
     "['market_value_usd'].mean()", "{:.2f}", "tab:enforce"),
    ("enf.declined", "supp_results.tex",
     "B4W('_premise', 'n_declined', 'sum', seeds=20)", "{:.0f}", "tab:enforce"),
    ("enf.delivered", "supp_results.tex",
     "B4W('_premise', 'n_obligations', 'sum', seeds=20)", "{:.0f}", "tab:enforce"),
    ("enf.fail", "supp_results.tex",
     "B4W('_premise', 'n_delivery_failures', 'sum', seeds=20)", "{:.0f}",
     "tab:enforce"),
    ("enf.safety_epi", "supp_results.tex",
     "B4W('_premise', 'n_safety_episodes', 'sum', seeds=20)", "{:.0f}",
     "tab:enforce"),
    ("enf.safety_maxk", "supp_results.tex",
     "B4W('_premise', 'safety_episode_max_K', 'max', seeds=20)", "{:.2f}",
     "tab:enforce"),
    ("enf.strict_pen", "supp_results.tex",
     "B4W('_premise', 'declined_penalty_usd', seeds=20)", "{:.2f}",
     "tab:enforce"),
    ("enf.mv_strict", "supp_results.tex",
     "B4W('_premise', 'market_value_usd', seeds=20) - "
     "B4W('_premise', 'declined_penalty_usd', seeds=20)", "{:.2f}",
     "tab:enforce"),
    ("enf.mv_strict_scarcity", "supp_results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_premise.csv')"
     ".query('controller==\"B4\" and week==\"w03-jan-scarcity\"')"
     ".eval('market_value_usd - declined_penalty_usd').mean()", "{:.2f}",
     "tab:enforce"),
    ("enf.wear_saved", "supp_results.tex",
     "csv(MET).query('controller==\"B4\"')['degradation_usd'].mean() - "
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_premise.csv')"
     ".query('controller==\"B4\"')['degradation_usd'].mean()", "{:.2f}",
     "tab:enforce"),

    # ---- nesting of the two adaptive sets, Section 6 ----------------------
    ("nest.checked", "supp_results.tex", "js(PROV6)['nesting']['checked']", "{:.0f}"),
    ("nest.violated", "supp_results.tex", "js(PROV6)['nesting']['violated']", "{:.0f}"),
    ("nest.worst_ratio", "supp_results.tex",
     "js(PROV6)['nesting']['worst_face_ratio']", "{:.2f}"),
    # What the repair costs, against the same replay with it switched off. Both
    # arms run twenty seeds, so the comparison needs no seed prefix.
    ("nest.q_on", "supp_results.tex", "B4W('', 'sum_q_kW', seeds=20)", "{:.0f}"),
    ("nest.q_off", "supp_results.tex", "B4W('_nonest', 'sum_q_kW', seeds=20)", "{:.0f}"),
    ("nest.mv_on", "supp_results.tex", "B4W('', 'market_value_usd', seeds=20)", "{:.2f}"),
    ("nest.mv_off", "supp_results.tex",
     "B4W('_nonest', 'market_value_usd', seeds=20)", "{:.2f}"),
    ("nest.fail_on", "results.tex",
     "B4W('', 'n_delivery_failures', 'sum', seeds=20)", "{:.0f}"),
    ("nest.fail_off", "results.tex",
     "B4W('_nonest', 'n_delivery_failures', 'sum', seeds=20)", "{:.0f}"),
    ("nest.maxk_on", "results.tex",
     "B4W('', 'safety_episode_max_K', 'max', seeds=20)", "{:.2f}"),
    ("nest.maxk_off", "results.tex",
     "B4W('_nonest', 'safety_episode_max_K', 'max', seeds=20)", "{:.2f}"),

    # ---- who pays for the setpoint: the two deployment cases --------------
    ("drying.kw", "supp_results.tex", "js('results/phase15/drying_economics.json')['dry_kw_mean']", "{:.2f}"),
    ("drying.kwh", "results.tex", "js('results/phase15/drying_economics.json')['kwh_per_day']", "{:.0f}"),
    ("drying.rtm", "supp_results.tex", "js('results/phase15/drying_economics.json')['rtm_mean_usd_mwh']", "{:.2f}"),
    ("drying.cost_standing", "results.tex",
     "js('results/phase15/drying_economics.json')['cost_standing_usd_day']", "{:.2f}"),
    ("drying.cost_committed", "results.tex",
     "js('results/phase15/drying_economics.json')['cost_committed_usd_day']", "{:.3f}"),
    ("drying.mv_standing", "supp_results.tex",
     "js('results/phase15/drying_economics.json')['mv_case_b_standing']", "{:.2f}"),
    ("drying.mv_committed", "supp_results.tex",
     "js('results/phase15/drying_economics.json')['mv_case_b_committed']", "{:.2f}"),

    # ---- hall dew-point setpoint, Sections 3 and 6 ------------------------
    ("dew.setpoint", "framework.tex",
     "np.floor(csv('results/phase15/setpoint_knees.csv')['knee_C'].min())", "{:.0f}"),
    ("dew.knee_lo", "sweeps.tex",
     "csv('results/phase15/setpoint_knees.csv')['knee_C'].min()", "{:.2f}"),
    ("dew.knee_hi", "sweeps.tex",
     "csv('results/phase15/setpoint_knees.csv')['knee_C'].max()", "{:.2f}"),
    ("dew.budget_lo", "sweeps.tex",
     "csv('results/phase15/setpoint_knees.csv')['w_D_K'].min()", "{:.2f}"),
    ("dew.budget_hi", "sweeps.tex",
     "csv('results/phase15/setpoint_knees.csv')['w_D_K'].max()", "{:.2f}"),
    ("dew.outdoor_mean", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv')['mean_certified_kW'].iat[0]", "{:.1f}"),
    ("dew.outdoor_zero_pct", "sweeps.tex",
     "100 * csv('results/phase15/setpoint_sweep.csv')"
     "['hours_certifying_nothing'].iat[0]", "{:.1f}"),
    ("dew.set_mean", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_certified_kW'][8.0]", "{:.1f}"),
    ("dew.set_drying", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_drying_kW'][8.0]", "{:.1f}"),
    ("dew.set_net", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_net_kW'][8.0]", "{:.1f}"),
    ("dew.set10_net", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_net_kW'][10.0]", "{:.1f}"),
    ("dew.set9_net", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_net_kW'][9.0]", "{:.1f}"),
    ("dew.set7_net", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_net_kW'][7.0]", "{:.1f}"),
    ("dew.set6_net", "sweeps.tex",
     "csv('results/phase15/setpoint_sweep.csv').set_index('setpoint_C')"
     "['mean_net_kW'][6.0]", "{:.1f}"),

    # ---- what the day-ahead job forecast is worth, Section 6 ---------------
    ("jobaware.gain_pct_at_setpoint", "results.tex",
     "csv(GAIN).set_index('T_dew')['gain_pct'][8.0]", "{:.2f}"),
    ("jobaware.day_clim", "results.tex",
     "csv(GAIN).set_index('T_dew')['day_kW_climatology'][8.0]", "{:.0f}"),
    ("jobaware.day_job", "results.tex",
     "csv(GAIN).set_index('T_dew')['day_kW_jobaware'][8.0]", "{:.0f}"),

    # ---- time resolution, Section 3 ---------------------------------------
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("time.tau_j", "framework.tex",
    # "js('results/phase21/time_resolution.json')['tau_j_s']", "{:.0f}"),
    ("time.ctrl_150", "sweeps.tex",
     "-js('results/phase21/time_resolution.json')['by_control_step_K']['150.0']",
     "{:.2f}"),
    ("time.ctrl_100", "sweeps.tex",
     "-js('results/phase21/time_resolution.json')['by_control_step_K']['100.0']",
     "{:.2f}"),
    ("time.ctrl_60", "sweeps.tex",
     "-js('results/phase21/time_resolution.json')['by_control_step_K']['60.0']",
     "{:.2f}"),

    # ---- ten-week replay, Section 6 ---------------------------------------
    # `M` is the design point: eps_d = 0.3 under the causal price forecast.
    ("replay.scarcity_mv", "results.tex",
     "csv(M).query('week==\"w03-jan-scarcity\" and controller==\"B4\"')"
     "['mv_mean'].iat[0]", "{:.0f}", "tab:summary"),
    ("replay.obligations", "supp_results.tex",
     "js(C)['n_obligations']", "{:.0f}", "tab:premise"),
    ("replay.failures", "supp_results.tex",
     "js(C)['n_failures_total']", "{:.0f}", "tab:premise"),
    ("replay.fail_rate_pct", "supp_results.tex",
     "100 * js(C)['overall_failure_rate']", "{:.1f}", "tab:premise"),
    # The warm-start count is not printed on its own any more. The premise table
    # states its complement, the 90 in-envelope starts out of 219, and the
    # displaced-start row states the population the premise itself excludes,
    # which is the one the failures concentrate in. Registering a number the
    # table expresses only as a complement would check arithmetic rather than a
    # claim, so this entry is retired instead of being pointed somewhere loose.
    ("replay.clean_in_box", "supp_results.tex",
     "js(C)['failures_by_cause']['clean_in_box']", "{:.0f}", "tab:premise"),
    ("replay.safety_episodes", "results.tex",
     "js(C)['safety']['episodes_total']", "{:.0f}", "tab:summary"),
    ("replay.safety_in_box", "results.tex",
     "js(C)['safety']['episodes_in_safe_box']", "{:.0f}", "tab:summary"),
    # The same excursion depth the summary table carries, in the three places
    # the prose restates it. All three had drifted: two of them to 1.4 K and
    # one to a 1.5 K bound, against a table reading 0.5.
    ("replay.safety_max_prose", "results.tex",
     "js(C)['safety']['episode_max_K']", "{:.2f}"),
    ("replay.safety_episodes_prose", "results.tex",
     "js(C)['safety']['episodes_total']", "{:.0f}"),
    ("replay.stress_max_K", "results.tex",
     "STRESS_AT('burst', 'B4', 'viol_max_K')", "{:.1f}"),
    ("replay.safety_max_K", "results.tex",
     "js(C)['safety']['episode_max_K']", "{:.2f}", "tab:summary"),
    # The two modes the start premise is met by, from the same file the premise
    # table is built from. Mode B is the envelope form, which the online layer
    # settles with one feasibility solve from the carried state; Mode A is the
    # e0 ball, which reuses the day-ahead nominal. They partition the certified
    # starts, so Mode A is counted where the envelope form does not also hold.
    ("premise.modeA_starts", "supp_results.tex", "PREM_MODE('A', 'n')", "{:.0f}",
     "tab:premise"),
    ("premise.envelope_starts", "supp_results.tex", "PREM_MODE('B', 'n')", "{:.0f}",
     "tab:premise"),
    ("premise.modeA_fail", "supp_results.tex", "PREM_MODE('A', 'fail')", "{:.0f}",
     "tab:premise"),
    ("premise.modeB_fail", "supp_results.tex", "PREM_MODE('B', 'fail')", "{:.0f}",
     "tab:premise"),
    ("premise.modeA_domain", "supp_results.tex", "PREM_MODE('A', 'domain')",
     "{:.0f}", "tab:premise"),
    ("premise.modeB_domain", "supp_results.tex", "PREM_MODE('B', 'domain')",
     "{:.0f}", "tab:premise"),
    ("premise.modeA_maxerr", "supp_results.tex", "PREM_MODE('A', 'maxerr')",
     "{:.2f}", "tab:premise"),
    ("premise.certified_starts", "supp_results.tex",
     "csv('results/phase14/premise_enforced_obligations_aci_sel.csv')"
     "['certified_start'].sum()", "{:.0f}", "tab:premise"),
    # The circulation term the settlement books at nominal flow, against what
    # the realized plan actually draws. The gap is the margin the constant-pump
    # convention leaves the delivery clause, and phase15b checks its sign.
    ("pump.booked_kW", "supp_method.tex", "js(REAL)['P_pump_booked_kW']",
     "{:.1f}"),
    ("pump.slack_min_kW", "supp_method.tex", "js(REAL)['pump_slack_min_kW']",
     "{:.1f}"),
    ("pump.slack_max_kW", "supp_method.tex", "js(REAL)['pump_slack_max_kW']",
     "{:.1f}"),
    # What the activation-time solve costs, measured on the design-point
    # construction. The median and the worst of 200 solves, not an upper
    # percentile: the problem is one size, so the tail of the sample is the
    # operating system's scheduler and repeated runs move it between 2.7 and
    # 4.2 ms while the median holds.
    ("lp.n_vars", "framework.tex", "js(LPT)['n_vars']", "{:.0f}"),
    ("lp.n_rows", "framework.tex", "js(LPT)['n_rows']", "{:.0f}"),
    ("lp.ms_median", "framework.tex", "js(LPT)['ms_median']", "{:.2f}"),
    ("lp.ms_max", "framework.tex", "js(LPT)['ms_max']", "{:.2f}"),
    ("lp.n_solves", "framework.tex", "js(LPT)['n_solves']", "{:.0f}"),
    ("lp.ms_median_intro", "supp_results.tex", "js(LPT)['ms_median']",
     "{:.2f}"),
    ("lp.ms_median_results", "supp_results.tex", "js(LPT)['ms_median']", "{:.2f}",
     "tab:premise"),

    ("replay.trace_days", "supp_results.tex",
     "js(C)['n_trace_days']", "{:.0f}", "tab:premise"),
    ("replay.cluster_hi_pct", "supp_results.tex",
     "100 * js(C)['cold_start_ci95_by_trace_day'][1]", "{:.1f}", "tab:premise"),
    ("replay.cp_hi_pct", "supp_results.tex",
     "100 * js(C)['cold_start_ci95'][1]", "{:.1f}", "tab:premise"),

    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("replay.value_share_pct", "results.tex",
    # "100 * csv(M).query('controller==\"B4\"')['mv_mean'].mean() / "
    # "csv(M).query('controller==\"B2\"')['mv_mean'].mean()", "{:.1f}",
    # "tab:summary"),
    ("replay.det_viol_day_seeds", "results.tex",
     "(csv(MET).query('controller==\"B2\"')['T_viol_K'] > 0).sum()", "{:.0f}",
     "tab:summary"),

    # ---- what the price information is worth, Section 6 --------------------
    ("price.causal_tenweek", "results.tex",
     "csv(M).query('controller==\"B4\"')['mv_mean'].mean()", "{:.2f}", "tab:priceinfo"),
    ("price.perfect_tenweek", "results.tex",
     "csv(MP).query('controller==\"B4\"')['mv_mean'].mean()", "{:.2f}", "tab:priceinfo"),
    ("price.causal_scarcity", "results.tex",
     "csv(M).query('controller==\"B4\" and week==\"w03-jan-scarcity\"')"
     "['mv_mean'].iat[0]", "{:.2f}", "tab:priceinfo"),
    ("price.perfect_scarcity", "results.tex",
     "csv(MP).query('controller==\"B4\" and week==\"w03-jan-scarcity\"')"
     "['mv_mean'].iat[0]", "{:.2f}", "tab:priceinfo"),
    ("price.causal_best", "results.tex",
     "csv(M).query('controller==\"B4\"')['mv_mean'].max()", "{:.2f}", "tab:priceinfo"),
    ("price.causal_committed", "results.tex",
     "csv(M).query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}", "tab:priceinfo"),
    ("price.perfect_committed", "results.tex",
     "csv(MP).query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}", "tab:priceinfo"),

    ("wall.plateau_kW", "results.tex",
     "csv(KAPPA_F)['Ft30_kW'].max()", "{:.1f}", "fig:F1"),
    ("wall.k065_kW", "results.tex",
     "csv(KAPPA_F).set_index('kappa')['Ft30_kW'][0.65]", "{:.0f}",
     "fig:F1"),

    # ---- four climates, Section 6 ------------------------------------------
    # Each site's committed depth, worst beyond-domain excursion, and the two
    # counts the certificate claim rests on.
    ("climate.kmia_committed", "sweeps.tex", "SITE('kmia', 'committed_kW_day')", "{:.0f}", "tab:climate"),
    ("climate.kiah_committed", "sweeps.tex", "SITE('kiah', 'committed_kW_day')", "{:.0f}", "tab:climate"),
    ("climate.kphx_committed", "sweeps.tex", "SITE('kphx', 'committed_kW_day')", "{:.0f}", "tab:climate"),
    ("climate.kden_committed", "sweeps.tex", "SITE('kden', 'committed_kW_day')", "{:.0f}", "tab:climate"),
    ("climate.kmia_dew", "sweeps.tex", "SITE('kmia', 'T_dew_mean_C')", "{:.1f}", "tab:climate"),
    ("climate.kden_dew", "sweeps.tex", "SITE('kden', 'T_dew_mean_C')", "{:.1f}", "tab:climate"),
    ("climate.kmia_bound", "sweeps.tex", "SITE('kmia', 'dew_bound_safe_K')",
     "{:.1f}", "tab:climate"),
    ("climate.kiah_bound", "sweeps.tex", "SITE('kiah', 'dew_bound_safe_K')",
     "{:.1f}", "tab:climate"),
    ("climate.kphx_bound", "sweeps.tex", "SITE('kphx', 'dew_bound_safe_K')",
     "{:.1f}", "tab:climate"),
    ("climate.kden_bound", "sweeps.tex", "SITE('kden', 'dew_bound_safe_K')",
     "{:.1f}", "tab:climate"),
    ("climate.kphx_std", "sweeps.tex", "SITE('kphx', 'dew_resid_std_K')",
     "{:.2f}", "tab:climate"),
    ("climate.kden_std", "sweeps.tex", "SITE('kden', 'dew_resid_std_K')",
     "{:.2f}", "tab:climate"),
    ("climate.worst_excursion", "sweeps.tex",
     "csv(CLIM)['episode_max_K'].max()", "{:.2f}", "tab:climate"),

    # ---- four offer rules head to head, Section 6 ---------------------------
    ("rules.b4_mv", "sweeps.tex", "ARM('B4', 'mv_tenweek')", "{:.2f}", "tab:r26"),
    ("rules.b4_committed", "sweeps.tex", "B4W('', 'sum_q_kW', seeds=20)", "{:.0f}", "tab:r26"),
    ("rules.b4_excursion", "sweeps.tex", "ARM('B4', 'episode_max_K')", "{:.2f}", "tab:r26"),
    ("rules.b9_mv", "sweeps.tex", "ARM('B9', 'mv_tenweek')", "{:.2f}", "tab:r26"),
    ("rules.b9_committed", "sweeps.tex", "ARM('B9', 'committed_kW_day')", "{:.0f}", "tab:r26"),
    ("rules.b9_excursion", "sweeps.tex", "ARM('B9', 'episode_max_K')", "{:.2f}", "tab:r26"),
    ("rules.b11_mv", "sweeps.tex", "ARM('B11', 'mv_tenweek')", "{:.2f}", "tab:r26"),
    ("rules.b11_excursion", "sweeps.tex", "ARM('B11', 'episode_max_K')", "{:.2f}", "tab:r26"),

    # ---- component ablations, Section 6 ------------------------------------
    ("abl.nested_mv", "sweeps.tex", "VAR('nested', 'mv')", "{:.2f}",
     "tab:ablation"),
    ("abl.nested_q", "sweeps.tex", "VAR('nested', 'sum_q_kW')", "{:.0f}",
     "tab:ablation"),
    ("abl.single03_maxK", "sweeps.tex", "VAR('single03', 'viol_K', 'max')",
     "{:.2f}", "tab:ablation"),
    ("abl.nolowerface_maxK", "sweeps.tex",
     "VAR('nolowerface', 'viol_K', 'max')", "{:.2f}", "tab:ablation"),
    ("abl.windowonly_cib", "sweeps.tex",
     "VAR('windowonly', 'clean_in_box', 'sum')", "{:.0f}", "tab:ablation"),
    # The three percentages the ablation paragraph argues from. All three
    # moved with the count-form offset and nothing named any of them.
    ("abl.single03_deeper_pct", "sweeps.tex",
     "100 * (VAR('single03', 'sum_q_kW') / VAR('nested', 'sum_q_kW') - 1)",
     "{:.1f}"),
    ("abl.windowonly_fail_pct", "sweeps.tex",
     "100 * VAR('windowonly', 'n_fail', 'sum') / "
     "VAR('windowonly', 'n_obl', 'sum')", "{:.1f}"),
    ("abl.marksonly_richer_pct", "sweeps.tex",
     "100 * (VAR('marksonly', 'mv') / VAR('nested', 'mv') - 1)", "{:.1f}"),
    ("abl.marksonly_q", "sweeps.tex", "VAR('marksonly', 'sum_q_kW')",
     "{:.0f}", "tab:ablation"),
    ("abl.outdoordew_mv", "sweeps.tex", "VAR('outdoordew', 'mv')",
     "{:.2f}", "tab:ablation"),
    ("abl.perfectpx_mv", "sweeps.tex", "VAR('perfectpx', 'mv')",
     "{:.2f}", "tab:ablation"),
    ("abl.marksonly_intrastep_K", "sweeps.tex",
     "js('results/phase2/intrastep_ablation.json')['by_construction']"
     "['marks only']['worst_excursion_K']", "{:.2f}", "tab:ablation"),
    # The other half of the same comparison. The paper quoted it in three
    # places and registered none of them, which is why it read 0.027 in two and
    # 0.026 in the third off one artifact.
    ("abl.intrastep_n", "sweeps.tex",
     "js('results/phase2/intrastep_ablation.json')['by_construction']"
     "['reported (4 rows + 0.05 K)']['n']", "{:.0f}"),
    ("abl.reported_intrastep_K", "sweeps.tex",
     "-js('results/phase2/intrastep_ablation.json')['by_construction']"
     "['reported (4 rows + 0.05 K)']['worst_excursion_K']", "{:.3f}",
     "tab:ablation"),

    # ---- model and product sensitivity, Section 6 --------------------------
    ("sens.nominal_set", "sweeps.tex", "SENS_AT('nominal', 'F30_set_kW')",
     "{:.1f}", "tab:sens"),
    ("sens.nominal_dry", "sweeps.tex", "SENS_AT('nominal', 'F30_dry_kW')",
     "{:.1f}", "tab:sens"),
    ("sens.deltac_dry", "sweeps.tex",
     "SENS_AT('delta_c +1K', 'F30_dry_kW')", "{:.1f}", "tab:sens"),
    ("sens.cw_lo_set", "sweeps.tex", "SENS_AT('C_w -20%', 'F30_set_kW')",
     "{:.1f}", "tab:sens"),
    ("sens.cw_hi_set", "sweeps.tex", "SENS_AT('C_w +20%', 'F30_set_kW')",
     "{:.1f}", "tab:sens"),
    ("sens.mismatch_max_K", "sweeps.tex", "csv(MISM)['viol_K'].max()",
     "{:.1f}", "tab:sens"),

    # ---- adversarial stress days, Section 6 --------------------------------
    ("stress.burst_b4_K", "sweeps.tex",
     "STRESS_AT('burst', 'B4', 'viol_max_K')", "{:.2f}", "tab:stress"),
    ("stress.burst_b2_K", "sweeps.tex",
     "STRESS_AT('burst', 'B2', 'viol_max_K')", "{:.2f}", "tab:stress"),
    ("stress.dew_b2_K", "sweeps.tex",
     "STRESS_AT('dew_shift', 'B2', 'viol_max_K')", "{:.2f}", "tab:stress"),
    ("stress.burst_b4_pen", "sweeps.tex",
     "STRESS_AT('burst', 'B4', 'penalty')", "{:.2f}", "tab:stress"),

    # ---- product duration and the supply curve, Section 6 ------------------
    # The delivery ratios of the two durations, in both files that state them.
    # The supplement was regenerated and the main text's pointer paragraph was
    # not, so the two disagreed at the third decimal on unrounded values that
    # differ. Neither copy was registered.
    ("duration.ratio60", "sweeps.tex", "DMIN(60, 'delivery_ratio')",
     "{:.3f}", "tab:duration"),
    ("duration.ratio30", "sweeps.tex", "DMIN(30, 'delivery_ratio')",
     "{:.3f}", "tab:duration"),
    ("duration.ratio60_results", "results.tex", "DMIN(60, 'delivery_ratio')",
     "{:.3f}"),
    ("duration.ratio30_results", "results.tex", "DMIN(30, 'delivery_ratio')",
     "{:.3f}"),
    ("duration.mv60", "sweeps.tex", "DMIN(60, 'market_value_usd')", "{:.2f}",
     "tab:duration"),
    ("duration.committed60", "sweeps.tex", "DMIN(60, 'sum_q_kW')", "{:.0f}",
     "tab:duration"),
    ("duration.obl60", "sweeps.tex", "DMIN(60, 'n_obligations', 'sum')",
     "{:.0f}", "tab:duration"),
    ("duration.fail60", "sweeps.tex",
     "DMIN(60, 'n_delivery_failures', 'sum')", "{:.0f}", "tab:duration"),
    ("supply.scarcity_hi_kW", "sweeps.tex",
     "csv(F3).query('c_deg==0.5')['sum_q_kW'].max()", "{:.0f}", "sup:supply"),
    ("supply.scarcity_lo_kW", "sweeps.tex",
     "csv(F3).query('c_deg==50')['sum_q_kW'].max()", "{:.0f}", "sup:supply"),

    # ---- price level, Section 6 --------------------------------------------
    ("price.scale_lo_committed", "sweeps.tex",
     "csv(PXS).set_index('price_scale')['committed_kW_day'][0.25]",
     "{:.0f}", "tab:pricescale"),
    ("price.scale_hi_committed", "sweeps.tex",
     "csv(PXS).set_index('price_scale')['committed_kW_day'][4.0]",
     "{:.0f}", "tab:pricescale"),
    ("price.scale_lo_mv", "sweeps.tex",
     "csv(PXS).set_index('price_scale')['mv_tenweek_usd_day'][0.25]",
     "{:.2f}", "tab:pricescale"),
    ("price.scale_hi_mv", "sweeps.tex",
     "csv(PXS).set_index('price_scale')['mv_tenweek_usd_day'][4.0]",
     "{:.2f}", "tab:pricescale"),
    ("price.scale_hi_excursion", "sweeps.tex",
     "csv(PXS).set_index('price_scale')['episode_max_K'][4.0]",
     "{:.2f}", "tab:pricescale"),
    ("price.scale_cib", "sweeps.tex",
     "csv(PXS)['fail_clean_in_box'].sum()", "{:.0f}", "tab:pricescale"),

    # ---- the life law behind the lifetime ratio, Section 6 -----------------
    ("life.cm_exponent", "results.tex",
     "CODE('encore.plant.fatigue', 'COFFIN_MANSON_M')", "{:.1f}"),
    ("life.activation_eV", "sweeps.tex",
     "CODE('encore.plant.fatigue', 'ACTIVATION_EV')", "{:.3f}"),

    # ---- campus scale and workload volatility, Section 6 -------------------
    ("scale.mv_1MW", "sweeps.tex", "MW(1, 'mv_mean_usd_day_MW')", "{:.2f}",
     "tab:volatility"),
    ("scale.mv_20MW", "sweeps.tex", "MW(20, 'mv_mean_usd_day_MW')", "{:.2f}",
     "tab:volatility"),
    ("scale.p05_1MW", "sweeps.tex", "MW(1, 'mv_p05_usd_day_MW')", "{:.1f}",
     "tab:volatility"),
    ("scale.negdays_1MW", "sweeps.tex",
     "100 * MW(1, 'days_with_negative_mv')", "{:.1f}", "tab:volatility"),
    ("scale.negdays_20MW", "sweeps.tex",
     "100 * MW(20, 'days_with_negative_mv')", "{:.1f}", "tab:volatility"),
    ("scale.violdays_1MW", "sweeps.tex",
     "100 * MW(1, 'campus_days_with_a_violation')", "{:.1f}", "tab:volatility"),
    ("scale.violdays_20MW", "sweeps.tex",
     "100 * MW(20, 'campus_days_with_a_violation')", "{:.1f}", "tab:volatility"),
    ("vol.mv_k1", "sweeps.tex", "KAPPA(1.0, 'mv_tenweek')", "{:.2f}",
     "tab:volatility"),
    ("vol.mv_k05", "sweeps.tex", "KAPPA(0.5, 'mv_tenweek')", "{:.2f}",
     "tab:volatility"),
    ("vol.idle_viol_k15", "sweeps.tex",
     "KAPPA(1.5, 'idle_viol_day_seeds')", "{:.0f}", "tab:volatility"),
    ("vol.idle_max_k15", "sweeps.tex",
     "KAPPA(1.5, 'idle_viol_max_K')", "{:.2f}", "tab:volatility"),
    ("vol.det_added_k15", "sweeps.tex",
     "KAPPA(1.5, 'det_added_K')", "{:.2f}", "tab:volatility"),
    ("vol.det_added_k05", "sweeps.tex",
     "KAPPA(0.5, 'det_added_K')", "{:.2f}", "tab:volatility"),

    # ---- lifetime, Section 6 ------------------------------------------------
    ("life.encore_delta_pct", "sweeps.tex",
     "LIFE('B4', 'life_fraction_delta_pct')", "{:.1f}", "tab:lifetime"),
    ("life.det_delta_pct", "sweeps.tex",
     "LIFE('B2', 'life_fraction_delta_pct')", "{:.1f}", "tab:lifetime"),
    ("life.encore_Tmax", "supp_results.tex", "LIFE('B4', 'T_j_max_C')", "{:.1f}"),
    ("life.det_Tmax", "results.tex", "LIFE('B2', 'T_j_max_C')", "{:.1f}"),

    # ---- premise enforced at activation, Section 6 --------------------------
    # The settlement overlay's own market value is no longer quoted. It scored
    # the rule by re-settling a trajectory that had already delivered, which
    # holds the wear fixed, and the closed-loop run above replaced it. phase14
    # still supplies the premise accounting of Table~\ref{tab:premise}, so its
    # other entries stay.

    # ---- the three constructions on the same held-out hours ----------------
    ("cover.fixed_marginal", "coverage_props.tex",
     "md_cov('results/phase12/NUMBERS_REPORT_mondrian.md', 'all', "
     "'delivery')", "{:.3f}"),
    ("cover.fixed_committed", "supp_results.tex",
     "md_cov('results/phase12/NUMBERS_REPORT_mondrian.md', 'committed', "
     "'delivery')", "{:.3f}", "tab:coverage"),
    ("cover.adaptive_committed", "supp_results.tex",
     "md_cov('results/phase12/NUMBERS_REPORT_aci.md', 'committed', "
     "'delivery')", "{:.3f}", "tab:coverage"),
    ("cover.offset_committed", "supp_results.tex",
     "md_cov('results/phase12/NUMBERS_REPORT_aci_sel.md', 'committed', "
     "'delivery')", "{:.3f}", "tab:coverage"),

    # ---- the paired trace-day test of the offset, Section 6 ----------------
    # Each arm's own interval is wide because sixteen days is not many, and most
    # of that width is shared between the two arms. The paired difference is the
    # statistic the design question actually asks about, so it is what the text
    # quotes and what is checked here.
    ("offset.paired_del", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['delivery']['diff']",
     "{:+.3f}", "tab:coverage"),
    ("offset.paired_del_lo", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['delivery']['diff_ci_lo']",
     "{:+.3f}", "tab:coverage"),
    ("offset.paired_del_hi", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['delivery']['diff_ci_hi']",
     "{:+.3f}", "tab:coverage"),
    ("offset.paired_safe", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['safety']['diff']",
     "{:+.3f}", "tab:coverage"),
    ("offset.paired_safe_lo", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['safety']['diff_ci_lo']",
     "{:+.3f}", "tab:coverage"),
    ("offset.paired_safe_hi", "supp_results.tex",
     "js('results/phase12/offset_paired.json')['safety']['diff_ci_hi']",
     "{:+.3f}", "tab:coverage"),

    # ---- what the selection offset costs, Section 6 -------------------------
    # What the offset costs, which the paragraph now states as a percentage
    # because it stopped being small. Nothing named it before.
    ("offset.depth_cost_pct", "supp_results.tex",
     "100 * (1 - B4W('', 'sum_q_kW', seeds=20) / "
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci.csv')"
     ".query('controller==\"B4\"')['sum_q_kW'].mean())", "{:.1f}",
     "tab:coverage"),
    ("offset.depth_on", "supp_results.tex",
     "csv(MET).query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}",
     "tab:coverage"),
    ("offset.depth_off", "supp_results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci.csv')"
     ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}",
     "tab:coverage"),
    ("offset.mv_off", "supp_results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci.csv')"
     ".query('controller==\"B4\"')['market_value_usd'].mean()", "{:.2f}",
     "tab:coverage"),

    # ---- what the calibration is built from, Section 5 ---------------------
    ("calib.records_per_block", "setup.tex",
     "js('results/phase12/calibration_sizes.json')['cal_records_per_block']",
     "{:.0f}"),
    ("calib.min_n_maxscore", "setup.tex",
     "js('results/phase12/calibration_sizes.json')['min_n_maxscore_safe']",
     "{:.0f}"),
    ("calib.min_n_bonferroni", "setup.tex",
     "js('results/phase12/calibration_sizes.json')['min_n_bonferroni_safe']",
     "{:.0f}"),

    # ---- what the forecast's own fitting costs the calibration, Appendix ---
    # Percentages, so the registered value is (ratio - 1) * 100.
    ("leak.median_pct", "coverage_props.tex",
     "(np.median([v for r in js('results/phase12/forecast_leakage.json')"
     "['box_ratio_safety'].values() for v in r]) - 1) * 100", "{:.1f}"),
    ("leak.worst_pct", "coverage_props.tex",
     "(js('results/phase12/forecast_leakage.json')['worst_face_ratio']"
     " - 1) * 100", "{:.0f}"),
    ("leak.dew_pct", "coverage_props.tex",
     "np.abs(np.median([r[2] for r in "
     "js('results/phase12/forecast_leakage.json')"
     "['box_ratio_safety'].values()]) - 1) * 100", "{:.1f}"),

    # ---- how far the workload drifts between the two blocks, Appendix ------
    ("drift.peak_ratio", "coverage_props.tex",
     "js('results/phase12/block_drift.json')['ratio_peak_W']", "{:.2f}"),
    ("drift.energy_ratio", "coverage_props.tex",
     "js('results/phase12/block_drift.json')['ratio_energy_J']", "{:.2f}"),
    ("drift.dew_ratio", "coverage_props.tex",
     "js('results/phase12/block_drift.json')['ratio_dew_K']", "{:.2f}"),

    # ---- what the hall dew-point setpoint buys, Section 6 ------------------
    ("setpoint.committed_on", "results.tex",
     "csv('results/phase6/metrics_20seed_kappa1_aci_sel_s5.csv')"
     ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),
    ("setpoint.committed_off", "results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_nodry_s5.csv')"
     ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),
    ("setpoint.mv_off", "results.tex",
     "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_nodry_s5.csv')"
     ".query('controller==\"B4\"')['market_value_usd'].mean()", "{:.2f}"),

    # ---- plant validation, Section 5 --------------------------------------
    ("plant.supply_sweep_pct", "setup.tex",
     "csv('results/phase10/validation_summary.csv').set_index('metric')"
     "['value']['supply_sweep_reduction_pct']", "{:.1f}"),
    ("plant.frozen_cop_worst_pct", "supp_setup.tex",
     "csv('results/phase10/validation_summary.csv').set_index('metric')"
     "['value']['frozen_cop_max_rel_err_pct_3state']", "{:.0f}"),
    # The manuscript writes this one signed, as the direction is the point.
    ("plant.frozen_cop_mean_pct", "supp_setup.tex",
     "csv('results/phase10/validation_summary.csv').set_index('metric')"
     "['value']['frozen_cop_mean_rel_err_pct_3state']", "{:.1f}"),

    # ---- envelope geometry, Section 4 -------------------------------------
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("vb.median_rel_err", "framework.tex",
    # "100 * js('results/phase2/geometry_summary.json')['vb_median_rel_err_d_ge_15']",
    # "{:.1f}"),
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("vb.worst_rel_err", "framework.tex",
    # "100 * js('results/phase2/geometry_summary.json')['vb_worst_rel_err_d_ge_15']",
    # "{:.1f}"),

    # ---- the joint risk-budget grid, Section 6 ----------------------------
    # The two factors the section argues from. They were prose-only until a
    # re-run moved them, so they are pinned to the grid that produces them.
    # Both factors are prose, so they are scoped to the paragraph that argues
    # from them and not to the table in the supplement. Scoped to the table, the
    # delivery factor matched a delivery-ratio cell of 1.00 and checked nothing.
    # RETIRED (revision r1): the risk-level grid is now the 20-seed grid of E6 (results/revision_r1/E6), which replaced the five-seed grid this entry reads (R2.7, R1.4b)
    # ("pareto.safety_factor", "results.tex",
    # "PAR(0.10, 0.3, 'mv_usd_day') / PAR(0.01, 0.3, 'mv_usd_day')", "{:.2f}",
    # "par:budgets"),
    # RETIRED (revision r1): the risk-level grid is now the 20-seed grid of E6 (results/revision_r1/E6), which replaced the five-seed grid this entry reads (R2.7, R1.4b)
    # ("pareto.delivery_factor", "results.tex",
    # "PAR(0.05, 0.5, 'mv_usd_day') / PAR(0.05, 0.1, 'mv_usd_day')", "{:.2f}",
    # "par:budgets"),
    ("pareto.design_mv", "sweeps.tex", "PAR(0.05, 0.3, 'mv_usd_day')",
     "{:.2f}", "tab:pareto"),
    ("pareto.design_comm", "sweeps.tex", "PAR(0.05, 0.3, 'committed_kW_day')",
     "{:.0f}", "tab:pareto"),
    # RETIRED (revision r1): the risk-level grid is now the 20-seed grid of E6 (results/revision_r1/E6), which replaced the five-seed grid this entry reads (R2.7, R1.4b)
    # ("pareto.depth_lo", "sweeps.tex", "PAR(0.05, 0.1, 'committed_kW_day')",
    # "{:.0f}", "tab:pareto"),
    # RETIRED (revision r1): the risk-level grid is now the 20-seed grid of E6 (results/revision_r1/E6), which replaced the five-seed grid this entry reads (R2.7, R1.4b)
    # ("pareto.depth_hi", "sweeps.tex", "PAR(0.05, 0.5, 'committed_kW_day')",
    # "{:.0f}", "tab:pareto"),
    ("pareto.cib_total", "sweeps.tex",
     "csv('results/phase16/risk_pareto_aci_sel_5seed.csv')"
     "['fail_clean_in_box'].sum()", "{:.0f}", "tab:pareto"),
    # What each step of the safety budget buys and what it costs. The
    # paragraph's whole claim is that the second step is the expensive one, and
    # until now the four numbers carrying it were prose nobody checked.
    # RETIRED (revision r1): the risk-level grid is now the 20-seed grid of E6 (results/revision_r1/E6), which replaced the five-seed grid this entry reads (R2.7, R1.4b)
    # ("pareto.step_lo_usd", "sweeps.tex",
    # "PAR(0.05, 0.3, 'mv_usd_day') - PAR(0.01, 0.3, 'mv_usd_day')", "{:.2f}",
    # "par:grid"),
    ("pareto.step_hi_usd", "sweeps.tex",
     "PAR(0.10, 0.3, 'mv_usd_day') - PAR(0.05, 0.3, 'mv_usd_day')", "{:.2f}",
     "par:grid"),
    ("pareto.depth_eps001", "sweeps.tex", "PARMAX(0.01)", "{:.2f}",
     "par:grid"),
    ("pareto.depth_eps005", "sweeps.tex", "PARMAX(0.05)", "{:.2f}",
     "par:grid"),
    ("pareto.depth_eps010", "sweeps.tex", "PARMAX(0.10)", "{:.2f}",
     "par:grid"),
    ("pareto.step_hi_K", "sweeps.tex", "PARMAX(0.10) - PARMAX(0.05)",
     "{:.2f}", "par:grid"),

    # ---- what the plant's own energy bill does to value, Section 6 --------
    # Market value is capacity revenue net of the cost of moving cooling energy
    # between hours, and the sweep only reads as a mechanism if both are pinned.
    ("volat.rev_k05", "sweeps.tex", "KAPPA(0.50, 'capacity_revenue_usd')",
     "{:.2f}", "par:volatility"),
    ("volat.rev_k075", "sweeps.tex", "KAPPA(0.75, 'capacity_revenue_usd')",
     "{:.2f}", "par:volatility"),
    ("volat.rev_k1", "sweeps.tex", "KAPPA(1.00, 'capacity_revenue_usd')",
     "{:.2f}", "par:volatility"),
    ("volat.net_k1", "sweeps.tex",
     "KAPPA(1.00, 'mv_tenweek') - KAPPA(1.00, 'capacity_revenue_usd')",
     "{:.2f}", "par:volatility"),
    ("volat.net_k05", "sweeps.tex",
     "KAPPA(0.50, 'capacity_revenue_usd') - KAPPA(0.50, 'mv_tenweek')",
     "{:.2f}", "par:volatility"),
    ("volat.depth_k05", "sweeps.tex", "KAPPA(0.50, 'committed_kW_day')",
     "{:.0f}", "par:volatility"),

    # ---- the abstract, which is the part a reader quotes ------------------
    # It states the headline depth, the value it returns, and the count the
    # uncertified comparison rests on. Every other figure it used to repeat
    # is registered where it is derived, in the results or the conclusion,
    # so nothing lost a guard when the abstract came down to its limit.
    # The abstract now names what premise enforcement costs, because removing
    # every failure by standing down on more than half the calls reads as a
    # free lunch when only the removal is stated.
    # RETIRED (revision r1): the Abstract no longer quotes it; the revision's front matter quotes the ten-week 57-to-2 comparison, the two market years and the ECRS band (R1.4a, R2.4, R2.2), and the number stays checked in its results section
    # ("abstract.enf_declined", "main.tex",
    # "B4W('_premise', 'n_declined', 'sum', seeds=20)", "{:.0f}"),
    # RETIRED (revision r1): the Abstract no longer quotes it; the revision's front matter quotes the ten-week 57-to-2 comparison, the two market years and the ECRS band (R1.4a, R2.4, R2.2), and the number stays checked in its results section
    # ("abstract.activations", "main.tex", "js(C)['n_obligations']", "{:.0f}"),
    # RETIRED (revision r1): the Abstract no longer quotes it; the revision's front matter quotes the ten-week 57-to-2 comparison, the two market years and the ECRS band (R1.4a, R2.4, R2.2), and the number stays checked in its results section
    # ("abstract.committed", "main.tex", "B4W('', 'sum_q_kW', 'mean', 20)",
    # "{:.0f}"),
    # RETIRED (revision r1): the Abstract no longer quotes it; the revision's front matter quotes the ten-week 57-to-2 comparison, the two market years and the ECRS band (R1.4a, R2.4, R2.2), and the number stays checked in its results section
    # ("abstract.mv", "main.tex", "B4W('', 'market_value_usd', 'mean', 20)",
    # "{:.2f}"),
    # RETIRED (revision r1): the Abstract no longer quotes it; the revision's front matter quotes the ten-week 57-to-2 comparison, the two market years and the ECRS band (R1.4a, R2.4, R2.2), and the number stays checked in its results section
    # ("abstract.det_viol", "main.tex",
    # "(csv(MET).query('controller==\"B2\"')['T_viol_K'] > 1e-6).sum()",
    # "{:.0f}"),

    # ---- the conclusion's own copy of the price-information comparison ------
    # It restates the two committed depths in prose. Nothing was registered
    # against that sentence, so it kept 143.8 after the projection re-run moved
    # the causal column to 142.7, which is the same failure mode the conclusion
    # showed a round ago.
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.committed_causal", "conclusion.tex",
    # "csv(MET).query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.1f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.committed_perfect", "conclusion.tex",
    # "csv(MP).query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.1f}"),

    # ---- the prose around the tables, which the tables' own guards missed --
    # Round 9. Six stale numbers were found in running text: the abstract's
    # capacity-hour unit, the introduction's value share, the setup's design
    # depth, the conclusion's premise-enforced result, and two single-budget
    # comparisons. Every one sat in a file with almost no registered entries.
    # RETIRED (revision r1): the Introduction no longer quotes it (R1.4a, R1.5); the number stays checked in its results section
    # ("intro.committed", "introduction.tex", "B4W('', 'sum_q_kW', 'mean', 20)",
    # "{:.0f}"),
    # RETIRED (revision r1): the Introduction no longer quotes it (R1.4a, R1.5); the number stays checked in its results section
    # ("intro.mv", "introduction.tex", "B4W('', 'market_value_usd', 'mean', 20)",
    # "{:.2f}"),
    # RETIRED (revision r1): the Introduction no longer quotes it (R1.4a, R1.5); the number stays checked in its results section
    # ("intro.value_share_pct", "introduction.tex",
    # "100 * csv(M).query('controller==\"B4\"')['mv_mean'].mean() / "
    # "csv(M).query('controller==\"B2\"')['mv_mean'].mean()", "{:.0f}"),
    # RETIRED (revision r1): the Introduction no longer quotes it (R1.4a, R1.5); the number stays checked in its results section
    # ("intro.det_viol", "introduction.tex",
    # "(csv(MET).query('controller==\"B2\"')['T_viol_K'] > 1e-6).sum()",
    # "{:.0f}"),
    ("intro.encore_viol", "introduction.tex",
     "(csv(MET).query('controller==\"B4\"')['T_viol_K'] > 1e-6).sum()",
     "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.enf_mv_strict", "conclusion.tex",
    # "B4W('_premise', 'market_value_usd', seeds=20) - "
    # "B4W('_premise', 'declined_penalty_usd', seeds=20)", "{:.2f}"),
    ("setup.design_depth", "setup.tex", "B4W('', 'sum_q_kW', 'mean', 20)",
     "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.committed", "conclusion.tex", "B4W('', 'sum_q_kW', 'mean', 20)",
    # "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.mv", "conclusion.tex", "B4W('', 'market_value_usd', 'mean', 20)",
    # "{:.2f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.det_mv", "conclusion.tex",
    # "csv(MET).query('controller==\"B2\"')['market_value_usd'].mean()",
    # "{:.2f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.enf_delivered", "conclusion.tex",
    # "B4W('_premise', 'n_obligations', 'sum', seeds=20)", "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.enf_mv", "conclusion.tex",
    # "B4W('_premise', 'market_value_usd', seeds=20)", "{:.2f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.enf_declined", "conclusion.tex",
    # "B4W('_premise', 'n_declined', 'sum', seeds=20)", "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.activated", "conclusion.tex", "js(C)['n_obligations']", "{:.0f}"),
    # The two single-budget comparisons the review caught. They read in the
    # supplement's ablation section now, where the paragraph that argues from
    # them lives, and the ratio row of the summary table is registered on its
    # own beside it.
    # B7 lands deeper than the nested design on this replay, not shallower, so
    # the entry reads the depth the paragraph states rather than its negation.
    ("b7.deeper_pct", "sweeps.tex",
     "100 * (csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"single005\"')['sum_q_kW'].mean() / "
     "csv(MET).query('controller==\"B4\"')['sum_q_kW'].mean() - 1)", "{:.1f}"),
    ("b7.poorer_pct", "sweeps.tex",
     "100 * (1 - csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"single005\"')['mv'].mean() / "
     "csv(MET).query('controller==\"B4\"')['market_value_usd'].mean())",
     "{:.1f}"),
    ("b8.richer_pct", "sweeps.tex",
     "100 * (csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"ctxfree\"')['mv'].mean() / "
     "csv(MET).query('controller==\"B4\"')['market_value_usd'].mean() - 1)",
     "{:.1f}"),
    ("b8.deeper_pct", "sweeps.tex",
     "100 * (csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"ctxfree\"')['sum_q_kW'].mean() / "
     "csv(MET).query('controller==\"B4\"')['sum_q_kW'].mean() - 1)",
     "{:.1f}"),
    ("b8.viol", "sweeps.tex",
     "(csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"ctxfree\"')['viol_K'] > 1e-6).sum()", "{:.0f}"),
    # The wear proxy the paragraph argues from. Three prose numbers that no
    # entry named, in a paragraph whose whole point is that the certified arm
    # runs colder than the plant it is measured against.
    ("wear.encore_tenweek", "results.tex", "-WEAR20('B4')", "{:.2f}"),
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("wear.encore_best_week", "results.tex", "-WEAR('B4', 'w20-may')",
    # "{:.2f}"),
    ("wear.det_tenweek", "results.tex", "WEAR20('B2')", "{:.2f}"),
    ("b8.delivery_ratio", "sweeps.tex",
     "csv('results/phase6/mainline_b7b8_aci_sel.csv')"
     ".query('variant==\"ctxfree\"')['delivery_ratio'].mean()", "{:.3f}"),

    # Section 6.6 restates the campus, volatility, price and fatigue sweeps
    # the supplement carries in full, and its copies had drifted too.
    ("travel.negdays_1MW", "results.tex",
     "100 * MW(1, 'days_with_negative_mv')", "{:.1f}"),
    ("travel.negdays_20MW", "results.tex",
     "100 * MW(20, 'days_with_negative_mv')", "{:.1f}"),
    ("travel.depth_k075", "results.tex", "KAPPA(0.75, 'committed_kW_day')",
     "{:.0f}"),
    ("travel.depth_k15", "results.tex", "KAPPA(1.5, 'committed_kW_day')",
     "{:.0f}"),
    ("travel.price_q_lo", "results.tex", "PSCALE('committed_kW_day', 'min')",
     "{:.0f}"),
    ("travel.price_q_hi", "sweeps.tex", "PSCALE('committed_kW_day', 'max')",
     "{:.0f}"),
    ("travel.price_mv_lo", "results.tex", "PSCALE('mv_tenweek_usd_day', 'min')",
     "{:.2f}"),
    ("travel.price_mv_hi", "results.tex", "PSCALE('mv_tenweek_usd_day', 'max')",
     "{:.2f}"),
    ("travel.dT_p95_idle", "sweeps.tex", "LIFE('B1', 'dT_p95_K')", "{:.2f}"),
    ("travel.dT_p95_encore", "sweeps.tex", "LIFE('B4', 'dT_p95_K')", "{:.2f}"),

    # ---- what the selection offset's two clips did ------------------------
    # Section 4.3 promises these and Proposition 5(c) carries the residual, so
    # the run records them and the manuscript reads them off the record.
    ("clip.dl_steps", "supp_results.tex", "CLIP('delivery', 'steps')", "{:.0f}"),
    ("clip.dl_hi", "results.tex", "CLIP('delivery', 'saturated_hi')",
     "{:.0f}"),
    ("clip.dl_lo", "supp_results.tex", "CLIP('delivery', 'saturated_lo')",
     "{:.0f}"),
    ("clip.dl_max", "supp_results.tex", "CLIP('delivery', 'max_delta')", "{:.3f}"),
    ("clip.dl_U", "supp_results.tex", "CLIP('delivery', 'excess_hi')", "{:.3f}"),
    ("clip.dl_N", "supp_results.tex", "CLIP('delivery', 'committed_hours')",
     "{:.0f}"),
    ("clip.dl_slack", "supp_results.tex", "CLIP('delivery', 'rate_slack')",
     "{:.4f}"),
    ("clip.dl_interior", "supp_results.tex",
     "CLIP('delivery', 'delta_bar') / (CLIP('delivery', 'beta_sel') * "
     "CLIP('delivery', 'committed_hours'))", "{:.4f}"),
    ("clip.dl_traj", "results.tex", "CLIP('delivery', 'n_trajectories')",
     "{:.0f}"),
    ("clip.dl_drift", "supp_results.tex", "CLIP('delivery', 'endpoint_drift')",
     "{:.3f}"),
    ("clip.dl_slack_loose", "supp_results.tex",
     "CLIP('delivery', 'rate_slack_loose')", "{:.4f}"),
    ("clip.sa_drift", "supp_results.tex", "CLIP('safety', 'endpoint_drift')",
     "{:.3f}"),
    # The safety clause states its loose reading as a bound rather than a
    # slack, so clip.sa_bound_loose below is the entry that guards it.
    ("clip.sa_hi", "results.tex", "CLIP('safety', 'saturated_hi')", "{:.0f}"),
    ("clip.sa_lo", "supp_results.tex", "CLIP('safety', 'saturated_lo')", "{:.0f}"),
    ("clip.sa_max", "supp_results.tex", "CLIP('safety', 'max_delta')", "{:.3f}"),
    ("clip.sa_U", "supp_results.tex", "CLIP('safety', 'excess_hi')", "{:.3f}"),
    ("clip.sa_slack", "supp_results.tex", "CLIP('safety', 'rate_slack')",
     "{:.4f}"),
    # The rates the bounds bound. Derived from the coverage artifact so the
    # claim that each sits inside its budget is checked rather than asserted.
    ("clip.dl_miss", "supp_results.tex", "CLIP('delivery', 'miss_rate')",
     "{:.4f}"),
    ("clip.sa_miss", "supp_results.tex", "CLIP('safety', 'miss_rate')", "{:.4f}"),
    # The table and the paragraph both name the bound the slack implies, so
    # both forms are registered and neither can drift away from the other.
    ("clip.dl_bound", "supp_results.tex",
     "js(C)['eps'] + CLIP('delivery', 'rate_slack')", "{:.4f}"),
    ("clip.dl_bound_loose", "supp_results.tex",
     "js(C)['eps'] + CLIP('delivery', 'rate_slack_loose')", "{:.4f}"),
    ("clip.sa_bound", "supp_results.tex",
     "js(C)['safety']['eps_safe'] + CLIP('safety', 'rate_slack')",
     "{:.4f}"),
    ("clip.sa_bound_loose", "supp_results.tex",
     "js(C)['safety']['eps_safe'] + CLIP('safety', 'rate_slack_loose')",
     "{:.4f}"),

    # ---- the same accounting on the working level -------------------------
    # Proposition 3 telescopes the ACI recursion and the implementation
    # projects it, so the residual has to be recorded on the path the replay
    # drives. The lower projection is the end that enters the upper bound,
    # which is the opposite end from the offset's.
    ("lvl.dl_recursions", "results.tex", "LVL('delivery', 'n_recursions')",
     "{:.0f}"),
    ("lvl.dl_steps", "supp_results.tex", "LVL('delivery', 'steps')", "{:.0f}"),
    ("lvl.dl_lo", "results.tex", "LVL('delivery', 'saturated_lo')", "{:.0f}"),
    ("lvl.dl_hi", "supp_results.tex", "LVL('delivery', 'saturated_hi')", "{:.0f}"),
    ("lvl.dl_drift", "supp_results.tex", "-LVL('delivery', 'endpoint_drift')",
     "{:.2f}"),
    ("lvl.dl_Cplus", "supp_results.tex", "LVL('delivery', 'clip_lo')", "{:.3f}"),
    ("lvl.dl_slack", "supp_results.tex",
     "js(C)['eps'] + LVL('delivery', 'rate_slack')", "{:.4f}"),
    ("lvl.dl_slack_loose", "supp_results.tex",
     "js(C)['eps'] + LVL('delivery', 'rate_slack_loose')", "{:.4f}"),
    ("lvl.dl_err", "supp_results.tex", "LVL('delivery', 'err_rate')", "{:.4f}"),
    ("lvl.sa_recursions", "results.tex", "LVL('safety', 'n_recursions')",
     "{:.0f}"),
    ("lvl.sa_steps", "supp_results.tex", "LVL('safety', 'steps')", "{:.0f}"),
    ("lvl.sa_lo", "results.tex", "LVL('safety', 'saturated_lo')", "{:.0f}"),
    ("lvl.sa_hi", "results.tex", "LVL('safety', 'saturated_hi')", "{:.0f}"),
    ("lvl.sa_drift", "supp_results.tex", "-LVL('safety', 'endpoint_drift')",
     "{:.2f}"),
    ("lvl.sa_Cplus", "supp_results.tex", "LVL('safety', 'clip_lo')", "{:.3f}"),
    ("lvl.sa_slack", "supp_results.tex",
     "js(C)['safety']['eps_safe'] + LVL('safety', 'rate_slack')", "{:.4f}"),
    ("lvl.sa_slack_loose", "supp_results.tex",
     "js(C)['safety']['eps_safe'] + LVL('safety', 'rate_slack_loose')",
     "{:.4f}"),
    ("lvl.sa_err", "supp_results.tex", "LVL('safety', 'err_rate')", "{:.4f}"),

    # ---- prose copies of claims a table already carries -------------------
    # Round 9, fourth review. The registry checked the table and not the
    # paragraph, so eight superseded copies of registered claims sat in the
    # text through ten green gate runs. Each copy is now its own entry.
    ("ledger.activated", "supp_results.tex", "js(C)['n_obligations']", "{:.0f}",
     "tab:ledger"),
    ("ledger.certified_starts", "supp_results.tex",
     "csv('results/phase14/premise_enforced_obligations_aci_sel.csv')"
     "['certified_start'].sum()", "{:.0f}", "tab:ledger"),
    ("ledger.envelope_starts", "supp_results.tex",
     "(~csv('results/phase14/premise_enforced_obligations_aci_sel.csv')"
     "['warm']).sum()", "{:.0f}", "tab:ledger"),
    ("ledger.ball_starts", "supp_results.tex",
     "(csv('results/phase14/premise_enforced_obligations_aci_sel.csv')"
     "['start_err_K'] <= 1.25).sum()", "{:.0f}", "tab:ledger"),
    ("ledger.certified_domain", "supp_results.tex",
     "csv('results/phase14/premise_enforced_obligations_aci_sel.csv')"
     "['in_certified_domain'].sum()", "{:.0f}", "tab:ledger"),
    ("ledger.safety_episodes", "supp_results.tex",
     "js(C)['safety']['episodes_total']", "{:.0f}", "tab:ledger"),
    ("ledger.committed_hours", "supp_results.tex", "COMMITTED_HOURS()", "{:.0f}",
     "tab:ledger"),
    ("ledger.displaced", "supp_results.tex", "PREMISE_MISS_ENV()[0]", "{:.0f}"),

    # The scarcity paragraph states the same money the price table does.
    # RETIRED (revision r1): the one-decimal copies were removed; daily market values carry two decimals throughout (R1.4b), checked by the two-decimal entries
    # ("scar.encore_scarcity_1dp", "results.tex",
    # "csv(M).query('week==\"w03-jan-scarcity\" and controller==\"B4\"')"
    # "['mv_mean'].iat[0]", "{:.1f}"),
    # RETIRED (revision r1): the one-decimal copies were removed; daily market values carry two decimals throughout (R1.4b), checked by the two-decimal entries
    # ("scar.encore_tenweek_1dp", "results.tex",
    # "csv(M).query('controller==\"B4\"')['mv_mean'].mean()", "{:.1f}"),
    # RETIRED (revision r1): the one-decimal copies were removed; daily market values carry two decimals throughout (R1.4b), checked by the two-decimal entries
    # ("scar.best_week_1dp", "results.tex",
    # "csv(M).query('controller==\"B4\"')['mv_mean'].max()", "{:.1f}"),
    # RETIRED (revision r1): the one-decimal copies were removed; daily market values carry two decimals throughout (R1.4b), checked by the two-decimal entries
    # ("scar.perfect_scarcity_1dp", "results.tex",
    # "csv(MP).query('week==\"w03-jan-scarcity\" and controller==\"B4\"')"
    # "['mv_mean'].iat[0]", "{:.1f}"),

    # The coverage narrative states the same rates the coverage table does.
    ("covtext.committed_del", "supp_results.tex", "COVSEL('committed', 'delivery')",
     "{:.3f}"),
    ("covtext.activated_del", "supp_results.tex", "COVSEL('activated', 'delivery')",
     "{:.3f}"),
    ("covtext.committed_safe", "supp_results.tex", "COVSEL('committed', 'safety')",
     "{:.3f}"),
    ("covtext.block_del_lo", "supp_results.tex", "COVBLOCK('delivery')[0]",
     "{:.3f}"),
    ("covtext.block_del_hi", "supp_results.tex", "COVBLOCK('delivery')[1]",
     "{:.3f}"),
    ("covtext.block_safe_lo", "supp_results.tex", "COVBLOCK('safety')[0]",
     "{:.3f}"),
    ("covtext.block_safe_hi", "supp_results.tex", "COVBLOCK('safety')[1]",
     "{:.3f}"),
    ("covtext.block_del_spread", "supp_results.tex",
     "COVBLOCK('delivery')[1] - COVBLOCK('delivery')[0]", "{:.3f}"),

    # The fatigue narrative states the same life fractions the lifetime table
    # does, in three files. All three were stale.
    ("fat.encore_delta_concl", "sweeps.tex",
     "LIFE('B4', 'life_fraction_delta_pct')", "{:.1f}"),
    ("fat.encore_delta_results", "results.tex",
     "LIFE('B4', 'life_fraction_delta_pct')", "{:.1f}"),
    ("fat.encore_delta_sweeps", "sweeps.tex",
     "LIFE('B4', 'life_fraction_delta_pct')", "{:.1f}"),
    ("fat.mix_lo", "sweeps.tex", "LIFESC(0, 'life_fraction_delta_pct')",
     "{:.1f}"),
    ("fat.mix_hi", "sweeps.tex", "LIFESC(5, 'life_fraction_delta_pct')",
     "{:.1f}"),
    ("fat.rev_lo", "sweeps.tex", "LIFESC(0, 'mv_usd_per_MW_yr')", "{:.0f}"),
    ("fat.rev_hi", "sweeps.tex", "LIFESC(5, 'mv_usd_per_MW_yr')", "{:.0f}"),
    ("fat.year_rev_results", "sweeps.tex", "YEAR_MW_YR()", "{:.0f}"),
    ("fat.year_rev_sweeps", "sweeps.tex", "YEAR_MW_YR()", "{:.0f}"),

    # ---- the three submitted files nothing was registered against ----------
    # The cover letter, the graphical abstract and the highlights carry the
    # headline outside the manuscript body, and a claim nobody registered is
    # exactly how the last stale headline survived a round. They are checked
    # against the same artifacts the abstract is.
    # RETIRED (revision r1): checks the submission's graphical abstract, which the owner redraws for the revision
    # ("ga.committed", "graphical_abstract.tex",
    # "B4W('', 'sum_q_kW', 'mean', 20)", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's graphical abstract, which the owner redraws for the revision
    # ("ga.mv", "graphical_abstract.tex",
    # "B4W('', 'market_value_usd', 'mean', 20)", "{:.2f}"),
    # ---- the cover letter, which ships with the submission ---------------
    # It restates the headline findings in prose and nothing was registered
    # against it, so it kept a fatigue fraction, a setpoint depth pair, and a
    # campus figure from an earlier run. It is excluded from the phrase gate
    # on purpose, which is not a reason to leave its numbers unchecked.
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.setpoint_off", "cover_letter.tex",
    # "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_nodry_s5.csv')"
    # ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.setpoint_on", "cover_letter.tex",
    # "csv('results/phase6/metrics_20seed_kappa1_aci_sel_s5.csv')"
    # ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.fatigue_encore", "cover_letter.tex",
    # "LIFE('B4', 'life_fraction_delta_pct')", "{:.1f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.fatigue_det", "cover_letter.tex",
    # "LIFE('B2', 'life_fraction_delta_pct')", "{:.1f}"),
    # The conclusion restates the campus figure and kept an earlier value
    # while the results section and the cover letter both moved.
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.campus_musd", "conclusion.tex",
    # "YEAR_MW_YR() * 100 / 1e6", "{:.2f}"),
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("results.campus_musd", "results.tex",
    # "YEAR_MW_YR() * 100 / 1e6", "{:.2f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.campus_musd", "cover_letter.tex",
    # "YEAR_MW_YR() * 100 / 1e6", "{:.2f}"),

    # The climate comparison now states that depth ordering is not value
    # ordering, and quotes both sites' market value where it says so.
    ("climate.mia_mv", "sweeps.tex",
     "csv('results/phase17/multiclimate_summary_aci_sel.csv')"
     ".set_index('site')['mv_tenweek']['kmia']", "{:.2f}"),
    ("climate.kiah_mv", "sweeps.tex",
     "csv('results/phase17/multiclimate_summary_aci_sel.csv')"
     ".set_index('site')['mv_tenweek']['kiah']", "{:.2f}"),

    # ---- the point-by-point response, which also ships ------------------
    # It states the design point, the three coverage readings behind the
    # selection offset, and what the offset costs. Nothing pointed at it, so
    # it kept an earlier configuration's headline while the manuscript moved.
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.mv", "RESPONSE_APEN-D-26-15417.md", "B4W('', 'market_value_usd', 'mean', 20)",
    # "{:.2f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.committed", "RESPONSE_APEN-D-26-15417.md", "B4W('', 'sum_q_kW', 'mean', 20)",
    # "{:.1f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.scarcity_mv", "RESPONSE_APEN-D-26-15417.md",
    # "csv(MET).query('controller==\"B4\" and week==\"w03-jan-scarcity\"')"
    # "['market_value_usd'].mean()", "{:.2f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.delivery_ratio", "RESPONSE_APEN-D-26-15417.md",
    # "csv(MET).query('controller==\"B4\"')['delivery_ratio'].mean()",
    # "{:.3f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.cov_fixed", "RESPONSE_APEN-D-26-15417.md", "COVSEL('committed', 'delivery')",
    # "{:.3f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.offset_cost_pct", "RESPONSE_APEN-D-26-15417.md",
    # "100 * (1 - B4W('', 'sum_q_kW', seeds=20) / "
    # "csv('results/phase6/metrics_20seed_jobaware_eps03_aci.csv')"
    # ".query('controller==\"B4\"')['sum_q_kW'].mean())", "{:.1f}"),

    # The same three figures the manuscript reports beside Assumption 2, quoted
    # in the response so the editor reads them without opening the paper.
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.leak_median_pct", "RESPONSE_APEN-D-26-15417.md",
    # "(np.median([v for r in js('results/phase12/forecast_leakage.json')"
    # "['box_ratio_safety'].values() for v in r]) - 1) * 100", "{:.1f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.leak_worst_pct", "RESPONSE_APEN-D-26-15417.md",
    # "(js('results/phase12/forecast_leakage.json')['worst_face_ratio']"
    # " - 1) * 100", "{:.0f}"),
    # RETIRED (revision r1): checks the response to the earlier manuscript APEN-D-26-15417, not part of this revision
    # ("resp.leak_dew_pct", "RESPONSE_APEN-D-26-15417.md",
    # "np.abs(np.median([r[2] for r in "
    # "js('results/phase12/forecast_leakage.json')"
    # "['box_ratio_safety'].values()]) - 1) * 100", "{:.1f}"),

    # RETIRED (revision r1): checks the submission's graphical abstract, which the owner redraws for the revision
    # ("ga.value_share_pct", "graphical_abstract.tex",
    # "100 * csv(M).query('controller==\"B4\"')['mv_mean'].mean() / "
    # "csv(M).query('controller==\"B2\"')['mv_mean'].mean()", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.committed", "cover_letter.tex",
    # "B4W('', 'sum_q_kW', 'mean', 20)", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.mv", "cover_letter.tex",
    # "B4W('', 'market_value_usd', 'mean', 20)", "{:.2f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.value_share_pct", "cover_letter.tex",
    # "100 * csv(M).query('controller==\"B4\"')['mv_mean'].mean() / "
    # "csv(M).query('controller==\"B2\"')['mv_mean'].mean()", "{:.0f}"),
    # The violation ratio is now a figure rather than a spelled-out word, in
    # every file that states it, because at this size the words stopped being
    # readable and a word nothing checks is how a stale headline survives.
    ("replay.viol_ratio", "sweeps.tex", "VIOLRATIO()", "{:.0f}"),
    # RETIRED (revision r1): the Introduction no longer quotes it (R1.4a, R1.5); the number stays checked in its results section
    # ("intro.viol_ratio", "introduction.tex", "VIOLRATIO()", "{:.0f}"),
    # RETIRED (revision r1): the Conclusion no longer quotes it (FRONTMATTER-GATE: at most three numbers); the number stays checked in its results section
    # ("concl.viol_ratio", "conclusion.tex", "VIOLRATIO()", "{:.0f}"),
    # RETIRED (revision r1): checks the submission's cover letter; the revision has its own cover letter (revision_apen_r1/out/cover_letter_r1.tex)
    # ("cover.viol_ratio", "cover_letter.tex", "VIOLRATIO()", "{:.0f}"),
    # RETIRED (revision r1): the Highlights were rewritten for the revision (R1.4a, R2.4, R2.2)
    # ("hl.value_share_pct", "highlights.tex",
    # "100 * csv(M).query('controller==\"B4\"')['mv_mean'].mean() / "
    # "csv(M).query('controller==\"B2\"')['mv_mean'].mean()", "{:.0f}"),
    # The bullet states the breach ratio as one over this number, so the
    # registry carries the ratio the two day-seed counts imply rather than
    # either count on its own.
    # RETIRED (revision r1): the Highlights were rewritten for the revision (R1.4a, R2.4, R2.2)
    # ("hl.viol_ratio", "highlights.tex",
    # "(csv(MET).query('controller==\"B2\"')['T_viol_K'] > 1e-6).sum() / "
    # "max(1, (csv(MET).query('controller==\"B4\"')['T_viol_K'] > 1e-6).sum())",
    # "{:.0f}"),
    # RETIRED (revision r1): the Highlights were rewritten for the revision (R1.4a, R2.4, R2.2)
    # ("hl.setpoint_off", "highlights.tex",
    # "csv('results/phase6/metrics_20seed_jobaware_eps03_aci_sel_nodry_s5.csv')"
    # ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),
    # RETIRED (revision r1): the Highlights were rewritten for the revision (R1.4a, R2.4, R2.2)
    # ("hl.setpoint_on", "highlights.tex",
    # "csv('results/phase6/metrics_20seed_kappa1_aci_sel_s5.csv')"
    # ".query('controller==\"B4\"')['sum_q_kW'].mean()", "{:.0f}"),

    # ---- the whole market year against the ten sampled weeks, Section 6 ----
    ("year.mv", "supp_results.tex", "B4W('_yr_s5', 'market_value_usd')", "{:.2f}",
     "app:year5"),
    ("year.ten_mv", "supp_results.tex", "B4W('', 'market_value_usd')", "{:.2f}",
     "app:year5"),
    ("year.committed", "supp_results.tex", "B4W('_yr_s5', 'sum_q_kW')", "{:.1f}",
     "app:year5"),
    ("year.ten_committed", "supp_results.tex", "B4W('', 'sum_q_kW')", "{:.1f}",
     "app:year5"),
    ("year.obl", "supp_results.tex", "B4W('_yr_s5', 'n_obligations', 'sum')",
     "{:.0f}", "app:year5"),
    ("year.fail", "supp_results.tex", "B4W('_yr_s5', 'n_delivery_failures', 'sum')",
     "{:.0f}", "app:year5"),
    ("year.days", "results.tex", "YRDAYS()[0]", "{:.0f}", "par:year"),
    ("year.day_seeds", "supp_results.tex", "YRDAYS()[1]", "{:.0f}", "app:year5"),
    ("year.fail_rate_pct", "supp_results.tex",
     "100 * B4W('_yr_s5', 'n_delivery_failures', 'sum')"
     " / B4W('_yr_s5', 'n_obligations', 'sum')", "{:.1f}", "app:year5"),
    ("year.ten_fail_rate_pct", "results.tex",
     "100 * B4W('', 'n_delivery_failures', 'sum')"
     " / B4W('', 'n_obligations', 'sum')", "{:.1f}", "par:year"),
    ("year.cib", "results.tex", "js(YRC)['failures_by_cause']['clean_in_box']",
     "{:.0f}", "par:year"),
    ("year.isb", "results.tex", "js(YRC)['safety']['episodes_in_safe_box']",
     "{:.0f}", "par:year"),
    ("year.max_excursion", "supp_results.tex", "js(YRC)['safety']['episode_max_K']",
     "{:.2f}", "app:year5"),

    # ---- the offering that prices the start premise too, Section 6 ---------
    # Read at the five seeds the variant was replayed on, so the comparison is
    # matched: common random numbers make seeds 0..4 the same days and calls.
    ("priced.eps_start_num", "sweeps.tex", "PREMISE_MISS()[0]", "{:.0f}",
     "par:priced"),
    ("priced.eps_start_den", "sweeps.tex", "PREMISE_MISS()[1]", "{:.0f}",
     "par:priced"),
    ("priced.committed", "sweeps.tex", "B4W('_ps0p56_s5', 'sum_q_kW')", "{:.0f}",
     "par:priced"),
    ("priced.base_committed", "sweeps.tex", "B4W('', 'sum_q_kW')", "{:.0f}",
     "par:priced"),
    ("priced.mv", "sweeps.tex", "B4W('_ps0p56_s5', 'market_value_usd')",
     "{:.2f}", "par:priced"),
    ("priced.base_mv", "sweeps.tex", "B4W('', 'market_value_usd')", "{:.2f}",
     "par:priced"),
    ("priced.fail", "sweeps.tex",
     "B4W('_ps0p56_s5', 'n_delivery_failures', 'sum')", "{:.0f}", "par:priced"),
    ("priced.obl", "sweeps.tex",
     "B4W('_ps0p56_s5', 'n_obligations', 'sum')", "{:.0f}", "par:priced"),
    ("priced.base_fail", "sweeps.tex",
     "B4W('', 'n_delivery_failures', 'sum')", "{:.0f}", "par:priced"),
    ("priced.base_obl", "sweeps.tex", "B4W('', 'n_obligations', 'sum')",
     "{:.0f}", "par:priced"),
    ("priced.mv_cost_pct", "sweeps.tex",
     "100 * (1 - B4W('_ps0p56_s5', 'market_value_usd')"
     " / B4W('', 'market_value_usd'))", "{:.1f}", "par:priced"),
    ("priced.depth_cost_pct", "sweeps.tex",
     "100 * (1 - B4W('_ps0p56_s5', 'sum_q_kW') / B4W('', 'sum_q_kW'))",
     "{:.1f}", "par:priced"),

    # ---- paired differences against ENCORE, Section 6 ----------------------
    # The sign is ENCORE minus the arm, so a negative mean is value given up.
    ("paired.b2", "results.tex", "-PD('B2', 'mean_diff_usd')", "{:.2f}",
     "par:paired"),
    ("paired.b2_lo", "results.tex", "PD('B2', 'ci_lo')", "{:.2f}", "par:paired"),
    ("paired.b2_hi", "results.tex", "PD('B2', 'ci_hi')", "{:.2f}", "par:paired"),
    ("paired.b3", "results.tex", "-PD('B3', 'mean_diff_usd')", "{:.2f}",
     "par:paired"),
    ("paired.b3_lo", "results.tex", "PD('B3', 'ci_lo')", "{:.2f}", "par:paired"),
    ("paired.b3_hi", "results.tex", "PD('B3', 'ci_hi')", "{:.2f}", "par:paired"),
    ("paired.b7", "results.tex", "PD('B7', 'mean_diff_usd')", "{:.2f}",
     "par:paired"),
    ("paired.b7_lo", "results.tex", "PD('B7', 'ci_lo')", "{:.2f}", "par:paired"),
    ("paired.b7_hi", "results.tex", "PD('B7', 'ci_hi')", "{:.2f}", "par:paired"),
    ("paired.b8", "results.tex", "-PD('B8', 'mean_diff_usd')", "{:.2f}",
     "par:paired"),
    ("paired.b8_lo", "results.tex", "PD('B8', 'ci_lo')", "{:.2f}", "par:paired"),
    ("paired.b8_hi", "results.tex", "PD('B8', 'ci_hi')", "{:.2f}", "par:paired"),
    ("paired.b3_unpaired_sd", "results.tex", "PD('B3', 'unpaired_std_arm')",
     "{:.2f}", "par:paired"),
    ("paired.b3_paired_sd", "results.tex", "PD('B3', 'paired_std')", "{:.2f}",
     "par:paired"),

    # ---- the exact spacing rule against the greedy one it replaced ---------
    # RETIRED (revision r1): the passage carrying this number was cut in the restructure (R1.5) or replaced (R2.3 break-even, E1/E2 full years)
    # ("spacing.disagree_pct", "framework.tex",
    # "100 * js(PROV6)['spacing']['disagreements'] / js(PROV6)['spacing']['days']",
    # "{:.1f}"),
    ("spacing.gain_usd", "sweeps.tex",
     "js(PROV6)['spacing']['value_gain_usd'] / js(PROV6)['spacing']['disagreements']",
     "{:.2f}"),

    # ---- settlement against a mis-estimated baseline, Section 6 ------------
    ("baseline.fail_lo", "sweeps.tex", "100 * BL(-0.05, 'fail_rate')", "{:.1f}",
     "par:baseline"),
    ("baseline.fail_lo2", "sweeps.tex", "100 * BL(-0.02, 'fail_rate')", "{:.1f}",
     "par:baseline"),
    ("baseline.fail_mid", "sweeps.tex", "100 * BL(0.0, 'fail_rate')", "{:.1f}",
     "par:baseline"),
    ("baseline.fail_hi2", "sweeps.tex", "100 * BL(0.02, 'fail_rate')", "{:.1f}",
     "par:baseline"),
    ("baseline.fail_hi", "sweeps.tex", "100 * BL(0.05, 'fail_rate')", "{:.1f}",
     "par:baseline"),
    ("baseline.mv_lo", "sweeps.tex", "BL(-0.05, 'mv_usd')", "{:.2f}",
     "par:baseline"),
    ("baseline.mv_hi", "sweeps.tex", "BL(0.05, 'mv_usd')", "{:.2f}",
     "par:baseline"),

    # ---- what the certified program licenses, Section 6 --------------------
    # The activation onset. The hour boundary has to be the worst of them or the
    # reported product is not call-time agnostic, so the boundary value and the
    # three the paper quotes beside it are all pinned.
    ("limits.onset_boundary", "sweeps.tex", "ON(8.0, 0)", "{:.1f}", "tab:limits"),
    ("limits.onset_5min", "sweeps.tex", "ON(8.0, 1)", "{:.1f}", "tab:limits"),
    ("limits.onset_15min", "sweeps.tex", "ON(8.0, 3)", "{:.1f}", "tab:limits"),
    ("limits.onset_30min", "sweeps.tex", "ON(8.0, 6)", "{:.1f}", "tab:limits"),
    ("limits.onset_gain_5min", "sweeps.tex", "ON(8.0, 1, 'vs_boundary_pct')",
     "{:.1f}", "tab:limits"),
    ("limits.onset_gain_30min", "sweeps.tex", "ON(8.0, 6, 'vs_boundary_pct')",
     "{:.1f}", "tab:limits"),
    # The loop and the chiller.
    ("limits.tf_ready", "sweeps.tex", "EX(8.0, 'T_f_ready_C')", "{:.1f}",
     "tab:limits"),
    ("limits.tf_min", "sweeps.tex", "EX(8.0, 'T_f_min_C')", "{:.1f}",
     "tab:limits"),
    ("limits.tf_floor", "sweeps.tex", "EX(8.0, 'T_f_box_min_C')", "{:.1f}",
     "tab:limits"),
    ("limits.urej_min", "sweeps.tex", "EX(8.0, 'u_rej_min_kW')", "{:.1f}",
     "tab:limits"),
    ("limits.urej_min_pct", "sweeps.tex", "100 * EX(8.0, 'u_rej_min_frac')",
     "{:.0f}", "tab:limits"),
    ("limits.floor05", "sweeps.tex", "TD(8.0, 0.05)", "{:.1f}", "tab:limits"),
    ("limits.floor10", "sweeps.tex", "TD(8.0, 0.10)", "{:.1f}", "tab:limits"),
    ("limits.floor20", "sweeps.tex", "TD(8.0, 0.20)", "{:.1f}", "tab:limits"),

    # ---- a certificate robust to the plant constants, Section 6 ------------
    ("prob.nominal8", "sweeps.tex", "PE(0.02, 8.0, 'nominal_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r02_8", "sweeps.tex", "PE(0.02, 8.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r05_8", "sweeps.tex", "PE(0.05, 8.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r10_8", "sweeps.tex", "PE(0.10, 8.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r15_8", "sweeps.tex", "PE(0.15, 8.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r02_12", "sweeps.tex", "PE(0.02, 12.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r05_12", "sweeps.tex", "PE(0.05, 12.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.r10_12", "sweeps.tex", "PE(0.10, 12.0, 'robust_kW')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.cost05_8", "sweeps.tex", "PE(0.05, 8.0, 'cost_pct')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.cost05_12", "sweeps.tex", "PE(0.05, 12.0, 'cost_pct')", "{:.1f}",
     "tab:paramrobust"),
    ("prob.nom_worst_fail", "sweeps.tex", "PC('nominal', 'worst', 'fail')",
     "{:.0f}", "tab:paramrobust"),
    ("prob.nom_nominal_fail", "sweeps.tex", "PC('nominal', 'nominal', 'fail')",
     "{:.0f}", "tab:paramrobust"),
    ("prob.nom_obl", "sweeps.tex", "PC('nominal', 'nominal', 'obl')", "{:.0f}",
     "tab:paramrobust"),
    ("prob.rob_obl", "sweeps.tex", "PC('robust', 'nominal', 'obl')", "{:.0f}",
     "tab:paramrobust"),
    ("prob.rob_fail", "sweeps.tex", "PC('robust', 'worst', 'fail')", "{:.0f}",
     "tab:paramrobust"),
    ("prob.nom_committed", "sweeps.tex",
     "PC('nominal', 'nominal', 'committed_kW')", "{:.0f}", "tab:paramrobust"),
    ("prob.rob_committed", "sweeps.tex",
     "PC('robust', 'nominal', 'committed_kW')", "{:.0f}", "tab:paramrobust"),
    ("prob.nom_revenue", "sweeps.tex",
     "PC('nominal', 'nominal', 'revenue_usd')", "{:.2f}", "tab:paramrobust"),
    ("prob.rob_revenue", "sweeps.tex",
     "PC('robust', 'nominal', 'revenue_usd')", "{:.2f}", "tab:paramrobust"),
    ("prob.nom_worst_pen", "sweeps.tex",
     "PC('nominal', 'worst', 'penalty_usd')", "{:.2f}", "tab:paramrobust"),
    ("prob.nom_nom_pen", "sweeps.tex",
     "PC('nominal', 'nominal', 'penalty_usd')", "{:.2f}", "tab:paramrobust"),
    ("prob.rob_worst_pen", "sweeps.tex",
     "PC('robust', 'worst', 'penalty_usd')", "{:.3f}", "tab:paramrobust"),
    ("prob.rob_nom_pen", "sweeps.tex",
     "PC('robust', 'nominal', 'penalty_usd')", "{:.3f}", "tab:paramrobust"),

    # The interior search behind the corner reading. The margins are what the
    # text quotes, and the count is what makes the claim checkable.
    ("prob.interior_n", "sweeps.tex",
     "csv(PINT)['n_interior'].sum()", "{:.0f}", "tab:paramrobust"),
    ("prob.interior_per_width", "sweeps.tex",
     "csv(PINT)['n_interior'].iat[0]", "{:.0f}", "tab:paramrobust"),
    ("prob.margin_02", "sweeps.tex", "PI(0.02, 'margin_kW')", "{:.2f}",
     "tab:paramrobust"),
    ("prob.margin_05", "sweeps.tex", "PI(0.05, 'margin_kW')", "{:.2f}",
     "tab:paramrobust"),
    ("prob.margin_10", "sweeps.tex", "PI(0.10, 'margin_kW')", "{:.2f}",
     "tab:paramrobust"),
    ("prob.margin_15", "sweeps.tex", "PI(0.15, 'margin_kW')", "{:.2f}",
     "tab:paramrobust"),
    ("prob.interior_breaches", "sweeps.tex",
     "csv(PINT)['interior_below_corner'].sum()", "{:.0f}", "tab:paramrobust"),
    # ---- revision r1 (APEN-D-26-20356): numbers new in the revised text ----
    # Full years (E1, E2), Section 6.3 paragraph par:year.
    ("rev.e1_mv", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['mv_day']", "{:.2f}", "par:year"),
    ("rev.e1_mv_year", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['mv_year']", "{:.0f}", "par:year"),
    ("rev.e1_committed", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['committed']", "{:.0f}", "par:year"),
    ("rev.e1_price", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['ecrs_price']", "{:.2f}", "par:year"),
    ("rev.e1_days", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['days']", "{:.0f}", "par:year"),
    ("rev.e1_viol", "results.tex", "csv('results/revision_r1/E1/e1_annual.csv').iloc[0]['viol_days_B4']", "{:.0f}", "par:year"),
    ("rev.e1_q2_price", "results.tex", "csv('results/revision_r1/E1/e1_quarters.csv').set_index('quarter')['ecrs_price']['2024Q2']", "{:.2f}", "par:year"),
    ("rev.e1_q4_price", "results.tex", "csv('results/revision_r1/E1/e1_quarters.csv').set_index('quarter')['ecrs_price']['2024Q4']", "{:.2f}", "par:year"),
    ("rev.e1_cert_calls", "results.tex", "csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_b_in_set']['year'] + csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_a_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e1_modeb_calls", "results.tex", "csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_b_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e1_modea_calls", "results.tex", "csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_a_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e1_cert_fail", "results.tex", "csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_b_in_set_failed']['year'] + csv('results/revision_r1/E1/e12_modeA.csv').set_index('period')['mode_a_in_set_failed']['year']", "{:.0f}", "par:year"),
    ("rev.e2_cert_calls", "results.tex", "csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_b_in_set']['year'] + csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_a_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e2_modeb_calls", "results.tex", "csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_b_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e2_modea_calls", "results.tex", "csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_a_in_set']['year']", "{:.0f}", "par:year"),
    ("rev.e2_cert_fail", "results.tex", "csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_b_in_set_failed']['year'] + csv('results/revision_r1/E2/e12_modeA.csv').set_index('period')['mode_a_in_set_failed']['year']", "{:.0f}", "par:year"),
    ("rev.e2_mv", "results.tex", "csv('results/revision_r1/E2/e2_annual.csv').iloc[0]['mv_day']", "{:.2f}", "par:year"),
    ("rev.e2_mv_year", "results.tex", "csv('results/revision_r1/E2/e2_annual.csv').iloc[0]['mv_year']", "{:.0f}", "par:year"),
    ("rev.e2_committed", "results.tex", "csv('results/revision_r1/E2/e2_annual.csv').iloc[0]['committed']", "{:.0f}", "par:year"),
    ("rev.e2_price", "results.tex", "csv('results/revision_r1/E2/e2_annual.csv').iloc[0]['ecrs_price']", "{:.2f}", "par:year"),
    ("rev.e2_days", "results.tex", "csv('results/revision_r1/E2/e2_annual.csv').iloc[0]['days']", "{:.0f}", "par:year"),
    ("rev.be24_b3", "results.tex", "csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['breakeven_usd_per_violating_day'][(2024, 'B3 vs B4')]", "{:.2f}", "par:year"),
    ("rev.be24_b2", "results.tex", "csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['breakeven_usd_per_violating_day'][(2024, 'B2 vs B4')]", "{:.2f}", "par:year"),
    ("rev.be25_b2", "results.tex", "csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['breakeven_usd_per_violating_day'][(2025, 'B2 vs B4')]", "{:.2f}", "par:year"),
    ("rev.gain24_b3", "results.tex", "csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['value_gain_usd_per_MW_day'][(2024, 'B3 vs B4')]", "{:.2f}", "par:year"),
    ("rev.gain24_b2", "results.tex", "csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['value_gain_usd_per_MW_day'][(2024, 'B2 vs B4')]", "{:.2f}", "par:year"),
    ("rev.gain25_b3", "results.tex", "-csv('results/revision_r1/E1/e12_breakeven.csv').set_index(['year','comparison'])['value_gain_usd_per_MW_day'][(2025, 'B3 vs B4')]", "{:.2f}", "par:year"),
    # ECRS, period A with the deployment cap (E3), Section 6.4.
    ("rev.e3_mv_cap_p02", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"A\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['mv_ecrs'].iloc[0]", "{:.2f}", "subsec:ecrs"),
    ("rev.e3_mv_cap_p15", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"A\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.15\" and deployment == \"capped 1.5\"', engine='python')['mv_ecrs'].iloc[0]", "{:.2f}", "subsec:ecrs"),
    ("rev.e3_band_cap_min", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"A\") and deployment == \"capped 1.5\"', engine='python')['ercot_pass_band'].min()", "{:.1f}", "subsec:ecrs"),
    ("rev.e3_band_cap_max", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"A\") and deployment == \"capped 1.5\"', engine='python')['ercot_pass_band'].max()", "{:.1f}", "subsec:ecrs"),
    # ECRS, period B (first year under the new rules) and the pooled band shares (E3), Section 6.4.
    ("rev.e3_pool_A", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('A', 'capped 1.5')]", "{:.1f}", "subsec:ecrs"),
    ("rev.e3_pool_B", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('B', 'capped 1.5')]", "{:.1f}", "subsec:ecrs"),
    ("rev.e3_pool_A_avail", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('A', 'capped 1.5')]", "{:.1f}", "par:availability"),
    ("rev.e3_pool_B_avail", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('B', 'capped 1.5')]", "{:.1f}", "par:availability"),
    ("rev.e3_pool_A_intro", "introduction.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('A', 'capped 1.5')]", "{:.1f}", "par:headline"),
    ("rev.e3_pool_B_intro", "introduction.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_share'][('B', 'capped 1.5')]", "{:.1f}", "par:headline"),
    ("rev.e3B_band_min", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_min'][('B', 'capped 1.5')]", "{:.1f}", "subsec:ecrs"),
    ("rev.e3B_band_max", "results.tex", "100 * csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['band_max'][('B', 'capped 1.5')]", "{:.1f}", "subsec:ecrs"),
    ("rev.e3_misses", "results.tex", "csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['misses'][('A+B', 'capped 1.5')]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3_miss_off", "results.tex", "csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['miss_off_premise'][('A+B', 'capped 1.5')]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3_miss_short", "results.tex", "csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['miss_on_premise_short'][('A+B', 'capped 1.5')]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3_miss_delivered", "results.tex", "csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['miss_on_premise_delivered'][('A+B', 'capped 1.5')]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3_miss_held", "results.tex", "csv('results/revision_r1/E3/e3_pooled.csv').set_index(['period','deployment'])['miss_cut_held'][('A+B', 'capped 1.5')]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3B_calls_yr_max", "results.tex", "csv('results/revision_r1/E3/e3_exposure.csv').query('period == \"B\"')['expected_calls_per_year'].max()", "{:.2f}", "tab:ecrs"),
    ("rev.e3B_fail_yr_max", "results.tex", "csv('results/revision_r1/E3/e3_exposure.csv').query('period == \"B\"')['expected_ercot_failures_per_year'].max()", "{:.2f}", "tab:ecrs"),
    ("rev.e3A_price", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"A\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['ecrs_price'].iloc[0]", "{:.2f}", "tab:ecrs"),
    ("rev.e3B_price", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['ecrs_price'].iloc[0]", "{:.2f}", "tab:ecrs"),
    ("rev.e3B_q_p02", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['committed'].iloc[0]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3B_q_p15", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.15\" and deployment == \"capped 1.5\"', engine='python')['committed'].iloc[0]", "{:.0f}", "subsec:ecrs"),
    ("rev.e3B_mv_p02", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['mv_ecrs'].iloc[0]", "{:.2f}", "subsec:ecrs"),
    ("rev.e3B_mv_p15", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.15\" and deployment == \"capped 1.5\"', engine='python')['mv_ecrs'].iloc[0]", "{:.2f}", "subsec:ecrs"),
    ("rev.e3B_dayseeds", "results.tex", "csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and eps_d == 0.3 and calls_model == \"Bernoulli p=0.02\" and deployment == \"capped 1.5\"', engine='python')['day_seeds'].iloc[0]", "{:.0f}", "tab:ecrs"),
    ("rev.e3_minoffer_depth", "results.tex", "100 * csv('results/revision_r1/E3/e3_minoffer.csv')['depth_below_10MW'].max()", "{:.2f}", "tab:ecrs"),
    # ECRS without the deployment limit, both periods (E3), Section 6.4.
    ("rev.e3B_band_unc_min", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and deployment == \"uncapped\"', engine='python')['ercot_pass_band'].min()", "{:.0f}", "tab:ecrs"),
    ("rev.e3B_band_unc_max", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('period.str.startswith(\"B\") and deployment == \"uncapped\"', engine='python')['ercot_pass_band'].max()", "{:.0f}", "tab:ecrs"),
    ("rev.e3_overcap_min", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('calls_model.str.startswith(\"Bernoulli\") and deployment == \"uncapped\"', engine='python')['over_cap'].min()", "{:.0f}", "tab:ecrs"),
    ("rev.e3_overcap_max", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('calls_model.str.startswith(\"Bernoulli\") and deployment == \"uncapped\"', engine='python')['over_cap'].max()", "{:.0f}", "tab:ecrs"),
    ("rev.e3_floor_unc_min", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('calls_model.str.startswith(\"Bernoulli\") and deployment == \"uncapped\"', engine='python')['ercot_pass_precall'].min()", "{:.1f}", "tab:ecrs"),
    ("rev.e3_floor_unc_max", "results.tex", "100 * csv('results/revision_r1/E3/e3_summary.csv').query('calls_model.str.startswith(\"Bernoulli\") and deployment == \"uncapped\"', engine='python')['ercot_pass_precall'].max()", "{:.1f}", "tab:ecrs"),
    # Price information without the scarcity week (E4, owner D22), Section 6.3.
    ("rev.e4_persist_9wk", "results.tex", "csv('results/revision_r1/E4/metrics_20seed_jobaware_eps03_aci_sel_persistpx.csv').query('controller == \"B4\" and week != \"w03-jan-scarcity\"')['market_value_usd'].mean()", "{:.2f}", "subsec:priceinfo"),
    ("rev.e4_causal_9wk", "results.tex", "csv('results/revision_r1/E4/metrics_20seed_jobaware_eps03_aci_sel.csv').query('controller == \"B4\" and week != \"w03-jan-scarcity\"')['market_value_usd'].mean()", "{:.2f}", "subsec:priceinfo"),
    # Break-even per price level, 20 seeds (E8 amendment, owner D22), Section 6.3.
    ("rev.px_be_b2_0p25", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 0.25 and comparison == \"B2 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    ("rev.px_be_b2_0p5", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 0.5 and comparison == \"B2 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    ("rev.px_be_b2_2p0", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 2.0 and comparison == \"B2 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    ("rev.px_be_b2_4p0", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 4.0 and comparison == \"B2 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    ("rev.px_be_b3_2p0", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 2.0 and comparison == \"B3 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    ("rev.px_be_b3_4p0", "results.tex", "csv('results/revision_r1/E5/breakeven_pricescale_jobaware_eps03_aci_sel.csv').query('price_scale == 4.0 and comparison == \"B3 vs B4\"')['breakeven_usd_per_violating_day'].iloc[0]", "{:.0f}", "subsec:worth"),
    # Fig. day_trace (revision r1, stage 4): the replay's highest-value day, Section 6.2.
    ("rev.trace_b4_min", "results.tex", "min(js('results/revision_r1/figs/day_trace_summary.json')['B4']['offer_kW_by_hour'].values())", "{:.0f}", "fig:trace"),
    ("rev.trace_b4_max", "results.tex", "max(js('results/revision_r1/figs/day_trace_summary.json')['B4']['offer_kW_by_hour'].values())", "{:.0f}", "fig:trace"),
    ("rev.trace_b4_cut", "results.tex", "js('results/revision_r1/figs/day_trace_summary.json')['B4']['hour_mean_cut_kW']['21']", "{:.0f}", "fig:trace"),
    ("rev.trace_b2_offer", "results.tex", "max(js('results/revision_r1/figs/day_trace_summary.json')['B2']['offer_kW_by_hour'].values())", "{:.0f}", "fig:trace"),
    ("rev.trace_b2_cut", "results.tex", "js('results/revision_r1/figs/day_trace_summary.json')['B2']['hour_mean_cut_kW']['21']", "{:.0f}", "fig:trace"),
    ("rev.trace_b2_peak", "results.tex", "js('results/revision_r1/figs/day_trace_summary.json')['B2']['peak_T_j_C']", "{:.1f}", "fig:trace"),
    # Depth from the nominal state, three-state model and the two-state reduction of Fig. slices (stage 4).
    ("rev.nom_F3", "results.tex", "js('results/revision_r1/figs/envelope_nominal.json')['F_nominal_kW_n3_dew15']", "{:.0f}", "subsec:certify"),
    ("rev.nom_F3_pct", "results.tex", "100 * js('results/revision_r1/figs/envelope_nominal.json')['F_nominal_kW_n3_dew15'] / js('results/revision_r1/figs/envelope_nominal.json')['baseline_kW']", "{:.0f}", "subsec:certify"),
    ("rev.nom_F2", "results.tex", "js('results/revision_r1/figs/envelope_nominal.json')['F_nominal_kW_n2_dew15']", "{:.0f}", "subsec:certify"),
    ("rev.nom_F3_fw", "framework.tex", "js('results/revision_r1/figs/envelope_nominal.json')['F_nominal_kW_n3_dew15']", "{:.0f}"),
    ("rev.ready_F3_pct_fw", "framework.tex", "100 * js('results/revision_r1/figs/envelope_nominal.json')['F_precooled_kW_n3_dew15'] / js('results/revision_r1/figs/envelope_nominal.json')['baseline_kW']", "{:.0f}"),
    ("rev.nom_F3_pct_fw", "framework.tex", "100 * js('results/revision_r1/figs/envelope_nominal.json')['F_nominal_kW_n3_dew15'] / js('results/revision_r1/figs/envelope_nominal.json')['baseline_kW']", "{:.0f}"),
    ("rev.nom_base_fw", "framework.tex", "js('results/revision_r1/figs/envelope_nominal.json')['baseline_kW']", "{:.0f}"),
    # Volatility sweep prose in the supplement (stage-4 panel: stale counts corrected).
    ("vol.depth_k1_prose", "sweeps.tex", "KAPPA(1.0, 'committed_kW_day')", "{:.0f}"),
    ("vol.depth_k15_prose", "sweeps.tex", "KAPPA(1.5, 'committed_kW_day')", "{:.0f}"),
    ("vol.fail_k15_prose", "sweeps.tex", "KAPPA(1.5, 'fail_rate')", "{:.3f}"),
    # Seren 2023 against the 46 PAI days (E9), Section 6.6 paragraph par:seren.
    ("rev.e9_seren_mv", "results.tex", "csv('results/revision_r1/E9/e9_summary.csv').set_index(['trace','participant'])['mv'][('Seren 2023', 'B4')]", "{:.2f}", "par:seren"),
    ("rev.e9_seren_q", "results.tex", "csv('results/revision_r1/E9/e9_summary.csv').set_index(['trace','participant'])['committed'][('Seren 2023', 'B4')]", "{:.0f}", "par:seren"),
]


# --------------------------------------------------------------------- running

def section_text(name: str) -> str:
    """One manuscript file, by section name or by path under paper_apen.

    The abstract carries the headline numbers and lives in main.tex rather than
    in sections/, so it went unchecked until a name with a slash was allowed to
    reach it. A number in the abstract is the one a reader quotes.
    """
    for f in (SECTIONS / name, SECTIONS.parent / name):
        if f.exists():
            return f.read_text(encoding="utf-8")
    raise FileNotFoundError(f"{name} is in neither {SECTIONS} nor its parent")


# Submitted files that carry no math mode by requirement. Elsevier takes the
# highlights as five plain-text bullets of at most 85 characters, so a number in
# one of them is written `50` and never `$50$`. Their bullets are short, so the
# loose match has no room to find a coincidence. The point-by-point response is
# Markdown for the same reason, and it is a submitted product that nothing
# checked until it was found quoting an earlier design point.
PLAIN_TEXT_FILES = {"highlights.tex", "RESPONSE_APEN-D-26-15417.md"}


# Matched around a spelled-out number. A letter on either side means the word
# is part of a longer one -- "ten" inside "tighten" is not the number ten.
WORD_L = r"(?<![A-Za-z])"
WORD_R = r"(?![A-Za-z])"


def thousands_pattern(want: str) -> str:
    """The registry's digits, with LaTeX thousands separators made optional.

    `2166` has to match `2{,}166` and `1400` has to match `1{,}400`, because
    that is how the manuscript sets them. Groups are optional rather than
    required, so a four-digit number set without a separator still matches.
    """
    sign, body = ("-", want[1:]) if want.startswith("-") else ("", want)
    head, _, tail = body.partition(".")
    if len(head) < 4:
        return re.escape(want)
    sep = r"(?:\{,\}|\{\,\}|,)?"
    first = len(head) % 3 or 3
    out = re.escape(head[:first])
    for i in range(first, len(head), 3):
        out += sep + re.escape(head[i:i + 3])
    if tail:
        out += re.escape("." + tail)
    return re.escape(sign) + out


def token_pattern(want: str) -> str:
    """The number as a token in its own right, not a run of digits inside one."""
    return r"(?<![0-9.])" + thousands_pattern(want) + r"(?![0-9])"


def strict_pattern(want: str) -> str:
    """A short value, required to be typeset as a quantity rather than found.

    Under four characters a number turns up by coincidence constantly -- in a
    year, a page number, another table's column -- so it has to appear inside a
    math span. The span may carry a unit, a percent sign, or the other half of a
    ratio, since `$223/31$` is where the obligation counts live, and it stays
    short so that a digit buried in a long equation is not read as the claim.
    """
    return r"\$[^$]{0,10}" + token_pattern(want) + r"[^$]{0,16}\$"


def window(text: str, scope: str | None, radius: int = 7000) -> str:
    """The slice of a section a claim is allowed to live in.

    Two tables can legitimately carry the same number, so finding it anywhere in
    the section proves nothing about the table the registry means. `scope` is a
    label, and the search is restricted to the text around it.
    """
    if not scope:
        return text
    m = re.search(r"\\label\{" + re.escape(scope) + r"\}", text)
    if not m:
        return ""
    return text[max(0, m.start() - radius): m.start() + radius]


# Text these patterns must and must not match. The manuscript sets thousands
# with a LaTeX thin comma and spells small counts out, so both forms are here.
MATCH_CASES = (
    ("2166", "$2{,}166$", True),
    ("1400", "$1{,}400$", True),
    ("2166", "$2166$", True),
    ("223", "$223$", True),
    ("-0.31", "$-0.31$", True),
    ("2166", "$2167$", False),
)
STRICT_CASES = (
    ("185", "$185/15$", True),
    ("15", "$185/15$", True),
    ("18", "$185/15$", False),
    ("185", "on 185 of them", False),
    ("96", "$96\\%$", True),
    ("96", "page 96 of", False),
)
WORD_CASES = (
    ("ten", "tighten", False),
    ("ten", "over ten weeks", True),
    ("one", "none of them", False),
    ("five", "five episodes", True),
)


def selftest() -> None:
    """Fail loudly if the matcher cannot match what it is meant to."""
    for want, text, expect in MATCH_CASES:
        got = re.search(r"\$" + thousands_pattern(want) + r"\$", text) is not None
        if got is not expect:
            raise AssertionError(
                f"matcher: {want!r} against {text!r} gave {got}, want {expect}")
    for want, text, expect in STRICT_CASES:
        got = re.search(strict_pattern(want), text) is not None
        if got is not expect:
            raise AssertionError(
                f"strict: {want!r} against {text!r} gave {got}, want {expect}")
    for word, text, expect in WORD_CASES:
        got = re.search(WORD_L + word + WORD_R, text) is not None
        if got is not expect:
            raise AssertionError(
                f"word guard: {word!r} in {text!r} gave {got}, want {expect}")


def run(only: str | None, update: bool) -> int:
    texts = {}
    bad = stale = missing = skipped = 0
    for entry in REGISTRY:
        tag, sec, expr, fmt = entry[:4]
        scope = entry[4] if len(entry) > 4 else None
        if only and only not in tag:
            continue
        try:
            value = eval(expr, dict(ENV))          # noqa: S307 - registry is code
        except FileNotFoundError as e:
            print(f"  SKIP  {tag:34s} result file missing: {e}")
            skipped += 1
            continue
        except Exception as e:
            print(f"  ERROR {tag:34s} {type(e).__name__}: {e}")
            bad += 1
            continue
        want = fmt.format(float(value))
        texts.setdefault(sec, section_text(sec))
        hay = window(texts[sec], scope)
        if scope and not hay:
            print(f"  ERROR {tag:34s} scope label {scope!r} not in {sec}")
            bad += 1
            continue
        # A short value matches by coincidence far too easily: "96" occurs in a
        # page number, a year, another table. For anything under four characters
        # the number has to appear as a typeset quantity, `$96$`, and not merely
        # as those two digits somewhere in the section.
        # LaTeX writes a thousands separator as `2{,}166`, so the digits the
        # registry formats have to be allowed to carry it. Each group
        # boundary is optional, which is how the manuscript sets them.
        loose = token_pattern(want)
        pat = (loose if sec in PLAIN_TEXT_FILES or len(want) >= 4
               else strict_pattern(want))
        present = re.search(pat, hay) is not None
        # The manuscript spells small counts out. A claim written "five
        # beyond-domain excursions" is the same claim as `$5$`, and refusing it
        # would push the typography around to satisfy the checker.
        if not present and re.fullmatch(r"-?\d+", want):
            word = WORDS.get(int(want))
            if word:
                present = re.search(WORD_L + word + WORD_R, hay,
                                    re.IGNORECASE) is not None
        if present:
            where = f"{sec}" + (f" @{scope}" if scope else "")
            print(f"  ok    {tag:34s} {want:>10s}  in {where}")
        else:
            missing += 1
            where = f"{sec}" + (f" @{scope}" if scope else "")
            print(f"  MISS  {tag:34s} {want:>10s}  NOT FOUND in {where}")
            if update:
                print(f"        -> the manuscript should carry {want}")
    print()
    print(f"{len(REGISTRY)} registered; {missing} not found in the text; "
          f"{bad} failed to evaluate; {skipped} with no artifact")
    # A claim whose artifact is absent is a claim with nothing behind it.
    # Reporting it and passing is how an unguarded number reaches a
    # submitted document, so it counts against the gate like the rest.
    return 1 if (missing or bad or skipped) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help="check only entries whose tag contains this")
    ap.add_argument("--update", action="store_true",
                    help="print what the manuscript should say")
    a = ap.parse_args()
    selftest()
    sys.exit(run(a.only, a.update))
