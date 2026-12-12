"""Revision E3 (R2.2, R2.5) — summarize the ECRS-rule runs as pre-registered.

Reads, from results/revision_r1/E3/ (filled by rev_collect.py), every
metrics_20seed / obligations / offers_hourly file of an E3 run and writes
results/revision_r1/E3/e3_summary.csv with, per period, activation model and
delivery budget:

  committed          mean committed depth of ENCORE (kW-h/day)
  mv_ecrs            market value under the ECRS rules since RTC+B: capacity at the
                     day-ahead clearing price, real-time energy and wear as in the
                     replay, no shortfall charge (= replay value + shortfall penalty)
  mv_replay          market value under the replay's own settlement (gamma = 2)
  calls              activated obligations of ENCORE
  delivery_ratio     delivered / required energy over the calls, pooled
  energy_pass        share of calls that delivered at least 95 % of the energy
  ercot_pass_precall share of calls with >= 95 % of the offered MW at ten minutes and
                     in every 15-minute interval of the call, against the cooling
                     power of the five minutes before the call (ERCOT's reading)
  ercot_pass_band    the full band of ERCOT's ten-minute criterion against the pre-call
                     reading: at least 95 % and at most 150 % of the offered MW at ten
                     minutes, at least 95 % in every 15-minute interval (amendment of
                     2026-12-11 02:02; computed from the per-call fields, so the
                     uncapped runs are re-scored without a new run)
  over_cap           share of calls whose ten-minute cut exceeds 150 % of the offer
  deployment         'uncapped' or 'capped 1.5' (ENCORE_RESP_CAP)
  ercot_pass_base    the same against the replay baseline
  calls_no_precall   calls at midnight, which have no pre-call reading inside the
                     day's replay; they are scored against the baseline only and
                     left out of ercot_pass_precall (also for rows written before
                     phase6_F2_table.py stopped filling that reading with Pb[0])
  cib, isb           failures inside the certified domain, safety episodes inside
                     the safety set (the certificate)
  viol_max_K         deepest excursion

  ecrs_price         mean hourly day-ahead ECRS clearing price of the replayed days ($/MWh)
  band_on_premise    band share of the calls that start on the certified premise
  miss_off_premise, miss_outside_set, miss_cut_held, miss_other
                     the calls outside the band (pre-call reading available), split
                     in this order: started off the certified premise (warm start);
                     met a disturbance outside the delivery set; held at least 95 %
                     of the offer against the replay baseline at ten minutes and in
                     every 15-minute interval (the pre-call reading missed a rise of
                     the hall's own load during the call); any other. Read for the
                     capped rows: without the cap most misses are cuts above 150 %
                     of the offer, which the split does not separate
  miss_on_premise_short, miss_on_premise_delivered
                     the misses that started on the premise, split by the replay's
                     delivery verdict (fell short / delivered in full)

and e3_exposure.csv: the award share of ENCORE by hour of day (per period, one-hour
product) applied to the start hours of the 17 recorded 2024 ECRS releases, giving
the expected calls per year and, with the per-call ERCOT failure share of the same
period and delivery budget, the expected ERCOT-criterion failures per year (an
extrapolation, stated as such; period B added 2026-12-11 as registered: "Outputs
and acceptance: as for period A").
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from encore.data.loaders import load_day_prices  # noqa: E402

E3 = REPO / "results" / "revision_r1" / "E3"
CAL = E3 / "ercot_ecrs_releases_2024.csv"


def parse(sfx: str) -> dict:
    cfg = re.search(r"jobaware_(eps0\d)", sfx).group(1)
    period = "B (2025-12-05 to 2026-11-30)" if "_p2025" in sfx else "A (ten 2024 weeks)"
    model = "recorded 2024 releases" if "_cal" in sfx else \
        "Bernoulli p=" + re.search(r"_pa([0-9p]+)", sfx).group(1).replace("p", ".", 1)
    cap = re.search(r"_cap([0-9p]+)", sfx)
    return {"period": period, "calls_model": model,
            "eps_d": 0.3 if cfg == "eps03" else 0.1,
            "deployment": ("capped " + cap.group(1).replace("p", ".", 1)) if cap else "uncapped"}


def main():
    rows, shares, price_cache = [], {}, {}
    for mf in sorted(E3.glob("metrics_20seed_jobaware_eps0*_aci_sel_d60*.csv")):
        sfx = mf.name[len("metrics_20seed"):-4]
        m = pd.read_csv(mf)
        b4 = m[m.controller == "B4"]
        obf = E3 / f"obligations{sfx}.csv"
        # a run whose calls never met a committed hour writes an empty obligations file
        ob = (pd.read_csv(obf) if obf.stat().st_size > 8 else
              pd.DataFrame(columns=["hour", "q_kW", "shortfall_kWh", "ercot_pass_precall",
                                    "ercot_pass_baseline"]))
        midnight = ob["hour"] == 0
        pre_ok = ob.loc[~midnight, "ercot_pass_precall"].astype(bool)
        obn = ob.loc[~midnight]
        if len(obn) and "resp10_vs_precall_kW" in obn:
            q = obn["q_kW"].astype(float)
            r10 = obn["resp10_vs_precall_kW"].astype(float)
            rmin = obn["min_interval_vs_precall_kW"].astype(float)
            band = (r10 >= 0.95 * q) & (r10 <= 1.5 * q * (1 + 1e-9) + 1e-9) & (rmin >= 0.95 * q)
            over = (r10 > 1.5 * q * (1 + 1e-9) + 1e-9)
            # a delivery below 95 % of the award within ten minutes: what
            # Protocols 8.1.1.1(9) counts toward individual disqualification
            strike10 = (r10 < 0.95 * q)
            ws = obn["warm_start"].astype(bool)
            oob = obn["cause"].astype(str) == "out_of_box"
            held = ((obn["resp10_vs_baseline_kW"].astype(float) >= 0.95 * q)
                    & (obn["min_interval_vs_baseline_kW"].astype(float) >= 0.95 * q))
            miss = ~band
            cats = {"band_on_premise": band[~ws].mean() if (~ws).any() else np.nan,
                    "miss_off_premise": int((miss & ws).sum()),
                    "miss_outside_set": int((miss & ~ws & oob).sum()),
                    "miss_cut_held": int((miss & ~ws & ~oob & held).sum()),
                    "miss_other": int((miss & ~ws & ~oob & ~held).sum()),
                    # the on-premise misses by the replay's own delivery verdict
                    "miss_on_premise_short": int((miss & ~ws & obn["failed"].astype(bool)).sum()),
                    "miss_on_premise_delivered": int((miss & ~ws & ~obn["failed"].astype(bool)).sum())}
        else:
            band = over = strike10 = pd.Series(dtype=bool)
            cats = {}
        req = ob["q_kW"] * 1.0                        # one-hour call: kW x 1 h = kWh
        dr = 1.0 - ob["shortfall_kWh"].sum() / req.sum() if len(ob) else np.nan
        e_ok = (ob["shortfall_kWh"] <= 0.05 * req).mean() if len(ob) else np.nan
        row = {**parse(sfx), "suffix": sfx, "day_seeds": len(b4),
               "committed": b4.sum_q_kW.mean(),
               "mv_ecrs": (b4.market_value_usd + b4.penalty_usd).mean(),
               "mv_replay": b4.market_value_usd.mean(),
               "calls": int(b4.n_obligations.sum()), "delivery_ratio": dr,
               "energy_pass": e_ok,
               "ercot_pass_precall": pre_ok.mean() if len(pre_ok) else np.nan,
               "calls_no_precall": int(midnight.sum()),
               "ercot_pass_band": band.mean() if len(band) else np.nan,
               "over_cap": over.mean() if len(over) else np.nan,
               "strike10": strike10.mean() if len(strike10) else np.nan,
               "ercot_pass_base": ob["ercot_pass_baseline"].mean() if len(ob) else np.nan,
               "cib": int(b4.n_fail_clean_in_box.sum()),
               "isb": int(b4.n_safety_episodes_in_safe_box.sum()),
               "viol_days": int((b4.T_viol_K > 1e-9).sum()),
               "viol_max_K": b4.T_viol_K.max(), **cats}
        dates = tuple(sorted(b4.date.unique()))
        if dates not in price_cache:
            price_cache[dates] = float(np.mean([np.mean(load_day_prices(d)["pi_cap_hourly"])
                                                for d in dates]))
        row["ecrs_price"] = price_cache[dates]
        rows.append(row)
        of = E3 / f"offers_hourly{sfx}.csv"
        # The offers do not depend on the cap (it acts only inside a call), so either
        # deployment gives the award shares; period B has capped runs first.
        key = (row["period"][0], row["eps_d"], row["calls_model"])
        if of.exists() and "Bernoulli" in row["calls_model"] and key not in shares:
            o = pd.read_csv(of)
            shares[key] = (o.q_B4_kW > 0).groupby(o.hour).mean()
    summ = pd.DataFrame(rows)
    summ.to_csv(E3 / "e3_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(summ.drop(columns=["suffix"]).round(3).to_string(index=False))

    cal = pd.read_csv(CAL)
    hours = cal["start_local"].str.slice(0, 2).astype(int)
    exp = []
    for (per, eps_d, model), sh in sorted(shares.items()):
        calls_per_year = float(sum(sh.get(h, 0.0) for h in hours))
        # The award shares come from the uncapped run; the capped run has the same
        # offers and calls (the cap acts only inside a call). The registered floor
        # (ten-minute cut and every 15-minute interval at least 95 %) is the
        # conservative failure count; the ten-minute strike is what 8.1.1.1(9) names.
        for dep in ("uncapped", "capped 1.5"):
            sel = summ[(summ.eps_d == eps_d) & (summ.calls_model == model)
                       & summ.period.str.startswith(per) & (summ.deployment == dep)]
            if not len(sel):
                continue
            fail_share = 1.0 - float(sel["ercot_pass_precall"].iloc[0])
            strike = float(sel["strike10"].iloc[0])
            lam = calls_per_year * fail_share
            exp.append({"period": per, "eps_d": eps_d, "award_shares_from": model,
                        "deployment": dep,
                        "recorded_releases_2024": len(cal),
                        "expected_calls_per_year": calls_per_year,
                        "per_call_ercot_failure_share": fail_share,
                        "expected_ercot_failures_per_year": lam,
                        "p_two_failures_in_a_year_poisson": 1.0 - np.exp(-lam) * (1.0 + lam),
                        "per_call_strike10_share": strike,
                        "expected_strikes10_per_year": calls_per_year * strike})
    pd.DataFrame(exp).to_csv(E3 / "e3_exposure.csv", index=False)
    print(pd.DataFrame(exp).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
