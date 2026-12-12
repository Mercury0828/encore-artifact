"""Revision E1/E2 (R2.4, R1.4b) — the full-year replays, summarized as pre-registered.

Reads the 20-seed full-year metrics written by phase6_F2_table.py and collected by
rev_collect.py (E1: 2024, tag `_yr`; E2: 2025, tag `_yr2025`) and writes, per year,
a month and a quarter table for the certified participant B4 with B2 and B3 as
safety controls:

  mv           market value relative to Idle, $/MW-day (mean over day-seeds)
  committed    committed depth, kW-h/day
  delivery     energy delivery ratio, mean over day-seeds with an obligation
  shortfall    share of activated obligations that fell short
  cib, isb     failures inside the certified domain, safety episodes inside the
               safety set (the certificate; registered gate: 0 all year)
  viol_days    day-seeds over the chip limit, deepest excursion (K)
  ecrs_price   mean hourly day-ahead ECRS clearing price of the replayed days, $/MWh

and the annual value in $/MW-yr (mean $/MW-day over the year's day-seeds x 365,
the submission's convention). Outputs: results/revision_r1/E1/e1_quarters.csv,
e1_months.csv, e1_annual.csv and the same under E2/ with the e2_ prefix.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from encore.data.loaders import load_day_prices  # noqa: E402

RUNS = {"E1": ("2024", "_jobaware_eps03_aci_sel_yr"),
        "E2": ("2025", "_jobaware_eps03_aci_sel_yr2025")}


def per_period(m: pd.DataFrame, key: str, prices: pd.Series) -> pd.DataFrame:
    rows = []
    for k, g in m.groupby(key):
        b4 = g[g.controller == "B4"]
        r = {key: k, "day_seeds": len(b4), "days": b4.date.nunique(),
             "mv": b4.market_value_usd.mean(), "committed": b4.sum_q_kW.mean(),
             "delivery": b4.loc[b4.n_obligations > 0, "delivery_ratio"].mean(),
             "obligations": int(b4.n_obligations.sum()),
             "shortfall": (b4.n_delivery_failures.sum() / b4.n_obligations.sum()
                           if b4.n_obligations.sum() else np.nan),
             "cib": int(b4.n_fail_clean_in_box.sum()),
             "isb": int(b4.n_safety_episodes_in_safe_box.sum()),
             "viol_days_B4": int((b4.T_viol_K > 1e-9).sum()),
             "viol_max_B4": float(b4.T_viol_K.max())}
        for c in ("B2", "B3"):
            gc = g[g.controller == c]
            r[f"mv_{c}"] = gc.market_value_usd.mean()
            r[f"viol_days_{c}"] = int((gc.T_viol_K > 1e-9).sum())
            r[f"viol_max_{c}"] = float(gc.T_viol_K.max())
        r["ecrs_price"] = float(prices[prices.index.isin(b4.date.unique())].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    for exp, (year, sfx) in RUNS.items():
        d = REPO / "results" / "revision_r1" / exp
        f = d / f"metrics_20seed{sfx}.csv"
        if not f.exists():
            print(f"{exp}: {f.name} not collected yet")
            continue
        m = pd.read_csv(f)
        m["month"] = m.date.str.slice(0, 7)
        m["quarter"] = pd.PeriodIndex(m.date, freq="Q").astype(str)
        dates = sorted(m.date.unique())
        prices = pd.Series({dt: float(np.mean(load_day_prices(dt)["pi_cap_hourly"]))
                            for dt in dates})
        q = per_period(m, "quarter", prices)
        mo = per_period(m, "month", prices)
        b4 = m[m.controller == "B4"]
        ann = pd.DataFrame([{
            "year": year, "day_seeds": len(b4), "days": b4.date.nunique(),
            "weeks": m.week.nunique(), "mv_day": b4.market_value_usd.mean(),
            "mv_year": b4.market_value_usd.mean() * 365.0,
            "committed": b4.sum_q_kW.mean(),
            "delivery": b4.loc[b4.n_obligations > 0, "delivery_ratio"].mean(),
            "shortfall": b4.n_delivery_failures.sum() / max(1, b4.n_obligations.sum()),
            "cib": int(b4.n_fail_clean_in_box.sum()),
            "isb": int(b4.n_safety_episodes_in_safe_box.sum()),
            "viol_days_B4": int((b4.T_viol_K > 1e-9).sum()),
            "viol_max_B4": float(b4.T_viol_K.max()),
            "viol_days_B2": int((m[m.controller == "B2"].T_viol_K > 1e-9).sum()),
            "viol_days_B3": int((m[m.controller == "B3"].T_viol_K > 1e-9).sum()),
            "ecrs_price": float(prices.mean())}])
        pre = exp.lower()
        q.to_csv(d / f"{pre}_quarters.csv", index=False)
        mo.to_csv(d / f"{pre}_months.csv", index=False)
        ann.to_csv(d / f"{pre}_annual.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_columns", None):
            print(f"== {exp} ({year})")
            print(ann.round(3).to_string(index=False))
            print(q.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
