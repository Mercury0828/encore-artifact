"""Phase 26 -- dehumidification economics under the two deployment cases.

Case A  the hall already holds its dew-point setpoint for its own reasons, so the
        drying load is standing and the marginal cost of participating is zero.
        This is what the reported market value assumes.
Case B  the drying exists because the flexibility product needs the floor, so the
        whole bill belongs to the product.

Case B is priced two ways: the standing 24-hour load, and the load attributable
to the hours that actually carry an obligation once the loop's settling lead is
allowed for.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import json

import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_prices, load_day_weather

DH = 1.0  # hour

met = pd.read_csv(REPO / "results/phase6/metrics_20seed_jobaware_eps03_aci_sel.csv")
enc = met[met.controller == "B4"]

# The hours that actually carried an obligation, per day and per seed. An
# earlier version synthesised a schedule from the per-day mean obligation
# count and rounded it to an integer number of hours; under this replay that
# mean sits below 0.75 on almost every day, so it rounded to zero, the dryer
# was never switched on, and the attributed cost came out at exactly zero. The
# recorded hours need no rounding.
OBL_HOURS = pd.read_csv(
    REPO / "results/phase6/obligations_jobaware_eps03_aci_sel.csv")

# per-day obligation count for the certified arm, averaged over seeds
obl = enc.groupby(["week", "date"]).n_obligations.mean()

rows = []
for (week, date), n_obl in obl.items():
    w = load_day_weather(date)
    pr = load_day_prices(date)
    tdew = np.asarray(w["T_dew_fc_hourly"], dtype=float)
    rtm = np.asarray(pr["rtm_15min"], dtype=float).reshape(24, -1).mean(axis=1)
    pcap = np.asarray(pr["pi_cap_hourly"], dtype=float)
    dry_kw = p5.drying_power_W(tdew) / 1e3               # kW, per MW IT
    # standing: every hour of the day
    cost_all = float(np.sum(dry_kw * DH * rtm) / 1e3)    # $/day
    kwh_all = float(np.sum(dry_kw * DH))
    # committed-hour attribution: the hours that carried an obligation on this
    # day, plus one hour of lead each side, which is what the loop needs to
    # settle at the setpoint. Each seed is its own facility with its own
    # schedule, so the cost is the mean over the seeds this day was replayed at.
    day_obl = OBL_HOURS[OBL_HOURS["date"] == date]
    seeds = sorted(enc[enc["date"] == date]["seed"].unique())
    per_seed_cost, per_seed_kwh, per_seed_hours = [], [], []
    for sd in seeds:
        sel = np.zeros(24, dtype=bool)
        for h in day_obl[day_obl["seed"] == sd]["hour"].astype(int):
            for hh in (h - 1, h, h + 1):
                if 0 <= hh < 24:
                    sel[hh] = True
        per_seed_cost.append(float(np.sum(dry_kw[sel] * DH * rtm[sel]) / 1e3))
        per_seed_kwh.append(float(np.sum(dry_kw[sel] * DH)))
        per_seed_hours.append(int(sel.sum()))
    cost_sel = float(np.mean(per_seed_cost)) if per_seed_cost else 0.0
    kwh_sel = float(np.mean(per_seed_kwh)) if per_seed_kwh else 0.0
    sel = np.zeros(24, dtype=bool)          # kept for the hours-selected field
    sel[:int(round(np.mean(per_seed_hours)))] = True if per_seed_hours else False
    rows.append({"week": week, "date": date, "n_obl": n_obl,
                 "dry_kw_mean": float(dry_kw.mean()),
                 "kwh_all": kwh_all, "cost_all": cost_all,
                 "hours_sel": int(sel.sum()),
                 "kwh_sel": kwh_sel, "cost_sel": cost_sel,
                 "rtm_mean": float(rtm.mean())})

df = pd.DataFrame(rows)
mv = float(enc.market_value_usd.mean())

print(f"days                {len(df)}")
print(f"ENCORE market value {mv:.3f} $/day/MW  (case A, drying standing)")
print()
print(f"drying load         {df.dry_kw_mean.mean():.3f} kW mean, "
      f"{df.kwh_all.mean():.1f} kWh/day")
print(f"case B standing     {df.cost_all.mean():.3f} $/day  -> MV "
      f"{mv - df.cost_all.mean():.3f}")
print(f"case B committed    {df.cost_sel.mean():.3f} $/day over "
      f"{df.hours_sel.mean():.1f} h/day -> MV {mv - df.cost_sel.mean():.3f}")
print(f"mean RTM            {df.rtm_mean.mean():.2f} $/MWh")
print()
print(df.groupby("week")[["dry_kw_mean", "cost_all", "cost_sel", "n_obl"]]
      .mean().round(3).to_string())

out = {"mv_case_a": mv,
       "dry_kw_mean": float(df.dry_kw_mean.mean()),
       "kwh_per_day": float(df.kwh_all.mean()),
       "cost_standing_usd_day": float(df.cost_all.mean()),
       "cost_committed_usd_day": float(df.cost_sel.mean()),
       "hours_committed": float(df.hours_sel.mean()),
       "mv_case_b_standing": float(mv - df.cost_all.mean()),
       "mv_case_b_committed": float(mv - df.cost_sel.mean()),
       "rtm_mean_usd_mwh": float(df.rtm_mean.mean()),
       "n_days": int(len(df))}
p = REPO / "results/phase15/drying_economics.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=2))
df.to_csv(REPO / "results/phase15/drying_economics.csv", index=False)
print("\nwrote", p)
