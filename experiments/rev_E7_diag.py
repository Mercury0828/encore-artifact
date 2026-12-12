"""Revision E7 diagnosis: why the 30 MJ/K tank lowers the closed-loop commitment.

For a few replay days, rebuild the day-ahead offers of B2 (no margin) and B4
(certified, calibrators at their fitted state) for the base plant and for the plant
with the tank, with the gain recomputed (as in the closed loop) and with the base
gain, and print per hour the envelope F used and the offer q chosen, with the
degradation cost of the chosen plan. Output: results/revision_r1/E7/diag/offers_by_hour.csv
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import pandas as pd  # noqa: E402

import phase5_weeks as p5  # noqa: E402
from encore.data.loaders import load_day_prices, load_day_weather  # noqa: E402
from encore.data.residuals import RealRecordPool  # noqa: E402
from encore.market.portfolio import load_market_config  # noqa: E402
from encore.plant.params import load_params, with_extra_facility_mass  # noqa: E402
from encore.tighten.provider import make_calibrators  # noqa: E402
from encore.tighten.tube import lqr_gain  # noqa: E402

DAYS = sys.argv[1:] or ["2024-05-15", "2024-01-16", "2024-08-14"]


def main():
    base = load_params()
    cfg = load_market_config()
    tank = with_extra_facility_mass(base, 30e6)
    K0 = lqr_gain(base, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    Kt = lqr_gain(tank, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    pool = RealRecordPool(base.Q_IT_nom, seed=20260610, role="fit", source="alibaba_jobaware")
    feats, recs = pool.features_records()
    cb, cbs = make_calibrators(feats, recs, eps_del=0.3, eps_safe=p5.EPS_SAFE, kind=p5.CALIB,
                               k=80, k_cal=150, n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    rows = []
    for d in DAYS:
        prices, weather = load_day_prices(d), load_day_weather(d)
        for label, p, K in (("base", base, K0), ("tank_Krecomputed", tank, Kt), ("tank_Kbase", tank, K0)):
            pool_saa = RealRecordPool(base.Q_IT_nom, seed=20260611, role="fit", source="alibaba_jobaware")
            st = p5.offers_static(p, cfg, pool_saa, prices, weather, K, eps=0.3)
            ce = p5.offers_certified(p, cfg, cb, prices, weather, K, eps=0.3, cb_safe=cbs)
            for h in range(24):
                rows.append({"date": d, "plant": label, "hour": h,
                             "F_B2_kW": st["B2"][h].F_W / 1e3, "q_B2_kW": st["B2"][h].q_W / 1e3,
                             "F_B4_kW": ce["B4"][h].F_W / 1e3, "q_B4_kW": ce["B4"][h].q_W / 1e3})
            print(d, label, "sum q B2 %.1f  B4 %.1f" % (sum(r["q_B2_kW"] for r in rows[-24:]),
                                                        sum(r["q_B4_kW"] for r in rows[-24:])), flush=True)
    out = REPO / "results" / "revision_r1" / "E7" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "offers_by_hour.csv", index=False)


if __name__ == "__main__":
    main()
