"""Phase 15 — dehumidification as a purchasable input to the flexibility envelope.

Reviewer #1 asked what the dehumidification equipment does, how its electricity
draw is modelled, and how it moves the computed envelope. This experiment answers
the third question with the envelope itself rather than with the extraction bound,
because the extraction bound is only one of the constraints that can bind.

What it produces
----------------
1. trade-off table: for a range of ambient dew points, the certified offer as a
   function of the hall dew point the dehumidifier holds, alongside the electric
   power that drying costs. Net depth subtracts the drying power from the offer,
   which is the number that matters to a market participant, because a kilowatt
   spent on drying is a kilowatt the meter no longer sees shed.
2. sensitivity to the makeup airflow, which is the least well known parameter of
   the humidity model and the one a commissioning test would pin down.

Outputs: results/phase15/humidity_tradeoff.csv, humidity_airflow_sweep.csv,
         humidity_tradeoff.pdf/.png
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import phase5_weeks as p5
from encore.data.loaders import load_day_weather
from encore.data.residuals import RealRecordPool
from encore.envelope.geometry import max_q
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.market.offering import envelope_for, ready_state_for
from encore.plant.humidity import HumiditySpec, dehum_power, supply_floor
from encore.plant.params import load_params
from encore.tighten.provider import make_calibrators
from encore.tighten.tube import build_tube, lqr_gain
from encore.utils.plotting import savefig, use_style
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase15"
SEED = 20260610
SOURCE = "alibaba_jobaware"
N_STATES = 3
N = 12
EPS_DEL, EPS_SAFE = 0.3, 0.05
R_GAIN_KW = 300.0
HOUR = 14                    # the running example's hour
AMBIENT = (14.0, 18.0, 22.0, 26.0)
T_WB = p5.T_WB              # the wet bulb the mainline certifies at
AIRFLOWS = (0.6, 1.2, 2.4)   # kg/s of makeup air per MW of IT load


def certified_depth(p, bD, bS, K, T_dew_eff):
    """Certified offer [W] at a hall dew point, built as the offering builds it.

    Every step is the offering's own: the ready state carries the safety set's
    dew budget, so the plant starts above the robustified floor rather than below
    it, and the envelope comes from `envelope_for` under the nested sets. A hand
    built state is not comparable, and neither is one pre-cooled to the nominal
    floor, because the tightened program is infeasible from there and the curve
    then measures the mismatch instead of the trade-off.
    """
    guard = bS.w_D
    floor = supply_floor(T_dew_eff + guard, p.T_in_min, p.delta_cond)
    spec = EnvelopeSpec(n_states=N_STATES, T_dew=float(T_dew_eff), T_wb=T_WB,
                        d_min=30.0)
    x0 = ready_state_for(p, float(T_dew_eff) + guard, N_STATES)
    q, _ = envelope_for(p, spec, x0, "certified", box=bD, K=K, box_safe=bS)
    return (0.0 if not np.isfinite(q) else max(float(q), 0.0)), float(floor)


def setpoint_derivation(p, cbD, cbS, K):
    """Per-stratum knees, and what each candidate setpoint is worth on the replay.

    The knee of a stratum is where its robustified condensation bound reaches the
    equipment floor, at `T_in_min - delta_c - w_D`. A single facility setpoint has
    to clear the lowest of them, so the integer below the minimum knee is the
    value the hall should hold. The sweep then confirms on the actual replay
    weather that certified depth is flat at and below that point while drying
    power keeps rising, which is what makes it the net optimum rather than merely
    the first value that works.
    """
    knees = []
    for h in range(24):
        bS_h = cbS.box(RealRecordPool.hour_features(h))
        knees.append({"hour": h, "w_D_K": float(bS_h.w_D),
                      "knee_C": float(p.T_in_min - p.delta_cond - bS_h.w_D)})
    by_stratum = {}
    for r in knees:
        by_stratum.setdefault(round(r["w_D_K"], 4), r)
    rows = sorted(by_stratum.values(), key=lambda r: r["knee_C"])
    chosen = float(np.floor(min(r["knee_C"] for r in rows)))

    weather = [np.asarray(load_day_weather(d)["T_dew_fc_hourly"], dtype=float)
               for wk, st in p5.WEEKS.items() for d in p5.week_dates(st)]
    spec_h = HumiditySpec()
    cache = {}

    def depth(hall, h):
        key = (round(hall, 2), h)
        if key not in cache:
            bD_h = cbD.box(RealRecordPool.hour_features(h))
            bS_h = cbS.box(RealRecordPool.hour_features(h))
            cache[key] = certified_depth(p, bD_h, bS_h, K, hall)[0]
        return cache[key]

    sweep = []
    # 9 C is included because the knee falls between 8 and 9, so the integer
    # optimum is decided there and not by the coarser grid.
    for setp in (99.0, 16.0, 12.0, 10.0, 9.0, 8.0, 7.0, 6.0, 4.0):
        tot = pw = 0.0
        n = zero = 0
        for v in weather:
            for h, amb in enumerate(v):
                q = depth(min(float(amb), setp), h % 24)
                tot += q
                pw += float(dehum_power(spec_h, float(amb), min(float(amb), setp)))
                n += 1
                zero += int(q <= 1.0)
        sweep.append({"setpoint_C": setp if setp < 90 else np.nan,
                      "mean_certified_kW": tot / n / 1e3,
                      "hours_certifying_nothing": zero / n,
                      "mean_drying_kW": pw / n / 1e3,
                      "mean_net_kW": (tot - pw) / n / 1e3})
    return rows, sweep, chosen


def main():
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    K = lqr_gain(p, N_STATES, r_u=1.0 / (R_GAIN_KW * 1e3) ** 2)

    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=SOURCE)
    feats, recs = pool.features_records()
    # The mainline construction, so this table's depths are the paper's depths.
    cbD, cbS = make_calibrators(feats, recs, eps_del=EPS_DEL, eps_safe=EPS_SAFE,
                                kind=p5.CALIB, k=80, k_cal=150,
                                n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    bS = cbS.box(RealRecordPool.hour_features(HOUR))
    bD = cbD.box(RealRecordPool.hour_features(HOUR))
    # Where the robustified condensation bound reaches the equipment floor. Below
    # this the floor is the equipment's and drying buys nothing more.
    knee = p.T_in_min - p.delta_cond - bS.w_D
    print(f"safety dew budget {bS.w_D:.2f} K; robustified knee at "
          f"{knee:.2f} C (nominal knee {p.T_in_min - p.delta_cond:.2f} C)",
          flush=True)

    spec_h = HumiditySpec()
    rows = []
    for amb in AMBIENT:
        # drying below the point where the floor reaches the equipment limit buys
        # nothing, so the sweep stops two kelvin past that knee
        targets = np.arange(amb, min(knee - 2.0, amb) - 0.01, -1.0)
        if targets.size == 0:
            targets = np.array([amb])
        for T_in_dew in targets:
            P_dh = float(dehum_power(spec_h, amb, T_in_dew))
            q, floor = certified_depth(p, bD, bS, K, T_in_dew)
            rows.append({"T_dew_amb_C": amb, "T_dew_in_C": float(T_in_dew),
                         "floor_C": floor, "P_dehum_kW": P_dh / 1e3,
                         "q_certified_kW": q / 1e3,
                         "q_net_kW": (q - P_dh) / 1e3,
                         "m_dot_air_kg_s": spec_h.m_dot_air})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "humidity_tradeoff.csv", index=False)

    # airflow sensitivity at the humid ambient
    rows2 = []
    for m_air in AIRFLOWS:
        sp = HumiditySpec(m_dot_air=m_air)
        for amb in AMBIENT:
            # The sweep has to reach past the knee, because the knee is where
            # the curve flattens and the optimum sits on the flat part. Stopping
            # at it reports the last point before the optimum as the optimum.
            targets = np.arange(amb, min(knee - 2.0, amb) - 0.01, -1.0)
            if targets.size == 0:
                targets = np.array([amb])
            best = None
            for T_in_dew in targets:
                P_dh = float(dehum_power(sp, amb, T_in_dew))
                q, floor = certified_depth(p, bD, bS, K, T_in_dew)
                net = q - P_dh
                if best is None or net > best["net_W"]:
                    best = {"net_W": net, "T_dew_in_C": float(T_in_dew),
                            "P_dehum_kW": P_dh / 1e3, "q_kW": q / 1e3,
                            "floor_C": floor}
            q0, _ = certified_depth(p, bD, bS, K, amb)
            rows2.append({"m_dot_air_kg_s": m_air, "T_dew_amb_C": amb,
                          "q_undried_kW": q0 / 1e3,
                          "q_best_net_kW": best["net_W"] / 1e3,
                          "T_dew_in_best_C": best["T_dew_in_C"],
                          "P_dehum_at_best_kW": best["P_dehum_kW"],
                          "gain_kW": (best["net_W"] - q0) / 1e3})
    df2 = pd.DataFrame(rows2)
    df2.to_csv(OUT / "humidity_airflow_sweep.csv", index=False)

    setpoint_rows, sweep_rows, chosen = setpoint_derivation(p, cbD, cbS, K)
    pd.DataFrame(setpoint_rows).to_csv(OUT / "setpoint_knees.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(OUT / "setpoint_sweep.csv", index=False)
    print("\n per-stratum knees")
    print(pd.DataFrame(setpoint_rows).to_string(index=False))
    print(f"\n facility setpoint = {chosen:.0f} C "
          "(the integer clearing every stratum's knee)")
    print("\n replay-wide sweep over the setpoint")
    print(pd.DataFrame(sweep_rows).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for amb in AMBIENT:
        g = df[df.T_dew_amb_C == amb]
        ax[0].plot(g.T_dew_in_C, g.q_certified_kW, marker="o", ms=3,
                   label=f"ambient dew {amb:.0f} C")
        ax[1].plot(g.P_dehum_kW, g.q_net_kW, marker="o", ms=3,
                   label=f"ambient dew {amb:.0f} C")
    ax[0].set_xlabel("hall dew point held by the dehumidifier [C]")
    ax[0].set_ylabel("certified offer [kW]")
    ax[0].invert_xaxis()
    ax[1].set_xlabel("dehumidification power [kW]")
    ax[1].set_ylabel("certified offer net of drying [kW]")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, OUT / "humidity_tradeoff")

    write_manifest(OUT / "provenance_humidity.json", seed=SEED,
                   extra={"experiment": "phase15_humidity", "hour": HOUR,
                          "ambient_dew_C": list(AMBIENT),
                          "airflows_kg_s": list(AIRFLOWS),
                          "n_states": N_STATES})

    print(df.to_string(index=False))
    print()
    print(df2.to_string(index=False))


if __name__ == "__main__":
    main()
