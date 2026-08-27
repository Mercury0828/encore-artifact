"""Phase 20 — how the result moves with campus size and with workload volatility.

Reviewer #2 asked for the study to be swept in two directions beyond the single
1 MW hall of the design point.

Campus size
-----------
The plant model is extensive, so a hall of `N` megawatts with its cooling plant
sized in proportion certifies `N` times the depth and earns `N` times the value.
The size question that is not trivial is therefore about a campus of `N`
independently loaded halls, each with its own workload draw and its own
activation. Per megawatt the mean is unchanged, and what changes is the spread and
the tail, because independent halls diversify. This is computed exactly from the
existing twenty-seed replay by resampling seeds into portfolios, so it introduces
no new modelling assumption and no new simulation.

Workload volatility
-------------------
The envelope-level sweep of Section~\\ref{subsec:envelope_measured} shows certified
depth against the volatility factor kappa. This experiment carries the same factor
through the closed loop, so the answer is in market value and certificate
statistics rather than in kilowatts of envelope.

Outputs
-------
    portfolio_scale<suffix>.csv       per campus size, per MW
    volatility_sweep<suffix>.csv      per kappa, closed loop
    provenance_phase20<suffix>.json
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np
import pandas as pd

import phase5_weeks as p5
import phase6_F2_table as p6
from encore.market.portfolio import load_market_config
from encore.plant.params import load_params
from encore.tighten.tube import lqr_gain
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase20"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
SIZES = (1, 2, 5, 10, 20)
KAPPAS = (0.5, 0.75, 1.0, 1.5)
N_DRAW = 40000


def portfolio_scale(metrics_csv: Path, n_draw: int = N_DRAW) -> pd.DataFrame:
    """Per-megawatt distribution of a campus of N independently loaded halls.

    Each hall is one seed of the replay, so a campus of N halls on a given day is
    the mean of N distinct seeds' outcomes on that day. Drawing without replacement
    keeps the halls distinct, which is what independence means here.
    """
    df = pd.read_csv(metrics_csv)
    b4 = df[df.controller == "B4"]
    piv = b4.pivot_table(index="date", columns="seed",
                         values=["market_value_usd", "shortfall_kWh", "T_viol_K"])
    mv = piv["market_value_usd"].to_numpy()
    sf = piv["shortfall_kWh"].to_numpy()
    tv = piv["T_viol_K"].to_numpy()
    n_days, n_seeds = mv.shape
    rng = np.random.default_rng(SEED)
    rows = []
    for N in SIZES:
        if N > n_seeds:
            continue
        vals, shorts, viol = [], [], []
        for _ in range(n_draw):
            d = rng.integers(n_days)
            pick = rng.choice(n_seeds, size=N, replace=False)
            vals.append(mv[d, pick].mean())
            shorts.append(sf[d, pick].mean())
            viol.append(tv[d, pick].max())          # worst hall sets the campus
        vals = np.asarray(vals)
        rows.append({
            "campus_MW": N,
            "mv_mean_usd_day_MW": round(float(vals.mean()), 3),
            "mv_std_usd_day_MW": round(float(vals.std(ddof=1)), 3),
            "mv_p05_usd_day_MW": round(float(np.quantile(vals, 0.05)), 3),
            "mv_p95_usd_day_MW": round(float(np.quantile(vals, 0.95)), 3),
            "days_with_negative_mv": round(float((vals < 0).mean()), 4),
            "shortfall_kWh_day_MW": round(float(np.mean(shorts)), 4),
            "worst_hall_viol_K_p99": round(float(np.quantile(viol, 0.99)), 4),
            "worst_hall_viol_K_max": round(float(np.max(viol)), 4),
            "campus_days_with_a_violation": round(
                float(np.mean(np.asarray(viol) > 1e-6)), 4)})
    return pd.DataFrame(rows)


def volatility_sweep(n_seeds: int = 5) -> pd.DataFrame:
    """Closed-loop replay at several workload-volatility factors.

    Five seeds rather than twenty, because the sweep asks how the arm MOVES with
    volatility and four full twenty-seed replays would buy precision the question
    does not use. The kappa=1 row is the design point and can be read against
    Table 3 of the paper as a check on the smaller sample.
    """
    p6.SEEDS = tuple(range(n_seeds))
    p = load_params()
    cfg = load_market_config()
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    rows = []
    for kappa in KAPPAS:
        label = f"kappa{kappa:g}".replace(".", "p")
        print(f"== kappa={kappa}", flush=True)
        p6.run_source(p5.SOURCE, kappa, label, p5.EPS, p, cfg, K)
        df = pd.read_csv(p6.OUT / f"metrics_20seed{p6.suffix_for(label)}.csv")
        b4 = df[df.controller == "B4"]
        obl = int(b4.n_obligations.sum())
        fail = int(b4.n_delivery_failures.sum())
        # The same replay's idle and deterministic arms. At high volatility the
        # hall runs past the hotspot limit on its own workload, so the depth
        # participation ADDS is the quantity to report, and it needs the arm
        # that does not participate beside the arm that does.
        b1 = df[df.controller == "B1"]
        b2 = df[df.controller == "B2"]
        idle_max = float(b1.T_viol_K.max()) if len(b1) else 0.0
        det_max = float(b2.T_viol_K.max()) if len(b2) else 0.0
        enc_max = float(b4.T_viol_K.max()) if len(b4) else 0.0
        rows.append({
            "kappa": kappa,
            "mv_tenweek": round(float(b4.market_value_usd.mean()), 3),
            # Market value is capacity revenue net of what the plant spends
            # moving its own cooling energy around, and the two move in
            # opposite directions across this sweep, so both are recorded.
            "capacity_revenue_usd": round(float(b4.revenue_usd.mean()), 3),
            "rebound_energy_usd": round(float(b4.rebound_energy_usd.mean()), 3),
            "mv_scarcity": round(float(
                b4[b4.week == "w03-jan-scarcity"].market_value_usd.mean()), 2),
            "committed_kW_day": round(float(b4.sum_q_kW.mean()), 2),
            "delivery_ratio": round(float(b4.delivery_ratio.mean()), 4),
            "n_obligations": obl, "n_failures": fail,
            "fail_rate": round(fail / obl, 4) if obl else np.nan,
            "fail_clean_in_box": int(b4.n_fail_clean_in_box.sum()),
            "safety_episodes": int(b4.n_safety_episodes.sum()),
            "episodes_in_safe_box": int(b4.n_safety_episodes_in_safe_box.sum()),
            "episode_max_K": round(float(b4.safety_episode_max_K.max()), 3),
            "idle_viol_day_seeds": int((b1.T_viol_K > 0).sum()),
            "idle_viol_max_K": round(idle_max, 3),
            "encore_viol_day_seeds": int((b4.T_viol_K > 0).sum()),
            "encore_added_K": round(max(0.0, enc_max - idle_max), 3),
            "det_viol_day_seeds": int((b2.T_viol_K > 0).sum()),
            "det_added_K": round(max(0.0, det_max - idle_max), 3)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # The design point's own file, named by the module that wrote it, so a
    # configuration knob added there does not send this looking for a file that
    # no longer exists under that name.
    metrics = p6.OUT / f"metrics_20seed{p6.suffix_for('jobaware_eps03')}.csv"
    if not metrics.exists():
        raise SystemExit(
            f"{metrics.name} is missing: campus scaling resamples the "
            "twenty-seed replay, so phase6_F2_table must run first")
    print(f"campus scaling from {metrics.name}", flush=True)
    scale = portfolio_scale(metrics)
    scale.to_csv(OUT / f"portfolio_scale{SUFFIX}.csv", index=False)
    print(scale.to_string(index=False))

    vol = volatility_sweep()
    vol.to_csv(OUT / f"volatility_sweep{SUFFIX}.csv", index=False)
    print()
    print(vol.to_string(index=False))

    write_manifest(OUT / f"provenance_phase20{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase20_scale_volatility",
                          "campus_sizes_MW": list(SIZES), "kappas": list(KAPPAS),
                          "n_portfolio_draws": N_DRAW,
                          "source_metrics": metrics.name,
                          "calib": p5.CALIB, "gamma_sel": p5.GAMMA_SEL})
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
