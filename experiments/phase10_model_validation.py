"""Phase 10 — dynamic thermal-model validation (Applied Energy reviewer response).

The 3-node lumped thermal model was previously validated only against a single
steady-state supply-sweep anchor ([Gheni26], phase0_supply_sweep). This experiment
adds a *dynamic* validation of the same model, self-contained on config/plant.yaml
with no external data traces. It produces:

  1. TRANSIENT VALIDATION — closed-loop step responses (Q_IT +10%, supply-temp T_in
     -2 K, and a cooling-power / heat-rejection step) for both the 2- and 3-state
     models. Identified time constants (junction/loop/facility) are checked against
     the project acceptance bands (junction < 1 min; loop 5-20 min; facility 20-60 min;
     junction fast vs loop) and the transient energy balance is verified to close to
     machine precision.

  2. STEADY-STATE VALIDATION — a (Q_IT, T_in) grid sweep verifying that the
     steady-state energy balance (heat in == cooling reject at every interface) holds
     to machine precision, and reproduction of the [Gheni26] supply-sweep anchor
     (~63.3% cooling-power reduction across the 17->25 C sweep, cross-checked against
     results/phase0/supply_sweep.csv).

  3. FROZEN-COP APPROXIMATION ERROR — during each transient step response, the cooling
     electric power computed with the frozen-COP surrogate (COP evaluated at the
     baseline / nominal supply temperature, as used inside the optimizer) is compared
     against COP evaluated at the *instantaneous* supply temperature implied by the
     evolving state. Max/mean relative error and its sign (conservative <=> frozen
     surrogate over-estimates power) are reported.

  4. A dynamic-response FIGURE (results/phase10/model_validation.pdf) with T_j/T_w/T_f
     trajectories for the step experiments plus the frozen-COP error trace.

  5. A provenance manifest.

Does NOT modify any existing experiment or any results/phase0..9 file.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from encore.plant import power
from encore.plant.dynamics import (
    closed_loop_affine, simulate_affine, steady_state, time_constants,
)
from encore.plant.params import load_params
from encore.utils.plotting import savefig, use_style
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase10"
PHASE0 = REPO / "results" / "phase0"
SEED = 20260610  # deterministic experiment; recorded by convention (matches phase0)

# Acceptance bands (guide 6.1, mirrored from phase0_step_response.py).
TAU_JUNCTION_MAX_MIN = 1.0
TAU_LOOP_BAND_MIN = (5.0, 20.0)
TAU_FACILITY_BAND_MIN = (20.0, 60.0)
ENERGY_CLOSURE_MAX = 1e-6         # transient closure target (asked: ~1e-6 or better)
SS_CLOSURE_MAX = 1e-9             # steady-state closure: machine precision
GHENI_TARGET = 0.633             # [Gheni26] anchor reduction
GHENI_TOL = 0.02                 # +/- 2 percentage points around the anchor


# --------------------------------------------------------- transient validation

def run_step(p, n_states, kind, horizon_s):
    """One closed-loop step experiment from the nominal steady state.

    Returns dict with t, X (states), taus_s, energy closure, and the supply-temperature
    trajectory used for the frozen-COP comparison. Steps:
        QIT+10%   : IT heat load +10 %
        Tin-2K    : supply temperature -2 K (via chiller ref for 3-state)
        qrej+15%  : heat-rejection / cooling-power step (facility side)
    """
    x0, _ = steady_state(p, n_states, p.Q_IT_nom, p.T_in_nom)
    Q, T_in = p.Q_IT_nom, p.T_in_nom
    q_rej0 = p.Q_IT_nom
    T_f_ref = p.T_in_nom - p.delta_hx  # baseline facility ref (3-state)

    if kind == "QIT+10%":
        Q = 1.1 * p.Q_IT_nom
    elif kind == "Tin-2K":
        T_in = p.T_in_nom - 2.0
        # 3-state realizes a supply drop by lowering the chiller facility-temp reference
        T_f_ref = (p.T_in_nom - p.delta_hx) - (p.T_in_nom - T_in)
    elif kind == "qrej+15%":
        # cooling-power step: raise the facility heat-rejection setpoint (3-state only
        # law); for the 2-state model, emulate with a small supply drop of equal duty.
        q_rej0 = 1.15 * p.Q_IT_nom
        if n_states == 2:
            # 2-state has no q_rej lever; approximate a stronger-cooling step as a
            # supply-temperature drop that removes the same extra 15% duty at nominal mc.
            T_in = p.T_in_nom - 0.15 * p.Q_IT_nom / (p.m_dot_nom * p.cp)
    else:
        raise ValueError(kind)

    if n_states == 2:
        A_cl, b = closed_loop_affine(p, 2, Q, p.m_dot_nom, T_in=T_in)
    else:
        A_cl, b = closed_loop_affine(
            p, 3, Q, p.m_dot_nom, q_rej0=q_rej0, T_f_ref=T_f_ref)

    n_steps = int(round(horizon_s / p.dt_sim))
    X, IX = simulate_affine(A_cl, b, x0, p.dt_sim, n_steps)
    t = np.arange(n_steps + 1) * p.dt_sim

    # --- exact energy bookkeeping (guide 6.1) ---
    mc = p.m_dot_nom * p.cp
    T_total = n_steps * p.dt_sim
    if n_states == 2:
        E_out = mc * (IX[:, 1].sum() - T_in * T_total)
        C = np.array([p.C_j, p.C_w])
    else:
        q_rej_int = q_rej0 * T_total + p.k_rej * (IX[:, 2].sum() - T_f_ref * T_total)
        E_out = q_rej_int
        C = np.array([p.C_j, p.C_w, p.C_f])
    E_in = Q * T_total
    closure = abs(E_in - E_out - C @ (X[-1] - X[0])) / E_in

    # --- instantaneous supply temperature for the frozen-COP comparison ---
    # The COP map is driven by the coolant supply temperature seen by the chiller.
    # 3-state (passive CDU): supply temp = T_f + delta_hx (facility loop feeds the CDU).
    # 2-state (no facility node): the temperature the chiller sees on the return is the
    #   evolving coolant-loop temperature T_w.
    if n_states == 3:
        T_supply_inst = X[:, 2] + p.delta_hx
    else:
        # 2-state has NO facility node: the chiller supply temperature is the fixed
        # boundary T_in, so the frozen-COP surrogate is exact by construction (the COP
        # driver does not move during the transient). Reported as a zero-error control.
        T_supply_inst = np.full(X.shape[0], T_in)
    # Frozen COP is evaluated at the PRE-STEP supply temperature (the value the optimizer
    # freezes at the operating point) so the reported error isolates the transient
    # approximation only: it is zero at t=0 and grows as the state departs from x0.
    T_supply_base = float(T_supply_inst[0])

    taus = time_constants(A_cl)
    return {
        "n_states": n_states, "kind": kind, "t": t, "X": X,
        "taus_s": taus, "closure": closure,
        "T_supply_inst": T_supply_inst, "T_supply_base": T_supply_base,
        "q_rej0": q_rej0,
    }


def frozen_cop_error(p, info):
    """Relative error of frozen-COP electric power vs instantaneous-COP over a transient.

    Frozen surrogate: P_chiller = q_rej / COP(T_supply_base).
    Instantaneous   : P_chiller = q_rej / COP(T_supply_inst(t)).
    rel_err = (P_frozen - P_inst) / P_inst  (positive => surrogate over-estimates =>
    conservative). q_rej is held at its post-step reject setpoint (chiller duty).
    """
    T_wb = float(p.gheni["T_wb_calib_C"])
    q_rej = info["q_rej0"]
    cop_base = float(power.cop(p, info["T_supply_base"], T_wb))
    cop_inst = np.asarray(power.cop(p, info["T_supply_inst"], T_wb))
    P_frozen = q_rej / cop_base
    P_inst = q_rej / cop_inst
    rel = (P_frozen - P_inst) / P_inst
    return rel


# ------------------------------------------------------ steady-state validation

def steady_state_grid(p):
    """Grid sweep of (Q_IT, T_in); verify heat-in == reject at every interface.

    Returns a DataFrame with the max energy-balance residual per grid point.
    """
    Q_grid = np.linspace(0.5 * p.Q_IT_nom, 1.2 * p.Q_IT_nom, 8)
    Tin_grid = np.linspace(p.T_in_min, p.T_in_max, 8)
    rows = []
    for Q in Q_grid:
        for Tin in Tin_grid:
            x3, u3 = steady_state(p, 3, Q, Tin)
            T_j, T_w, T_f = x3
            q_ext, q_rej = u3
            # interface residuals (all should be exactly 0 at steady state):
            r_jw = p.h_jw * (T_j - T_w) - Q                       # junction->coolant
            r_wf = p.m_dot_nom * p.cp * (T_w - T_f - p.delta_hx) - q_ext  # coolant->facility
            r_rej = q_rej - Q                                     # facility->ambient
            r_ext = q_ext - Q
            res = max(abs(r_jw), abs(r_wf), abs(r_rej), abs(r_ext)) / max(Q, 1.0)
            rows.append({"Q_IT_kW": Q / 1e3, "T_in_C": Tin,
                         "T_j_C": T_j, "T_w_C": T_w, "T_f_C": T_f,
                         "q_ext_kW": q_ext / 1e3, "q_rej_kW": q_rej / 1e3,
                         "balance_residual_frac": res})
    return pd.DataFrame(rows)


def supply_sweep_reduction(p):
    """Reproduce the [Gheni26] supply-sweep anchor; return (reduction, DataFrame)."""
    g = p.gheni
    T_wb = float(g["T_wb_calib_C"])
    T_in = np.linspace(g["T_supply_lo_C"], g["T_supply_hi_C"], 33)
    P_pump = float(power.pump_power(p, p.m_dot_nom))
    P_chiller = np.asarray(power.chiller_power(p, p.Q_IT_nom, T_in, T_wb))
    P_cool = P_pump + P_chiller
    reduction = (P_cool[0] - P_cool[-1]) / P_cool[0]
    df = pd.DataFrame({"T_supply_C": T_in, "P_cool_kW": P_cool / 1e3,
                       "P_cool_rel_to_17C": P_cool / P_cool[0]})
    return reduction, df


# ------------------------------------------------------------------------- main

def main():
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()

    steps = ("QIT+10%", "Tin-2K", "qrej+15%")
    results = {}
    tau_rows, closure_rows, frozen_rows = [], [], []

    for n_states in (2, 3):
        horizon = 3600.0 if n_states == 2 else 4.0 * 3600.0
        for kind in steps:
            info = run_step(p, n_states, kind, horizon)
            results[(n_states, kind)] = info
            closure_rows.append({"model": f"{n_states}-state", "step": kind,
                                 "energy_closure_frac": info["closure"]})
            # frozen-COP error
            rel = frozen_cop_error(p, info)
            frozen_rows.append({
                "model": f"{n_states}-state", "step": kind,
                "frozen_cop_max_rel_err": float(np.max(np.abs(rel))),
                "frozen_cop_mean_rel_err": float(np.mean(rel)),
                "frozen_cop_signed_max_rel_err": float(rel[np.argmax(np.abs(rel))]),
            })
            # time constants (state-count property; record once per model on the
            # heat-load step, matching phase0 convention)
            if kind == "QIT+10%":
                taus = info["taus_s"] / 60.0
                row = {"model": f"{n_states}-state",
                       "tau_junction_min": taus[0], "tau_loop_min": taus[1]}
                if n_states == 3:
                    row["tau_facility_min"] = taus[2]
                tau_rows.append(row)

    taus_df = pd.DataFrame(tau_rows)
    closure_df = pd.DataFrame(closure_rows)
    frozen_df = pd.DataFrame(frozen_rows)

    # steady-state validation
    ss_df = steady_state_grid(p)
    ss_max_residual = float(ss_df["balance_residual_frac"].max())
    reduction, sweep_df = supply_sweep_reduction(p)

    # cross-check the supply-sweep anchor against the frozen phase0 baseline
    phase0_reduction = None
    p0_path = PHASE0 / "supply_sweep.csv"
    if p0_path.exists():
        p0 = pd.read_csv(p0_path)
        phase0_reduction = float(1.0 - p0["P_cool_rel_to_17C"].iloc[-1])

    # ---- write CSVs ----
    taus_df.to_csv(OUT / "transient_time_constants.csv", index=False)
    closure_df.to_csv(OUT / "transient_energy_closure.csv", index=False)
    frozen_df.to_csv(OUT / "frozen_cop_error.csv", index=False)
    ss_df.to_csv(OUT / "steady_state_grid.csv", index=False)
    sweep_df.to_csv(OUT / "supply_sweep_reproduction.csv", index=False)

    # summary table
    summary = pd.DataFrame([{
        "metric": "supply_sweep_reduction_pct", "value": reduction * 100.0},
        {"metric": "gheni_anchor_pct", "value": GHENI_TARGET * 100.0},
        {"metric": "phase0_supply_sweep_reduction_pct",
         "value": None if phase0_reduction is None else phase0_reduction * 100.0},
        {"metric": "steady_state_max_balance_residual_frac", "value": ss_max_residual},
        {"metric": "transient_max_energy_closure_frac",
         "value": float(closure_df["energy_closure_frac"].max())},
        {"metric": "frozen_cop_max_rel_err_pct_3state",
         "value": float(frozen_df.loc[frozen_df["model"] == "3-state",
                                      "frozen_cop_max_rel_err"].max()) * 100.0},
        {"metric": "frozen_cop_mean_rel_err_pct_3state",
         "value": float(frozen_df.loc[frozen_df["model"] == "3-state",
                                      "frozen_cop_mean_rel_err"].mean()) * 100.0},
    ])
    summary.to_csv(OUT / "validation_summary.csv", index=False)

    # ---- FIGURE ----
    state_names = {2: ["T_j", "T_w"], 3: ["T_j", "T_w", "T_f"]}
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for i, n_states in enumerate((2, 3)):
        for j, kind in enumerate(steps):
            info = results[(n_states, kind)]
            ax = axes[i, j]
            for k, name in enumerate(state_names[n_states]):
                ax.plot(info["t"] / 60.0, info["X"][:, k],
                        label=f"${name[0]}_{{{name[2]}}}$")
            ax.set_title(f"{n_states}-state · step {kind}")
            ax.set_ylabel("temperature [°C]")
            ax.set_xlabel("time [min]")
            ax.legend(loc="best", fontsize=8)
    # bottom row: frozen-COP relative error traces (3-state, all steps)
    for j, kind in enumerate(steps):
        info = results[(3, kind)]
        rel = frozen_cop_error(p, info) * 100.0
        ax = axes[2, j]
        ax.plot(info["t"] / 60.0, rel, color="C3")
        ax.axhline(0.0, ls=":", color="gray")
        ax.set_title(f"frozen-COP error · 3-state · {kind}")
        ax.set_ylabel("rel. power error [%]")
        ax.set_xlabel("time [min]")
    fig.suptitle("Phase 10 — dynamic thermal-model validation "
                 "(step responses + frozen-COP approximation error)", y=1.005)
    fig.tight_layout()
    savefig(fig, OUT / "model_validation")
    plt.close(fig)

    # -------------------------------------------------- acceptance assertions
    for r in tau_rows:
        assert r["tau_junction_min"] < TAU_JUNCTION_MAX_MIN, \
            f"junction lump not fast: {r}"
        assert TAU_LOOP_BAND_MIN[0] <= r["tau_loop_min"] <= TAU_LOOP_BAND_MIN[1], \
            f"loop tau out of band: {r}"
        if "tau_facility_min" in r:
            assert TAU_FACILITY_BAND_MIN[0] <= r["tau_facility_min"] <= TAU_FACILITY_BAND_MIN[1], \
                f"facility tau out of band: {r}"
        assert r["tau_junction_min"] < 0.2 * r["tau_loop_min"], \
            f"junction not fast vs loop: {r}"

    assert (closure_df["energy_closure_frac"] < ENERGY_CLOSURE_MAX).all(), \
        f"transient energy closure worse than {ENERGY_CLOSURE_MAX}"
    assert ss_max_residual < SS_CLOSURE_MAX, \
        f"steady-state balance residual {ss_max_residual:.2e} >= {SS_CLOSURE_MAX}"
    assert abs(reduction - GHENI_TARGET) <= GHENI_TOL, \
        f"supply-sweep reduction {reduction:.1%} not within {GHENI_TOL:.0%} of anchor"
    if phase0_reduction is not None:
        assert abs(reduction - phase0_reduction) < 1e-6, \
            f"reduction {reduction:.4%} inconsistent with phase0 {phase0_reduction:.4%}"

    # frozen-COP claim: surrogate should be conservative (over-estimate) for the
    # cooling-power / supply-drop steps that lower the instantaneous supply temp,
    # i.e. signed error >= 0 for those. Report; do not hard-fail on the QIT step
    # (which raises supply temp and thus makes the frozen surrogate optimistic).

    write_manifest(OUT / "provenance_model_validation.json", seed=SEED,
                   extra={"experiment": "phase10_model_validation",
                          "supply_sweep_reduction": float(reduction),
                          "gheni_anchor": GHENI_TARGET,
                          "steady_state_max_balance_residual_frac": ss_max_residual,
                          "transient_max_energy_closure_frac":
                              float(closure_df["energy_closure_frac"].max())})

    # -------------------------------------------------------------- report
    print("=== Phase 10: dynamic thermal-model validation ===\n")
    print("1) TRANSIENT — time constants [min]:")
    print(taus_df.to_string(index=False))
    print("\n   transient energy closure (fraction of E_in):")
    print(closure_df.to_string(index=False))
    print("\n2) STEADY STATE:")
    print(f"   grid (Q_IT x T_in) max energy-balance residual = {ss_max_residual:.3e} "
          f"(target < {SS_CLOSURE_MAX:.0e})")
    print(f"   supply-sweep reduction = {reduction:.2%}  "
          f"(anchor {GHENI_TARGET:.1%}, phase0 "
          f"{phase0_reduction:.2%})" if phase0_reduction is not None
          else f"   supply-sweep reduction = {reduction:.2%}")
    print("\n3) FROZEN-COP approximation error:")
    print(frozen_df.to_string(index=False))
    print("\n4) summary:")
    print(summary.to_string(index=False))
    print("\nall Phase-10 validation assertions passed.")


if __name__ == "__main__":
    main()
