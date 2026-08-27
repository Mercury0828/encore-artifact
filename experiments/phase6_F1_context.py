"""Phase 6 — F1, the headline figure (final form, D-049/D-050).

Panel (a) — the certification wall: certified S2 offer vs workload-volatility scale
(Borg cell-a residuals scaled by kappa — the volatile mixed-batch reference), with the
REAL dedicated-ML-hall trace (Alibaba PAI 2020) marked at its empirical volatility.
All curves use the honest chain: held-out fit, causal forecast, conformal W(c) with
face allocation, real-NWP dew residuals, tube margins incl. the e0 ball — and the
3-state S2 product the gate approved.

Panel (b) — the weather coupling: certified offer vs the REAL day-ahead dew forecast
on the Alibaba trace, conditional vs context-free, with the deterministic ceiling.

Outputs: F1_context.{pdf,png}, F1_kappa.csv, F1_dew.csv, provenance.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from encore.control.fallback import certified_max_q
from encore.data.residuals import RealRecordPool
from encore.envelope.geometry import max_q
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.market.offering import envelope_for, ready_state_for
from encore.plant.params import load_params
import phase5_weeks as p5
from encore.tighten.provider import make_calibrators
from encore.tighten.quantile_boxes import Box, ConditionalBoxes  # noqa: F401
from encore.tighten.tube import build_tube, lqr_gain
from encore.utils.plotting import savefig, use_style
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase6"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610
HOD = 14
N_STATES = 3
EPS = 0.3                  # DELIVERY eps design point (D-051/D-052)
EPS_SAFE = 0.05            # SAFETY eps (D-052)
KAPPA_GRID = [0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 1.0]
T_DEW_GRID = np.arange(8.0, 27.0, 2.0)


def boxes_for(p, source, kappa=1.0):
    """(delivery, safety) calibrated boxes at the D-052 design epsilons.

    The construction follows ENCORE_CALIB, so this figure is measured under the
    same calibration as the replay. An adaptive provider is queried before it has
    seen any operating day, which is the level the operator starts from, and both
    forecast arms are queried the same way.
    """
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", scale=kappa, source=source)
    feats, recs = pool.features_records()
    return make_calibrators(feats, recs, eps_del=EPS, eps_safe=EPS_SAFE,
                            kind=p5.CALIB, k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                            gamma_sel=p5.GAMMA_SEL)


def F_of(p, T_dew, box: Box | None, K, d_min=30.0, box_safe: Box | None = None) -> float:
    """Nested-box certified offer (D-052): box_safe drives safety rows + floor,
    box (delivery set) drives delivery rows."""
    spec = EnvelopeSpec(n_states=N_STATES, T_dew=float(T_dew), d_min=d_min)
    if box is None:
        return max(max_q(build_lifted(p, spec),
                         ready_state_for(p, float(T_dew), N_STATES)), 0.0)
    bs = box_safe or box
    x = ready_state_for(p, float(T_dew) + bs.w_D, N_STATES)
    # Through the offering's own constructor, so the tube carries every face the
    # boxes carry. Naming the faces here is how the downward pair went missing.
    q, _ = envelope_for(p, spec, x, "certified", box=box, K=K, box_safe=bs)
    return max(float(q), 0.0)


def trace_volatility_kappa(p, source: str) -> float:
    """Hall volatility as a fraction of Borg cell-a, measured on the certification-
    binding statistic (q95 of the hourly-max residual)."""
    q = {}
    for src in ("borg", source):
        pool = RealRecordPool(p.Q_IT_nom, seed=0, role="all", source=src)
        hmax = pool.heat["vectors"].max(axis=1)
        q[src] = float(np.quantile(hmax, 0.95))
    return q[source] / q["borg"]


def main():
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_params()
    K = lqr_gain(p, N_STATES, r_u=1.0 / (300e3) ** 2)   # D-051 design gain
    T_DEW_A = 12.0

    # ---- panel (a): wall vs kappa on Borg residuals; the REAL PAI trace marked at
    # BOTH forecast information levels (climatology vs job-aware, D-051) ----
    rows_a = []
    for kp in KAPPA_GRID:
        cb_d, cb_s = boxes_for(p, "borg", kappa=kp)
        b = cb_d.box(RealRecordPool.hour_features(HOD))
        bs = cb_s.box(RealRecordPool.hour_features(HOD))
        rows_a.append({"kappa": kp,
                       "F_kW": F_of(p, T_DEW_A, None, K) / 1e3,
                       "Ft30_kW": F_of(p, T_DEW_A, b, K, 30.0, bs) / 1e3,
                       "Ft15_kW": F_of(p, T_DEW_A, b, K, 15.0, bs) / 1e3})
        print(f"kappa {kp}: Ft30 {rows_a[-1]['Ft30_kW']:.1f} kW")
    dfa = pd.DataFrame(rows_a)
    dfa.to_csv(OUT / f"F1_kappa{SUFFIX}.csv", index=False)
    for col in ("Ft30_kW", "Ft15_kW"):
        assert (np.diff(dfa[col]) <= 1e-6).all(), f"{col} not non-increasing in kappa"

    marks = {}
    # The climatology arm is evaluated on exactly the hours the job-aware
    # forecast covers. Comparing against the raw trace instead would change the
    # day span along with the forecast, because the job-aware forecast needs a
    # day of running-job history before it can issue.
    for label, src in (("climatology", "alibaba_clim_matched"),
                       ("job-aware", "alibaba_jobaware")):
        kp_m = trace_volatility_kappa(p, src)
        cb_d, cb_s = boxes_for(p, src)
        b_m = cb_d.box(RealRecordPool.hour_features(HOD))
        bs_m = cb_s.box(RealRecordPool.hour_features(HOD))
        marks[label] = (kp_m, F_of(p, T_DEW_A, b_m, K, 30.0, bs_m) / 1e3)
        print(f"PAI ({label} forecast): kappa = {kp_m:.2f}, Ft30 = {marks[label][1]:.1f} kW")
    cb_ali, cb_ali_s = boxes_for(p, "alibaba_jobaware")
    b_ali = cb_ali.box(RealRecordPool.hour_features(HOD))
    b_ali_s = cb_ali_s.box(RealRecordPool.hour_features(HOD))

    # ---- what the day-ahead job information is worth, summed over the day ----
    # A single hour is one draw of the hour-of-day stratification. The reported
    # gain is over the whole day, so it is computed over the whole day here
    # rather than inferred from one hour.
    prov = {lbl: boxes_for(p, src)
            for lbl, src in (("climatology", "alibaba_clim_matched"),
                             ("job-aware", "alibaba_jobaware"))}
    rows_g = []
    for td in T_DEW_GRID:
        day = {}
        for lbl, (cd, cs) in prov.items():
            day[lbl] = sum(
                F_of(p, td, cd.box(RealRecordPool.hour_features(h)), K, 30.0,
                     cs.box(RealRecordPool.hour_features(h))) / 1e3
                for h in range(24))
        base = day["climatology"]
        rows_g.append({"T_dew": td,
                       "day_kW_climatology": base,
                       "day_kW_jobaware": day["job-aware"],
                       "gain_kW": day["job-aware"] - base,
                       "gain_pct": (100.0 * (day["job-aware"] - base) / base
                                    if base > 1e-9 else float("nan"))})
    dfg = pd.DataFrame(rows_g)
    dfg.to_csv(OUT / f"F1_jobaware_gain{SUFFIX}.csv", index=False)
    print("\n day-summed certified depth by forecast")
    print(dfg.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---- panel (b): dew coupling on the PAI trace (job-aware forecast) ----
    sample = [cb_ali.box(RealRecordPool.hour_features(h)) for h in range(24)]
    sample_s = [cb_ali_s.box(RealRecordPool.hour_features(h)) for h in range(24)]
    def _pool(bs):
        """The pooled comparator, on every face rather than the upward ones."""
        return Box(w_Q_hi=max(b.w_Q_hi for b in bs), E_hi=max(b.E_hi for b in bs),
                   w_D_hi=max(b.w_D_hi for b in bs),
                   w_Q_lo=max(b.w_Q_lo for b in bs),
                   E_lo=max(b.E_lo for b in bs))

    uni, uni_s = _pool(sample), _pool(sample_s)
    rows_b = []
    for td in T_DEW_GRID:
        rows_b.append({"T_dew": td,
                       "F_kW": F_of(p, td, None, K) / 1e3,
                       "Ft30_kW": F_of(p, td, b_ali, K, 30.0, b_ali_s) / 1e3,
                       "Ft15_kW": F_of(p, td, b_ali, K, 15.0, b_ali_s) / 1e3,
                       "Ft30_uniform_kW": F_of(p, td, uni, K, 30.0, uni_s) / 1e3})
    dfb = pd.DataFrame(rows_b)
    dfb.to_csv(OUT / f"F1_dew{SUFFIX}.csv", index=False)
    for col in dfb.columns[1:]:
        assert (np.diff(dfb[col]) <= 1e-6).all(), f"{col} not monotone in T_dew"
    assert (dfb["F_kW"] >= dfb["Ft30_kW"] - 1e-9).all()
    assert (dfb["Ft30_kW"] >= dfb["Ft30_uniform_kW"] - 1e-9).all()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.1))
    ax1.plot(dfa.kappa, dfa.F_kW, color="0.55", lw=2.0, label="F — no uncertainty")
    ax1.plot(dfa.kappa, dfa.Ft15_kW, color="C2", lw=2.0, marker="v", ms=4,
             label="F̃ certified, d = 15 min")
    ax1.plot(dfa.kappa, dfa.Ft30_kW, color="C0", lw=2.2, marker="o", ms=4,
             label="F̃ certified, d = 30 min")
    kc, Fc = marks["climatology"]
    kj, Fj = marks["job-aware"]
    ax1.plot([kc], [max(Fc, 0.5)], marker="X", ms=11, color="C3", ls="none",
             label=f"PAI hall, climatology DA forecast ({Fc:.0f} kW)")
    ax1.plot([kj], [Fj], marker="*", ms=15, color="C1", ls="none",
             label=f"PAI hall, job-aware DA forecast ({Fj:.0f} kW)")
    ax1.annotate("", xy=(kj, Fj), xytext=(kc, max(Fc, 0.5)),
                 arrowprops=dict(arrowstyle="->", color="C1", lw=1.4, ls="--"))
    ax1.annotate("value of day-ahead\njob information", fontsize=8, color="C1",
                 xy=((kc + kj) / 2 + 0.03, Fj / 2))
    ax1.axvline(1.0, color="C3", lw=1, ls=":")
    ax1.annotate("Borg-2019 cell-a\n(mixed batch)", xy=(0.97, 0.65), fontsize=7.5,
                 ha="right", color="C3", xycoords=("data", "axes fraction"))
    ax1.set_xlabel("residual workload volatility κ (× Borg-2019)")
    ax1.set_ylabel("max certifiable offer [kW per MW IT]")
    ax1.set_title(f"(a) the certification wall (dry day, T_dew = {T_DEW_A:.0f} °C, "
                  f"ε = {EPS})")
    ax1.legend(fontsize=7.5)

    ax2.plot(dfb.T_dew, dfb.F_kW, color="0.55", lw=2.0, label="F — no uncertainty")
    ax2.plot(dfb.T_dew, dfb.Ft15_kW, color="C2", lw=2.0, marker="v", ms=4,
             label="F̃ conditional, d = 15")
    ax2.plot(dfb.T_dew, dfb.Ft30_kW, color="C0", lw=2.2, marker="o", ms=4,
             label="F̃ conditional, d = 30")
    ax2.plot(dfb.T_dew, dfb.Ft30_uniform_kW, color="C3", lw=2.0,
             label="F̃ context-free, d = 30")
    ax2.set_xlabel("day-ahead NWP dew-point forecast $T_{dew}$ [°C]")
    ax2.set_title("(b) weather coupling (PAI-workload hall)")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    savefig(fig, OUT / f"F1_context{SUFFIX}")
    plt.close(fig)

    write_manifest(OUT / f"provenance_F1{SUFFIX}.json", seed=SEED,
                   extra={"experiment": "phase6_F1_context", "hod": HOD,
                          "n_states": N_STATES, "eps": EPS,
                          "calibration": p5.CALIB, "n_blocks": p5.N_BLOCKS,
                          "pai_marks": {k: list(v) for k, v in marks.items()}})
    print("\nF1 complete; monotonicity + ordering assertions passed.")


if __name__ == "__main__":
    main()
