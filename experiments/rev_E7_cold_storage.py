"""Revision E7 (R1.1) — certified offer with a chilled-water storage tank.

Pre-registration: results/revision_r1/E7/JUDGMENT.md. Envelope level, with the
method of the single-parameter sensitivity table (Table S5,
`experiments/paper_revision_experiments.py`): the certified 30-minute offer at
hour 14 for the dry (12 C), set-point (ENCORE_DEW_SET) and humid (22 C) dew
points, with the controller gain recomputed and the tube rebuilt for each plant.
The tank is extra thermal inventory on the facility-water loop: its capacity is
added to C_f (`plant.params.with_extra_facility_mass`).

    C_tank in {0, 15, 30, 60} MJ/K   (30 MJ/K is about 7 m3 of water)

Output: results/revision_r1/E7/tank_envelope{SUFFIX}.csv + provenance.
The closed-loop half of E7 is `ENCORE_C_TANK_MJK=30 python experiments/phase6_F2_table.py`.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import pandas as pd  # noqa: E402

import phase5_weeks as p5  # noqa: E402
from encore.control.fallback import certified_max_q  # noqa: E402
from encore.data.residuals import RealRecordPool  # noqa: E402
from encore.envelope.reachability import EnvelopeSpec  # noqa: E402
from encore.market.offering import ready_state_for  # noqa: E402
from encore.plant.params import load_params, with_extra_facility_mass  # noqa: E402
from encore.tighten.provider import make_calibrators  # noqa: E402
from encore.tighten.tube import build_tube_for, lqr_gain  # noqa: E402
from encore.utils.provenance import write_manifest  # noqa: E402

OUT = REPO / "results" / "revision_r1" / "E7"
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))
SEED = 20260610          # the calibration seed of the sensitivity table
E0_BALL = 1.25           # as in the sensitivity table
TANKS_MJ_PER_K = (0.0, 15.0, 30.0, 60.0)


def certified_offer_kW(p, K, dew: float) -> float:
    """Same computation as `Ft` in paper_revision_experiments.py (Table S5)."""
    pool = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE)
    feats, recs = pool.features_records()
    b = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                         kind=p5.CALIB, k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                         gamma_sel=p5.GAMMA_SEL)[0].box(RealRecordPool.hour_features(14))
    bs = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                          kind=p5.CALIB, k=80, k_cal=150, n_blocks=p5.N_BLOCKS,
                          gamma_sel=p5.GAMMA_SEL)[1].box(RealRecordPool.hour_features(14))
    spec = EnvelopeSpec(n_states=3, T_dew=dew, d_min=30.0)
    x = ready_state_for(p, dew + bs.w_D, 3)
    tube = build_tube_for(p, 3, 12, bs, b, K=K, e0_K=E0_BALL)
    return max(certified_max_q(p, spec, tube, x), 0) / 1e3


def main():
    base = load_params()
    K_base = lqr_gain(base, 3, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    rows = []
    for c in TANKS_MJ_PER_K:
        p = with_extra_facility_mass(base, c * 1e6) if c > 0 else base
        K = lqr_gain(p, 3, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
        rows.append({"C_tank_MJ_per_K": c, "C_f_MJ_per_K": p.C_f / 1e6,
                     "F30_dry_kW": certified_offer_kW(p, K, 12.0),
                     "F30_set_kW": certified_offer_kW(p, K, p5.T_DEW_SET),
                     "F30_humid_kW": certified_offer_kW(p, K, 22.0),
                     # Diagnostic added after the first run (JUDGMENT amendment):
                     # the same offers with the fallback gain held at the base
                     # plant's design, separating the tank from the gain retune.
                     "F30_dry_kW_baseK": certified_offer_kW(p, K_base, 12.0),
                     "F30_set_kW_baseK": certified_offer_kW(p, K_base, p5.T_DEW_SET),
                     "gain_rej_row_abs_sum_kW_per_K": float(abs(K[1]).sum() / 1e3)})
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"tank_envelope{SUFFIX}.csv", index=False)
    write_manifest(OUT / f"provenance_tank_envelope{SUFFIX}.json", seed=SEED, extra={
        "experiment": "rev_E7_cold_storage (revision E7, envelope level)",
        "tanks_MJ_per_K": list(TANKS_MJ_PER_K), "hour": 14, "d_min": 30.0,
        "e0_ball_K": E0_BALL, "method": "Table S5 single-parameter sensitivity",
        "dew_points_C": {"dry": 12.0, "set": p5.T_DEW_SET, "humid": 22.0}})
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
