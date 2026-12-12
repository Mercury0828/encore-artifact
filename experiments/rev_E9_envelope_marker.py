"""Revision E9 (R1.2b) — the Seren 2023 hall on Fig. 6(a), envelope level.

Pre-registration item 9 (results/revision_r1/E9/JUDGMENT.md): with the same
functions `experiments/phase6_F1_context.py` uses to place the PAI trace on
Fig. 6(a), compute for the AcmeTrace Seren 2023 hall (hour-of-day climatology
forecast) its volatility position kappa (q95 of the hourly-max residual as a
fraction of Borg cell-a) and its certified 30-minute offer at the panel's hour
and dew point. The two PAI markers of the submitted figure are recomputed beside
it; they must equal the submitted figure's values.

Output: results/revision_r1/E9/fig6a_marker{SUFFIX}.csv + provenance.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import pandas as pd  # noqa: E402

import phase6_F1_context as f1  # noqa: E402
from encore.data.residuals import RealRecordPool  # noqa: E402
from encore.plant.params import load_params  # noqa: E402
from encore.tighten.tube import lqr_gain  # noqa: E402
from encore.utils.provenance import write_manifest  # noqa: E402

OUT = REPO / "results" / "revision_r1" / "E9"
T_DEW_A = 12.0          # the panel's dew point, as in phase6_F1_context.main


def main():
    p = load_params()
    K = lqr_gain(p, f1.N_STATES, r_u=1.0 / (300e3) ** 2)
    rows = []
    for label, src in (("PAI 2020, climatology (submitted marker)", "alibaba_clim_matched"),
                       ("PAI 2020, job-aware (submitted marker)", "alibaba_jobaware"),
                       ("PAI 2020, climatology, full trace (E9 control)", "alibaba"),
                       ("Seren 2023, climatology (E9)", "acme_seren")):
        kp = f1.trace_volatility_kappa(p, src)
        cb_d, cb_s = f1.boxes_for(p, src)
        row = {"trace": label, "source": src, "kappa_x_borg": kp}
        # Hour 14 is the submitted figure's hour (f1.HOD); the pre-registration
        # (item 9) names 15:00, so both start hours are reported, labelled.
        for hod in (f1.HOD, 15):
            b = cb_d.box(RealRecordPool.hour_features(hod))
            bs = cb_s.box(RealRecordPool.hour_features(hod))
            row[f"Ft30_kW_hour{hod:02d}_dew12"] = f1.F_of(p, T_DEW_A, b, K, 30.0, bs) / 1e3
        rows.append(row)
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"fig6a_marker{f1.SUFFIX}.csv", index=False)
    write_manifest(OUT / f"provenance_fig6a_marker{f1.SUFFIX}.json", seed=f1.SEED, extra={
        "experiment": "rev_E9_envelope_marker (revision E9, item 9)",
        "hours": [f1.HOD, 15], "dew_C": T_DEW_A, "d_min": 30.0,
        "method": "phase6_F1_context.trace_volatility_kappa / boxes_for / F_of"})
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
