"""Revision r1, E1/E2: classify the full-year obligations by start premise (JUDGMENT amendment).

    python experiments/rev_E12_modeA.py <worktree>

Reads, from <worktree>/results/phase6/, the seed-set obligations ledgers and start-error
ledgers written by experiments/rev_E12_start_err.py, and checks the two registered
conditions: (1) the re-run's obligations equal the ledger of record in
results/revision_r1/E1|E2/ row for row; (2) every obligation has exactly one start-error
record. It then counts, per year and quarter, the in-set shortfalls (in_box and failed)
by start premise:

  mode_b       the carried-state re-certification succeeded (not a displaced start)
  mode_a       it failed, and the start lay inside the e0 ball (start_err <= 1.25 K)
  neither      it failed, and the start lay outside the ball

and the ENCORE safety episodes by the same premises and by membership of the
bounded safety set (clause (i)). Writes results/revision_r1/E1|E2/e12_modeA.csv
and the merged start-error and safety-episode ledgers beside the ledger of record.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E0_BALL = 1.25
CASES = (("E1", "_yr"), ("E2", "_yr2025"))
STEM = "_jobaware_eps03_aci_sel"
KEY = ["date", "seed", "hour"]


def main() -> None:
    wt = Path(sys.argv[1]).resolve() / "results" / "phase6"
    for exp, tag in CASES:
        year = "" if tag == "_yr" else "2025"
        ref = pd.read_csv(REPO / "results" / "revision_r1" / exp / f"obligations{STEM}{tag}.csv")
        obl = pd.concat([pd.read_csv(f) for f in
                         sorted(wt.glob(f"obligations{STEM}{tag}_sd*.csv"))], ignore_index=True)
        se = pd.concat([pd.read_csv(f) for f in
                        sorted(wt.glob(f"start_err_yr{year}_sd*_jobaware_eps03.csv"))],
                       ignore_index=True)
        # (1) reproduction: every column of the ledger of record, row for row
        a = ref.sort_values(KEY).reset_index(drop=True)
        b = obl[ref.columns].sort_values(KEY).reset_index(drop=True)
        same_shape = a.shape == b.shape
        diffs = {}
        if same_shape:
            for c in ref.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
                    d = float(np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) if len(a) else 0.0
                    if d > 1e-9:
                        diffs[c] = d
                elif not (a[c].astype(str) == b[c].astype(str)).all():
                    diffs[c] = "differs"
        # (2) one start-error record per obligation
        m = ref.merge(se, on=KEY, how="left", suffixes=("", "_se"), indicator=True)
        missing = int((m["_merge"] != "both").sum())
        dup = int(se.duplicated(KEY).sum())
        warm_agree = bool((m["warm_start"] == m["warm_start_se"]).all()) if not missing else False
        m["in_ball"] = m["start_err_K"] <= E0_BALL
        m["premise"] = np.where(~m["warm_start"], "mode_b",
                                np.where(m["in_ball"], "mode_a", "neither"))
        m["quarter"] = pd.to_datetime(m["date"]).dt.quarter
        rows = []
        for q, part in [("year", m)] + [(f"Q{k}", g) for k, g in m.groupby("quarter")]:
            ins = part[part["in_box"].astype(bool)]
            row = {"period": q, "obligations": len(part), "in_set": len(ins)}
            for prem in ("mode_b", "mode_a", "neither"):
                row[f"{prem}_calls"] = int((part["premise"] == prem).sum())
                row[f"{prem}_in_set"] = int((ins["premise"] == prem).sum())
                row[f"{prem}_in_set_failed"] = int(((ins["premise"] == prem)
                                                    & ins["failed"].astype(bool)).sum())
            rows.append(row)
        out = pd.DataFrame(rows)
        # Safety episodes of ENCORE by what clause (i) reads: committed and called,
        # start premise, disturbance in the bounded safety set.
        ep = pd.concat([pd.read_csv(f) for f in
                        sorted(wt.glob(f"safety_episodes_yr{year}_sd*_jobaware_eps03.csv"))],
                       ignore_index=True)
        if len(ep):
            ep["premise"] = np.where(~ep["called_committed"].astype(bool), "uncalled",
                                     np.where(~ep["warm_start"].astype(bool), "mode_b",
                                              np.where(ep["start_err_K"] <= E0_BALL,
                                                       "mode_a", "neither")))
        else:
            ep["premise"] = []
        ins = ep[ep["in_safe_set"].astype(bool)] if len(ep) else ep
        out.loc[out.period == "year", "safety_episodes"] = len(ep)
        for prem in ("mode_b", "mode_a", "neither", "uncalled"):
            out.loc[out.period == "year", f"episodes_{prem}"] = int((ep["premise"] == prem).sum())
            out.loc[out.period == "year", f"episodes_{prem}_in_safe_set"] = int((ins["premise"] == prem).sum())
        ep.to_csv(REPO / "results" / "revision_r1" / exp / f"safety_episodes{STEM}{tag}.csv",
                  index=False)
        out.insert(0, "experiment", exp)
        out["reproduces_ledger"] = same_shape and not diffs
        out["start_err_missing"] = missing
        out["start_err_duplicates"] = dup
        out["warm_flags_agree"] = warm_agree
        out.to_csv(REPO / "results" / "revision_r1" / exp / "e12_modeA.csv", index=False)
        se.sort_values(KEY).to_csv(REPO / "results" / "revision_r1" / exp /
                                   f"start_err{STEM}{tag}.csv", index=False)
        print(f"== {exp}: reproduces={same_shape and not diffs} {diffs or ''} "
              f"missing={missing} dup={dup} warm_agree={warm_agree}")
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
