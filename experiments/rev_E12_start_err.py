"""Revision r1, E1/E2 start-error ledger (registered in results/revision_r1/E1|E2/JUDGMENT.md).

    python experiments/rev_E12_start_err.py <worktree>      # same environment as the replay

Runs the replay script of <worktree> (experiments/phase6_F2_table.py at the commit of the
runs of record) unchanged, with one hook: every call of `run_day` for ENCORE (B4) appends,
for each activated committed hour, the start error max|x0 - x_ready| that the day runner
already computes (`start_err_hourly`) and whether the carried-state re-certification failed
(`infeasible_hours`). The replay's own outputs are written to <worktree>/results/phase6/ as
usual; the ledger goes beside them as

    start_err<seed-set tag>_<config>.csv   (week, date, seed, hour, start_err_K, warm_start)
    safety_episodes<seed-set tag>_<config>.csv   (one row per ENCORE safety episode:
        start hour, called and committed, start premise, in the safety set, excursion)

A start inside the e0 ball (start_err_K <= 1.25 K) meets the Mode A premise of Theorem 2;
a start whose re-certification failed runs the day-ahead plan from the ready state with
feedback, which is the Mode A policy.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    wt = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(wt / "src"))
    sys.path.insert(0, str(wt / "experiments"))
    import phase6_F2_table as m

    rows, episodes = [], []
    original = m.run_day

    def hooked(*args, **kwargs):
        run = original(*args, **kwargs)
        caller = sys._getframe(1).f_locals
        if caller.get("name") == "B4":
            failed_recert = set(run.get("infeasible_hours", []))
            errs = dict(run.get("start_err_hourly", []))
            ident = {"config": caller.get("label"), "week": caller.get("week"),
                     "date": caller.get("DATE"), "seed": caller.get("seed")}
            for h, err in errs.items():
                rows.append({**ident, "hour": int(h), "start_err_K": float(err),
                             "warm_start": int(h) in failed_recert})
            # Each safety episode of ENCORE, with what Theorem 2's safety clause
            # reads: the start hour, whether that hour was committed and called,
            # the start premise and whether the hour's disturbance lay in the
            # bounded safety set. The replay attributes episodes the same way.
            tv = run["T_viol_hourly"]
            boxes = caller.get("b4_boxes_safe")
            w_day, dew_res, p = caller.get("w_day"), caller.get("dew_res"), caller.get("p")
            for h in range(24):
                if tv[h] > 1e-6 and (h == 0 or tv[h - 1] <= 1e-6):
                    bs = boxes[h]
                    bounded = bool(np.isfinite([bs.w_Q_hi, bs.E_hi, bs.w_D_hi]).all())
                    in_safe = bounded and bool(bs.contains(
                        *m.hourly_record(w_day[h], dew_res[h], p.dt_ctrl)))
                    k = next((j for j in range(1, 25 - h) if h + j > 23 or tv[h + j] <= 1e-6), 1)
                    episodes.append({**ident, "hour": h, "called_committed": h in errs,
                                     "warm_start": h in failed_recert,
                                     "start_err_K": errs.get(h, np.nan),
                                     "in_safe_set": in_safe,
                                     "max_excursion_K": float(max(tv[h:h + k]))})
        return run

    m.run_day = hooked
    m.main()

    tag = os.environ.get("ENCORE_SEED_SET", "").strip().replace(":", "-")
    year = os.environ.get("ENCORE_MARKET_YEAR", "").strip()
    sfx = f"_yr{year}{'_sd' + tag if tag else ''}"
    df = pd.DataFrame(rows)
    ep = pd.DataFrame(episodes, columns=["config", "week", "date", "seed", "hour",
                                         "called_committed", "warm_start", "start_err_K",
                                         "in_safe_set", "max_excursion_K"])
    for cfg, part in df.groupby("config"):
        out = m.OUT / f"start_err{sfx}_{cfg}.csv"
        part.drop(columns="config").to_csv(out, index=False)
        ep[ep["config"] == cfg].drop(columns="config").to_csv(
            m.OUT / f"safety_episodes{sfx}_{cfg}.csv", index=False)
        print(f"start-error ledger: {out} ({len(part)} rows; "
              f"{int((ep['config'] == cfg).sum())} safety episodes)")


if __name__ == "__main__":
    main()
