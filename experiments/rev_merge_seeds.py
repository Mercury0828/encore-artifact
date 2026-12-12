"""Merge a replay that was split into seed sets (ENCORE_SEED_SET) back into the
files the unsplit run writes (revision r1, after the Windows-update reboot of
2026-12-11 02:30 killed the overnight runs).

    python experiments/rev_merge_seeds.py <results/phase6 dir> <base suffix> <chunk tag> [<chunk tag> ...]

e.g. ... results/phase6 _jobaware_eps03_aci_sel_yr _sd0-5 _sd5-10 _sd10-15 _sd15-20

Each seed of the replay is its own facility (own calibrators, random stream and
workload draws), so the per-day-seed rows of a split run are the rows of the
unsplit run. This script concatenates metrics, obligations and hourly offers in
the unsplit run's order (date as the chunks list it, then seed, then the chunk's
own row order), and recomputes the per-week table and the certificate summary
with the code of phase6_F2_table.py (copied below; the static fields of the
certificate summary come from the first chunk; the adaptive-calibration
diagnostics are kept per seed set). Check before use (2026-12-11 07:52, one week,
4 seeds, split 0-2 + 2-4 against unsplit): same rows in the same order, every
numeric cell equal to within 5.7e-14 (floating-point order of operations across
seeds), no discrete outcome different (results/revision_r1/merge_check.txt).
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from encore.utils.stats import clopper_pearson, cluster_bootstrap_ci  # noqa: E402


def ordered(frames, date_order, extra):
    df = pd.concat(frames, ignore_index=True)
    if not len(df):
        return df
    pos = {d: i for i, d in enumerate(date_order)}
    df["_d"] = df["date"].map(pos)
    df["_r"] = range(len(df))                    # chunk order within (date, seed)
    df = df.sort_values(["_d", "seed"] + extra + ["_r"], kind="mergesort")
    return df.drop(columns=["_d", "_r"]).reset_index(drop=True)


def main():
    d = Path(sys.argv[1])
    base, chunks = sys.argv[2], sys.argv[3:]
    met = [pd.read_csv(d / f"metrics_20seed{base}{c}.csv") for c in chunks]
    date_order = list(dict.fromkeys(met[0]["date"]))
    df = ordered(met, date_order, [])
    df.to_csv(d / f"metrics_20seed{base}.csv", index=False)

    offs = [d / f"offers_hourly{base}{c}.csv" for c in chunks]
    if all(f.exists() for f in offs):
        ordered([pd.read_csv(f) for f in offs], date_order, ["hour"]).to_csv(
            d / f"offers_hourly{base}.csv", index=False)

    obf = [d / f"obligations{base}{c}.csv" for c in chunks]
    obs = [pd.read_csv(f) for f in obf if f.stat().st_size > 8]
    obl = ordered(obs, date_order, ["hour"]) if obs else pd.DataFrame()
    if len(obl):
        obl.to_csv(d / f"obligations{base}.csv", index=False)
    else:
        (d / f"obligations{base}.csv").write_text(
            (d / f"obligations{base}{chunks[0]}.csv").read_text(encoding="utf-8"),
            encoding="utf-8")

    # ---- per-week table: as in phase6_F2_table.run_source ----
    tab = df.groupby(["week", "controller"]).agg(
        mv_mean=("market_value_usd", "mean"), mv_std=("market_value_usd", "std"),
        sum_q_kW=("sum_q_kW", "mean"),
        delivery_ratio=("delivery_ratio", "mean"),
        penalty_usd=("penalty_usd", "mean"),
        rebound_usd=("rebound_energy_usd", "mean"),
        viol_days=("T_viol_K", lambda s: int((s > 1e-6).sum())),
        viol_max_K=("T_viol_K", "max"),
        clip_events=("clip_events", "mean"),
        switches=("mpc_switches", "mean"),
        infeas=("infeasible_starts", "mean"),
    ).reset_index()
    tab.to_csv(d / f"main_table{base}.csv", index=False)

    # ---- certificate summary: as in phase6_F2_table.run_source ----
    cert0 = json.loads((d / f"certificate_validity{base}{chunks[0]}.json").read_text(encoding="utf-8"))
    b4 = df[df.controller == "B4"]
    n_obl = int(b4["n_obligations"].sum())
    n_warm = int(b4["n_warm_starts"].sum())
    n_fail = int(b4["n_delivery_failures"].sum())
    n_fail_warm = int(b4["n_fail_warm_start"].sum())
    n_fail_out = int(b4["n_fail_out_of_box"].sum())
    n_fail_clean = int(b4["n_fail_clean_in_box"].sum())
    n_cold = max(n_obl - n_warm, 1)
    cold_fail = n_fail - n_fail_warm
    ci_lo, ci_hi = clopper_pearson(cold_fail, n_cold)
    cold = obl[~obl["warm_start"].astype(bool)] if len(obl) else obl
    if len(cold):
        cl_lo, cl_hi = cluster_bootstrap_ci(cold["failed"].to_numpy(dtype=float),
                                            cold["trace_day"].to_numpy())
        n_clusters = int(cold["trace_day"].nunique())
    else:
        cl_lo, cl_hi, n_clusters = 0.0, 1.0, 0
    cap_hours = (int(b4["cap_binding_hours"].sum()) if "cap_binding_hours" in b4 else None)
    cert = {"eps": cert0["eps"], "n_obligations": n_obl, "n_warm_starts": n_warm,
            "cap_binding_hours": cap_hours,
            "n_failures_total": n_fail,
            "failures_by_cause": {"warm_start": n_fail_warm,
                                  "out_of_box": n_fail_out,
                                  "clean_in_box": n_fail_clean},
            "cold_start_failure_rate": float(cold_fail / n_cold),
            "cold_start_ci95": [ci_lo, ci_hi],
            "cold_start_ci95_by_trace_day": [cl_lo, cl_hi],
            "n_trace_days": n_clusters,
            "overall_failure_rate": float(n_fail / max(n_obl, 1)),
            "safety": {
                "episodes_total": int(b4["n_safety_episodes"].sum()),
                "episodes_in_safe_box": int(b4["n_safety_episodes_in_safe_box"].sum()),
                "episode_max_K": float(b4["safety_episode_max_K"].max()),
                "eps_safe": cert0["safety"]["eps_safe"],
                "day_seeds": int(len(b4)),
                "note": cert0["safety"]["note"]},
            "method": cert0["method"],
            "source": cert0["source"], "scale": cert0["scale"],
            "label": cert0["label"], "n_states": cert0["n_states"]}
    for k in ("skipped_dates", "skipped_reason", "skipped_intervals_dam_ecrs_rtm15",
              "call_calendar"):
        if k in cert0:
            cert[k] = cert0[k]
    cert["merged_from_seed_sets"] = list(chunks)
    # The adaptive-calibration diagnostics are per-seed calibrator states pooled by
    # the unsplit run; they are kept per seed set here rather than re-pooled.
    for k in ("offset", "level"):
        per = {}
        for c in chunks:
            cj = json.loads((d / f"certificate_validity{base}{c}.json").read_text(encoding="utf-8"))
            if k in cj:
                per[c] = cj[k]
        if per:
            cert[f"{k}_by_seed_set"] = per
    (d / f"certificate_validity{base}.json").write_text(json.dumps(cert, indent=2),
                                                        encoding="utf-8")
    print(f"merged {len(chunks)} seed sets -> {base}: {len(df)} rows, "
          f"{df.seed.nunique()} seeds, {df.date.nunique()} dates")


if __name__ == "__main__":
    main()
