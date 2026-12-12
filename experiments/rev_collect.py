"""Revision r1 — collect a finished run's files into results/revision_r1/<E#>/ and summarize.

    python experiments/rev_collect.py <E#> <worktree> [<suffix> ...]
    python experiments/rev_collect.py <E#> runs [<suffix or glob> ...]

<worktree> is a run worktree whose replay wrote results/phase6/; the word `runs`
reads results/revision_r1/runs/ instead, where experiments/run_revision.sh
(ENCORE_REVISION=1) writes. A suffix containing `*` is expanded against the
metrics files of the source directory.

Copies the phase6 outputs of each suffix (metrics, main table, obligations,
certificate summary, offers dump, manifest) from the run worktree into
results/revision_r1/<E#>/, then writes a per-participant summary
(`summary<suffix>.csv`) with one definition of every column for all experiments:

  mv            mean market value per day-seed [$ / MW-day]
  committed     mean committed depth [kW-h / day]
  delivery      delivered / required energy, pooled over obligations
  obligations   activated obligations; failures = obligations with a shortfall
  cib           failures that started inside the certified domain (clause ii)
  isb           safety episodes on in-safe-set hours with a certified start (clause i)
  viol_days     day-seeds whose hotspot exceeded the limit; viol_max_K deepest excursion

and, for year and period runs, the same columns by calendar month and quarter
with the mean day-ahead ECRS price of the replayed days, and the skipped
clock-change dates with the market intervals each held (skipped_dates<suffix>.csv:
from the certificate summary when the run recorded them, otherwise from the
run log, with the interval counts re-read from the price files).
The run-level manifest is copied as run_manifest<run suffix>__<configs>.json.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "results" / "revision_r1"
STEMS = ("metrics_20seed", "main_table", "obligations", "certificate_validity",
         "offers_hourly")


def src_dir(wt: Path) -> Path:
    """Where the replay wrote its files: a worktree's results/phase6/, or the
    revision runner's results/revision_r1/runs/ when `wt` is the word `runs`."""
    return OUT_ROOT / "runs" if str(wt) == "runs" else wt / "results" / "phase6"


def expand(wt: Path, suffixes: list[str]) -> list[str]:
    out = []
    for sfx in suffixes:
        if "*" in sfx:
            hits = sorted(f.name[len("metrics_20seed"):-len(".csv")]
                          for f in src_dir(wt).glob(f"metrics_20seed{sfx}.csv"))
            out += hits
        else:
            out.append(sfx)
    return out


def copy_outputs(exp: str, wt: Path, suffix: str) -> list[str]:
    dst = OUT_ROOT / exp
    dst.mkdir(parents=True, exist_ok=True)
    got = []
    for stem in STEMS:
        for ext in (".csv", ".json"):
            f = src_dir(wt) / f"{stem}{suffix}{ext}"
            if f.exists():
                shutil.copy2(f, dst / f.name)
                got.append(f.name)
    return got


def copy_manifest(exp: str, wt: Path, suffix: str) -> str | None:
    """Copy the run-level manifest of the run that wrote <suffix>."""
    lab = re.search(r"_(jobaware_eps0\d|pai_clim_eps03|seren_clim_eps03)", suffix)
    if not lab:
        return None
    run_sfx = suffix.replace("_" + lab.group(1), "", 1)
    f = src_dir(wt) / f"provenance_F2_table{run_sfx}.json"
    if not f.exists():
        return None
    cfgs = "+".join(c[2] for c in json.loads(f.read_text(encoding="utf-8")).get("configs", []))
    name = f"run_manifest{run_sfx}__{cfgs}.json"
    shutil.copy2(f, OUT_ROOT / exp / name)
    return name


def skipped_dates(exp: str, suffix: str, cert: dict | None) -> pd.DataFrame | None:
    """Skipped clock-change dates of a year or period run, with their intervals."""
    if cert and cert.get("skipped_dates"):
        iv = cert.get("skipped_intervals_dam_ecrs_rtm15")
        src = "certificate summary"
        if not iv:          # runs before 36774f0 record the dates only
            iv = dict(zip(cert["skipped_dates"], _intervals(cert["skipped_dates"])))
            src = "certificate summary; intervals re-read from the price files"
        return pd.DataFrame({"date": cert["skipped_dates"],
                             "reason": cert.get("skipped_reason", ""),
                             "intervals_dam_ecrs_rtm15": [iv[d] for d in cert["skipped_dates"]],
                             "source": src})
    lab = re.search(r"_(jobaware_eps0\d|pai_clim_eps03|seren_clim_eps03)", suffix)
    dates = []
    for log in sorted((OUT_ROOT / exp / "logs").glob("*.log")):
        txt = log.read_text(encoding="utf-8", errors="replace")
        if lab and f"[{lab.group(1)}]" not in txt:
            continue
        for mm in re.finditer(r"\[(\S+)\] skipped \d+ clock-change day\(s\): (.+)", txt):
            if lab and mm.group(1) == lab.group(1):
                dates += [d.strip() for d in mm.group(2).split(",")]
    if not dates:
        return None
    return pd.DataFrame({"date": dates, "reason": "clock-change day (23 or 25 market hours)",
                         "intervals_dam_ecrs_rtm15": _intervals(dates),
                         "source": "run log; intervals re-read from the price files"})


def _intervals(dates: list[str]) -> list[str]:
    """DAM hours / ECRS hours / real-time 15-minute intervals each date holds."""
    sys.path.insert(0, str(REPO / "src"))
    from encore.data.loaders import load_day_prices
    iv = []
    for d in dates:
        try:
            load_day_prices(d)
            iv.append("complete")
        except ValueError as exc:
            iv.append(str(exc).rsplit(": ", 1)[-1])
    return iv


def summarize(m: pd.DataFrame, keys=("controller",)) -> pd.DataFrame:
    g = m.groupby(list(keys), sort=False)
    out = g.agg(mv=("market_value_usd", "mean"),
                mv_std=("market_value_usd", "std"),
                committed=("sum_q_kW", "mean"),
                obligations=("n_obligations", "sum"),
                failures=("n_delivery_failures", "sum"),
                cib=("n_fail_clean_in_box", "sum"),
                isb=("n_safety_episodes_in_safe_box", "sum"),
                viol_days=("T_viol_K", lambda v: int((v > 1e-9).sum())),
                viol_max_K=("T_viol_K", "max"),
                day_seeds=("market_value_usd", "size"))
    return out.reset_index()


def ecrs_price(dates: pd.Series) -> pd.Series:
    """Mean hourly day-ahead ECRS clearing price of each replayed date."""
    frames = []
    for era in ("2023_2024", "2025_2026"):
        f = REPO / "data" / "ercot" / f"as_mcpc_{era}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    a = pd.concat(frames, ignore_index=True)
    a["date"] = pd.to_datetime(a["Delivery Date"]).dt.strftime("%Y-%m-%d")
    p = a.groupby("date")["ECRS"].mean()
    return dates.map(p)


def by_period(m: pd.DataFrame) -> pd.DataFrame:
    d = m[m.controller == "B4"].copy()
    t = pd.to_datetime(d["date"])
    d["month"] = t.dt.strftime("%Y-%m")
    d["quarter"] = t.dt.year.astype(str) + "-Q" + t.dt.quarter.astype(str)
    rows = []
    for col in ("month", "quarter"):
        s = summarize(d, keys=(col,)).rename(columns={col: "period"})
        s.insert(0, "by", col)
        pr = d.groupby(col)["date"].apply(lambda x: float(ecrs_price(x.drop_duplicates()).mean()))
        s["ecrs_mean_usd_per_MWh"] = s["period"].map(pr)
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def main():
    exp, wt = sys.argv[1], Path(sys.argv[2])
    suffixes = expand(wt, sys.argv[3:])
    report = {}
    for sfx in suffixes:
        files = copy_outputs(exp, wt, sfx)
        mfile = OUT_ROOT / exp / f"metrics_20seed{sfx}.csv"
        if not mfile.exists():
            print(f"{sfx}: no metrics file in {wt}")
            continue
        m = pd.read_csv(mfile)
        s = summarize(m)
        s["delivery_ratio_mean_of_days"] = s["controller"].map(
            m.groupby("controller")["delivery_ratio"].mean())
        ob = OUT_ROOT / exp / f"obligations{sfx}.csv"
        if ob.exists() and ob.stat().st_size > 8:   # a run with no obligation writes an empty file
            o = pd.read_csv(ob)
            dmin = 30.0
            man = OUT_ROOT / exp / f"certificate_validity{sfx}.json"
            r = (o["q_kW"] * 0 + 1)                      # placeholder for the call fraction
            req = o["q_kW"]                              # kW per obligation; x call hours below
            s.loc[s.controller == "B4", "obligations_file_rows"] = len(o)
            s.loc[s.controller == "B4", "shortfall_kWh_sum"] = float(o["shortfall_kWh"].sum())
            s.loc[s.controller == "B4", "q_kW_sum"] = float(req.sum())
        s.to_csv(OUT_ROOT / exp / f"summary{sfx}.csv", index=False)
        cert = OUT_ROOT / exp / f"certificate_validity{sfx}.json"
        cj = json.loads(cert.read_text(encoding="utf-8")) if cert.exists() else None
        report[sfx] = {"files": files, "day_seeds": int(len(m) / max(1, m.controller.nunique())),
                       "certificate": cj, "run_manifest": copy_manifest(exp, wt, sfx)}
        if m["date"].nunique() > 70:
            by_period(m).to_csv(OUT_ROOT / exp / f"by_period{sfx}.csv", index=False)
            sk = skipped_dates(exp, sfx, cj)
            if sk is not None:
                sk.to_csv(OUT_ROOT / exp / f"skipped_dates{sfx}.csv", index=False)
                report[sfx]["skipped_dates"] = sk.to_dict(orient="records")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(f"== {exp} {sfx}")
            print(s.round(3).to_string(index=False))
    (OUT_ROOT / exp / "collect_report.json").write_text(
        json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
