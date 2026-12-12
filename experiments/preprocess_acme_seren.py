"""Revision E9 — AcmeTrace Seren 2023 measured GPU-server power -> 1 MW hall profile.

Pre-registration: results/revision_r1/E9/JUDGMENT.md (GUIDE §5, copied verbatim
before the run). This script implements its items 1-6:

  1. stream `data/utilization/ipmi/GPU_AB_Power.csv` and `GPU_C_Power.csv` from the
     HuggingFace dataset `Qinghao/AcmeTrace`; nothing raw is stored, the sha256 of
     each file is computed while it streams;
  2. per GPU server take `PSU_IN_SUM` (the sum of its power-supply inputs, i.e. its
     electrical and heat load), one sample per node and 5-minute bin (the last);
     CPU servers are not read;
  3. local UTC+8 clock, complete local days 2023-05-16 -> 2023-08-08;
  4. a bin in which fewer than 95 % of the nodes report is missing; runs of
     missing bins of at most one hour are interpolated linearly, a day holding a
     longer run is dropped whole, the remaining days are joined in order;
  5. P_hall = 1 MW x P / q99.9(P) (measured power already holds the idle draw);
  6. write data/traces/acme2023_seren/hall_profile_5min.csv in the columns of the
     PAI file (t_s, n, u_mean, u_peak, P_mean_kW, P_peak_kW), t_s counted from the
     local midnight of the first kept day, plus a stats JSON and a provenance
     manifest. The ratio of `Sys_Total_Power` (read by the dataset authors'
     notebook) to `PSU_IN_SUM` is recorded alongside.

Usage: python experiments/preprocess_acme_seren.py
"""

import csv
import hashlib
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from encore.utils.provenance import write_manifest  # noqa: E402

BASE = ("https://huggingface.co/datasets/Qinghao/AcmeTrace/resolve/main/"
        "data/utilization/ipmi/")
FILES = ("GPU_AB_Power.csv", "GPU_C_Power.csv")
OUT = REPO / "data" / "traces" / "acme2023_seren"
FIRST_DAY, LAST_DAY = "2023-05-16", "2023-08-08"
COVER = 0.95            # share of nodes that must report for a bin to count
MAX_GAP_BINS = 12       # one hour of 5-minute bins
Q = 99.9                # scaling percentile
HALL_W = 1.0e6          # the 1 MW hall

_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})")
_CN = re.compile(r"^(\d{4})年 (\d{2})月 (\d{2})日 \S+ (\d{2}):(\d{2}):\d{2} CST")


def bin_key(t: str) -> str:
    """Local (UTC+8) 5-minute bin of a timestamp in either logged form.

    One node logs `2023年 05月 15日 星期一 14:15:01 CST` (CST = China Standard
    Time = UTC+8); the others log `2023-05-15 14:15:01+08:00`.
    """
    g = _ISO.match(t) or _CN.match(t)
    if g is None:
        raise ValueError(t)
    y, mo, d, h, m = g.groups()
    m = int(m)
    return f"{y}-{mo}-{d} {h}:{m - m % 5:02d}"


def stream_lines(url: str, digest):
    req = urllib.request.Request(url, headers={"User-Agent": "encore-revision/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        buf = b""
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                yield ln.rstrip(b"\r").decode("utf-8")
        if buf:
            yield buf.rstrip(b"\r").decode("utf-8")


def read_file(name: str, sums, cnts, seen_nodes, info):
    digest = hashlib.sha256()
    rdr = csv.reader(stream_lines(BASE + name, digest))
    head = next(rdr)
    i_t, i_node, i_p = head.index("Time"), head.index("node"), head.index("PSU_IN_SUM")
    i_sys = head.index("Sys_Total_Power") if "Sys_Total_Power" in head else None
    cur_node, cur = None, {}
    rows = bad = 0
    sys_sum = psu_sum = 0.0

    def flush():
        for k, v in cur.items():
            sums[k] += v
            cnts[k] += 1

    for row in rdr:
        if not row:
            continue
        rows += 1
        try:
            node, t, pv = row[i_node], row[i_t], float(row[i_p])
            key = bin_key(t)
        except (IndexError, ValueError):
            bad += 1
            continue
        if i_sys is not None:
            try:
                sv = float(row[i_sys])
                sys_sum += sv
                psu_sum += pv
            except (IndexError, ValueError):
                pass
        if node != cur_node:
            if cur_node is not None:
                flush()
            if node in seen_nodes:
                # The one-sample-per-(node, bin) rule relies on each node's rows
                # being contiguous; a node that reappears would be double counted.
                raise SystemExit(f"{name}: node {node} reappears; rows are not "
                                 "grouped by node, aggregation aborted")
            seen_nodes.add(node)
            cur_node, cur = node, {}
        cur[key] = pv            # last sample of the bin wins
    if cur_node is not None:
        flush()
    info[name] = {"sha256": digest.hexdigest(), "rows": rows, "bad_rows": bad,
                  "columns": head,
                  "sys_total_over_psu_in_sum": (sys_sum / psu_sum) if psu_sum else None}
    print(f"{name}: rows={rows} bad={bad} sha256={digest.hexdigest()[:16]}…",
          flush=True)


def main():
    sums, cnts = defaultdict(float), defaultdict(int)
    seen, info = set(), {}
    for name in FILES:
        read_file(name, sums, cnts, seen, info)
    n_nodes = len(seen)

    idx = pd.date_range(f"{FIRST_DAY} 00:00", f"{LAST_DAY} 23:55", freq="5min")
    keys = idx.strftime("%Y-%m-%d %H:%M")
    raw = np.array([sums.get(k, np.nan) for k in keys], dtype=float)
    n = np.array([cnts.get(k, 0) for k in keys], dtype=int)
    missing = n < COVER * n_nodes
    P = raw.copy()
    P[missing] = np.nan

    # Pre-registration item 4 on the original UTC+8 timeline. A run of missing
    # bins longer than one hour cannot be interpolated, so every day it touches
    # is dropped; this includes a run that crosses midnight, whose tail on the
    # next day is shorter than an hour but has no measured neighbour within an
    # hour on that side. Runs of at most one hour are interpolated linearly
    # between their measured neighbours on the original timeline, so no value is
    # ever bridged across a dropped day. A day with more than one hour of missing
    # bins in total is dropped as well. The remaining days are joined in order.
    day = np.asarray(idx.strftime("%Y-%m-%d"))
    runs, filled, interp_bins = [], [], 0
    drop_days = set()
    i = 0
    while i < len(P):
        if not np.isnan(P[i]):
            i += 1
            continue
        j = i
        while j < len(P) and np.isnan(P[j]):
            j += 1
        runs.append([str(idx[i]), str(idx[j - 1]), int(j - i),
                     int(n[i:j].min()), int(n[i:j].max())])
        if j - i > MAX_GAP_BINS or i == 0 or j == len(P):
            drop_days.update(day[i:j])
        else:
            P[i:j] = np.interp(np.arange(i, j), [i - 1, j], [P[i - 1], P[j]])
            filled.append([str(idx[i]), str(idx[j - 1]), int(j - i),
                           str(idx[i - 1]), str(idx[j])])
        i = j
    miss_per_day = pd.Series(n < COVER * n_nodes).groupby(day).sum()
    drop_days |= set(miss_per_day[miss_per_day > MAX_GAP_BINS].index)
    keep = ~np.isin(day, sorted(drop_days))
    kept_days = sorted(set(day[keep]))
    filled = [f for f in filled if f[0][:10] in kept_days]
    interp_bins = sum(f[2] for f in filled)
    Pk = P[keep]
    if np.isnan(Pk).any():
        raise SystemExit("unfilled bins remain on a kept day")
    q = float(np.percentile(Pk, Q))
    P_hall = HALL_W * Pk / q

    day_pos = {d: k for k, d in enumerate(kept_days)}
    tod_s = (idx.hour * 3600 + idx.minute * 60).to_numpy()[keep]
    t_s = np.array([day_pos[d] for d in day[keep]]) * 86400 + tod_s
    u = P_hall / HALL_W
    prof = pd.DataFrame({"t_s": t_s, "n": n[keep], "u_mean": u, "u_peak": u,
                         "P_mean_kW": P_hall / 1e3, "P_peak_kW": P_hall / 1e3})
    OUT.mkdir(parents=True, exist_ok=True)
    prof.to_csv(OUT / "hall_profile_5min.csv", index=False)

    # Same statistics the PAI stats file carries, on the scaled series.
    hod = (t_s // 3600) % 24
    d_idx = t_s // 86400
    fit_days = (2 * len(kept_days)) // 3
    clim = pd.Series(P_hall[d_idx < fit_days]).groupby(hod[d_idx < fit_days]).mean()
    resid = P_hall - clim.reindex(hod).to_numpy()
    hour_idx = t_s // 3600
    hourly_max = pd.Series(resid).groupby(hour_idx).max()
    stats = {
        "windows": int(len(prof)), "days": len(kept_days),
        "first_kept_day": kept_days[0], "last_kept_day": kept_days[-1],
        "dropped_days": sorted(drop_days), "interpolated_bins": int(interp_bins),
        "missing_runs": runs, "interpolated_runs": filled,
        "nodes": n_nodes, "coverage_rule": COVER, "max_gap_bins": MAX_GAP_BINS,
        "scale_percentile": Q, "q999_W": q,
        "P_mean_kW": float(P_hall.mean() / 1e3),
        "P_minmax_kW": [float(P_hall.min() / 1e3), float(P_hall.max() / 1e3)],
        "step_resid_std_kW": float(np.std(np.diff(resid)) / 1e3),
        "hourly_max_resid_q95_kW": float(np.percentile(hourly_max, 95) / 1e3),
        "fit_days": int(fit_days),
    }
    (OUT / "hall_profile_stats.json").write_text(json.dumps(stats, indent=2),
                                                 encoding="utf-8")
    write_manifest(OUT / "provenance_acme_seren.json", seed=0, extra={
        "experiment": "preprocess_acme_seren (revision E9)",
        "source": "HuggingFace Qinghao/AcmeTrace, data/utilization/ipmi/",
        "files": info, "power_column": "PSU_IN_SUM",
        "clock": "UTC+8 local", "days": [FIRST_DAY, LAST_DAY],
        "stats": stats,
        "licence": "CC BY 4.0 (AcmeTrace); derived series, modified: 5-minute sums, "
                   "gap rule, scaled to 1 MW"})
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
