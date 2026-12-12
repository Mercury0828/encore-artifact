"""Revision E3: LaTeX rows of Table tab:ecrs from results/revision_r1/E3/e3_summary.csv
(written by rev_E3_summary.py). No number is typed by hand.

Rows: per period (A, the ten 2024 weeks at 2024 prices; B, the first RTC+B year at its
own prices) and delivery level, the recorded-release calendar (period A only, no call)
and the Bernoulli call probabilities. Columns: committed depth, value under the ECRS
rules, calls, the share of calls inside ERCOT's response band with the deployment cap
and without it, failures in the certified domain / safety episodes in the safety set,
and day-seeds beyond the safety set (deepest K). The capped run supplies every column
but the uncapped band share; the offers do not depend on the cap, so the committed
depth is the same in both (checked below).
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E3 = REPO / "results" / "revision_r1" / "E3"


def pct(x, mark=""):
    return "--" if not np.isfinite(x) else f"${100 * x:.1f}\\%{mark}$"


def main():
    s = pd.read_csv(E3 / "e3_summary.csv")
    out = []
    for period, label in (("A", "Ten 2024 weeks, 2024 prices"),
                          ("B", "First year under the new rules, 8 Dec 2025 -- 29 Nov 2026, its own prices")):
        sp = s[s.period.str.startswith(period)]
        if sp.empty:
            out.append(f"% period {period}: not collected")
            continue
        out.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        for eps in (0.3, 0.1):
            models = ["recorded 2024 releases"] if period == "A" else []
            models += ["Bernoulli p=0.02", "Bernoulli p=0.05", "Bernoulli p=0.15"]
            for mdl in models:
                g = sp[(sp.eps_d == eps) & (sp.calls_model == mdl)]
                unc = g[g.deployment == "uncapped"]
                cap = g[g.deployment != "uncapped"]
                row = cap.iloc[0] if len(cap) else (unc.iloc[0] if len(unc) else None)
                if row is None:
                    out.append(f"% {period} {eps} {mdl}: not collected")
                    continue
                if len(cap) and len(unc):
                    assert abs(cap.iloc[0].committed - unc.iloc[0].committed) < 1e-6, (period, eps, mdl)
                name = ("Recorded releases" if mdl.startswith("recorded")
                        else "$p=" + mdl.split("=")[1] + "$")
                band_cap = cap.iloc[0].ercot_pass_band if len(cap) else np.nan
                band_unc = unc.iloc[0].ercot_pass_band if len(unc) else np.nan
                # a call at midnight has no pre-call reading inside the replayed day
                # and is left out of the band shares (table note a)
                mark = "^{a}" if int(row.calls_no_precall) > 0 else ""
                beyond = (f"${int(row.viol_days)}$ (${row.viol_max_K:.2f}$)" if row.viol_days > 0
                          else "$0$")
                out.append(f"{name} & ${eps:g}$ & ${row.committed:.0f}$ & ${row.mv_ecrs:.2f}$ & "
                           f"${int(row.calls)}$ & {pct(band_cap, mark)} & {pct(band_unc, mark)} & "
                           f"$\\mathbf{{{int(row.cib)}}}$/$\\mathbf{{{int(row.isb)}}}$ & {beyond} \\\\")
            out.append("\\addlinespace")
    print("\n".join(out[:-1] if out and out[-1] == "\\addlinespace" else out))
    # table note a: the calls at midnight left out of the band shares, per marked row
    nm = s[(s.deployment != "uncapped") & (s.calls_no_precall > 0)]
    for _, r in nm.iterrows():
        print(f"% note a: {r.period[0]} eps_d={r.eps_d:g} {r.calls_model}: "
              f"{int(r.calls_no_precall)} of {int(r.calls)} calls at midnight")


if __name__ == "__main__":
    main()
