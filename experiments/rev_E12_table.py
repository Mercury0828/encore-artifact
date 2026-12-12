"""Revision E1/E2: LaTeX rows of Table tab:year from the frozen full-year summaries
(e1_quarters.csv, e1_annual.csv, e2_quarters.csv, e2_annual.csv written by
rev_E12_summary.py). No number is typed by hand.

Rows: the four quarters and the whole year of 2024 and of 2025. Columns: mean
day-ahead ECRS clearing price of the replayed days, ENCORE's market value and
committed depth, delivery ratio, share of activated obligations that fell short,
failures in the certified domain / safety episodes in the safety set, and violating
day-seeds of ENCORE, the scenario box B3 and the uncertified envelope B2.
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def n(v):
    return f"{int(v):,}".replace(",", "{,}")


def row(name, r, annual=False):
    mv = f"${r.mv_day if annual else r.mv:.2f}$"
    if annual:
        mv += f" (\\${r.mv_year:,.0f}/yr)".replace(",", "{,}")
    return (f"{name} & ${r.ecrs_price:.2f}$ & {mv} & ${r.committed:.0f}$ & "
            f"${r.delivery:.3f}$ & ${100 * r.shortfall:.1f}\\%$ & "
            f"$\\mathbf{{{int(r.cib)}}}$/$\\mathbf{{{int(r.isb)}}}$ & "
            f"${n(r.viol_days_B4)}$ / ${n(r.viol_days_B3)}$ / ${n(r.viol_days_B2)}$ \\\\")


def main():
    out = []
    for exp, year in (("E1", "2024"), ("E2", "2025")):
        d = REPO / "results" / "revision_r1" / exp
        qf, af = d / f"{exp.lower()}_quarters.csv", d / f"{exp.lower()}_annual.csv"
        if not qf.exists():
            out.append(f"% {year}: not collected")
            continue
        q, a = pd.read_csv(qf), pd.read_csv(af).iloc[0]
        for _, r in q.iterrows():
            out.append(row(f"{year} Q{str(r.quarter)[-1]}", r))
        out.append(row(f"\\textbf{{{year}}}", a, annual=True))
        out.append("\\addlinespace")
    print("\n".join(out[:-1] if out and out[-1] == "\\addlinespace" else out))


if __name__ == "__main__":
    main()
