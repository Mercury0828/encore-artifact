"""Revision E9: the LaTeX body of Supplementary Table tab:seren, from the frozen
E9 outputs (e9_summary.csv, e9_paired.csv by rev_E9_summary.py, and the envelope
markers fig6a_marker_aci_sel.csv). Prints the rows; the table environment is in
paper_apen/sections/sweeps.tex. No number is typed by hand.
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E9 = REPO / "results" / "revision_r1" / "E9"
ORDER = [("PAI 2020, 46 days", "PAI 2020, 46 usable days", "alibaba_clim_matched"),
         ("PAI 2020", "PAI 2020, all 51 days", "alibaba"),
         ("Seren 2023", "Seren 2023, 82 days", "acme_seren")]
NAMES = {"B2": "Uncertified env.\\ (B2)", "B3": "Scenario box (B3)", "B4": "\\textbf{ENCORE (B4)}"}


def main():
    summ = pd.read_csv(E9 / "e9_summary.csv")
    pair = pd.read_csv(E9 / "e9_paired.csv").set_index("trace")
    mark = pd.read_csv(E9 / "fig6a_marker_aci_sel.csv").set_index("source")
    rows = []
    for key, label, src in ORDER:
        g = summ[summ.trace == key].set_index("participant")
        if g.empty:
            rows.append(f"% {label}: not collected")
            continue
        k = mark.loc[src]
        head = (f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{label}}}: $\\kappa={k.kappa_x_borg:.2f}$, "
                f"${k.Ft30_kW_hour15_dew12:.1f}$\\,kW at $15{{:}}00$; "
                f"B4 $-$ B3 ${pair.loc[key, 'B4_minus_B3']:+.2f}$ "
                f"$[{pair.loc[key, 'ci_lo']:.2f},\\,{pair.loc[key, 'ci_hi']:.2f}]$}} \\\\")
        rows.append(head.replace("+", "+"))
        for c in ("B2", "B3", "B4"):
            r = g.loc[c]
            viol = (f"${int(r.viol_day_seeds)}$ (${r.viol_max_K:.2f}$)" if r.viol_day_seeds
                    else "$0$")
            brk = (f"$\\mathbf{{{int(r.failures_in_domain)}}}$/$\\mathbf{{{int(r.episodes_in_safety_set)}}}$"
                   if c == "B4" else "--")
            rows.append(f"& {NAMES[c]} & ${r.mv:.2f}$ & ${r.committed:.0f}$ & ${int(r.calls)}$ & "
                        f"{brk} & ${r.delivery_ratio:.3f}$ & {viol} \\\\")
        rows.append("\\addlinespace")
    print("\n".join(rows[:-1]))


if __name__ == "__main__":
    main()
