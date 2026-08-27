"""Phase 29 -- the offer-rule comparison table, emitted from its artifact.

Same discipline as phase28. A table of four arms by eight columns typed by hand
is a table that keeps last run's numbers in the cells nobody registered, which
is how the shoulder-week row of the main table went stale. This renders the body
from `results/phase18/r26_summary*.csv` so the tex is the artifact's rendering.

The CIB column is the one the comparison turns on, so a NaN there is refused
rather than printed as a zero: the two-stage arm records no clean-in-box count
because it certifies no box, and that cell is left blank in the table with the
caption saying why.

Output: results/phase18/r26_body<suffix>.tex
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd

OUT = REPO / "results" / "phase18"
SUFFIX = "_aci_sel_s20"
NAMES = {"B4": "\\textbf{ENCORE (B4)}",
         "B9": "Raw quantile (B9)",
         "B10": "Wasserstein DRO (B10)",
         "B11": "Two-stage stochastic (B11)"}


def main():
    d = pd.read_csv(OUT / f"r26_summary{SUFFIX}.csv").set_index("arm")
    tex = []
    for arm in ("B4", "B9", "B10", "B11"):
        r = d.loc[arm]
        bold = arm == "B4"
        def w(x, fmt="{:.2f}"):
            s = fmt.format(x)
            return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"
        cib = r["fail_clean_in_box"]
        # A blank cell says "this arm certifies no box", which is the point of
        # the row. Printing a zero there would claim it passed a test it never
        # took, so the NaN is carried through rather than filled.
        cib_txt = ("--" if pd.isna(cib)
                   else (f"$\\mathbf{{{int(cib)}}}$" if bold else f"${int(cib)}$"))
        epi, ins = r["safety_episodes"], r["episodes_in_safe_box"]
        # An arm with no calibrated safety set has no in-set count to report, so
        # the parenthesis is a dash outside maths rather than a zero inside it.
        if pd.isna(ins):
            ins_txt = "(--)"
        elif bold:
            ins_txt = f"($\\mathbf{{{int(ins)}}}$)"
        else:
            ins_txt = f"(${int(ins)}$)"
        safety = f"${int(epi)}$ {ins_txt}, ${r['episode_max_K']:.2f}$"
        tex.append(
            f"{NAMES[arm]} & {w(r['mv_tenweek'])} & ${r['mv_scarcity']:.2f}$ "
            f"& ${r['committed_kW_day']:.0f}$ & {w(r['delivery_ratio'], '{:.3f}')} "
            f"& ${int(r['n_obligations'])}/{int(r['n_failures'])}$ "
            f"(${r['fail_rate']:.3f}$) & {cib_txt} & {safety} \\\\")
    body = "\n".join(tex)
    (OUT / f"r26_body{SUFFIX}.tex").write_text(body, encoding="utf-8")
    print(body)
    print(f"\nwrote r26_body{SUFFIX}.tex")

    # the two margins the text quotes, so they cannot drift from the table
    b4 = d.loc["B4", "mv_tenweek"]
    for arm in ("B9", "B10", "B11"):
        pct = 100 * (d.loc[arm, "mv_tenweek"] - b4) / b4
        print(f"  {arm} margin against ENCORE: {pct:+.1f}%")


if __name__ == "__main__":
    main()
