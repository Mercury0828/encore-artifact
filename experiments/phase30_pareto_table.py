"""Phase 30 -- the risk-budget grid table, emitted from its artifact.

Third of the emitted tables, for the same reason as phase28 and phase29: a grid
of eight points by nine columns typed by hand keeps last run's cells wherever
nobody registered them.

The design point is bolded by matching the pair rather than by row index, so
reordering the grid cannot bold the wrong row.

Output: results/phase16/pareto_body<suffix>.tex
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd

OUT = REPO / "results" / "phase16"
SUFFIX = "_aci_sel_5seed"
DESIGN = (0.05, 0.3)


def main():
    d = pd.read_csv(OUT / f"risk_pareto{SUFFIX}.csv").sort_values(
        ["eps_safe", "eps_del"]).reset_index(drop=True)
    tex, prev_safe = [], None
    for _, r in d.iterrows():
        if prev_safe is not None and r["eps_safe"] != prev_safe:
            tex.append(r"\midrule")
        prev_safe = r["eps_safe"]
        design = (round(r["eps_safe"], 3), round(r["eps_del"], 3)) == DESIGN

        def b(s):
            return f"$\\mathbf{{{s}}}$" if design else f"${s}$"

        rate = r["n_failures"] / r["n_obligations"] if r["n_obligations"] else 0.0
        head = (f"\\textbf{{{r['eps_safe']:g}}} & \\textbf{{{r['eps_del']:g}}}"
                if design else f"${r['eps_safe']:g}$ & ${r['eps_del']:g}$")
        tex.append(
            f"{head} & {b(f'{r.mv_usd_day:.2f}')} & {b(f'{r.committed_kW_day:.0f}')} "
            f"& {b(f'{r.delivery_ratio:.2f}')} "
            f"& {b(f'{int(r.n_obligations)}/{int(r.n_failures)}')} "
            f"& {b(f'{rate:.3f}')} "
            f"& $\\mathbf{{{int(r.fail_clean_in_box)}}}$ "
            f"& {b(f'{int(r.safety_episodes)}')} "
            f"($\\mathbf{{{int(r.episodes_in_safe_box)}}}$) "
            f"& {b(f'{r.episode_max_K:.2f}')} \\\\")
    body = "\n".join(tex)
    (OUT / f"pareto_body{SUFFIX}.tex").write_text(body, encoding="utf-8")
    print(body)
    print(f"\n{len(d)} grid points; wrote pareto_body{SUFFIX}.tex")

    # the two factors the text quotes across each axis
    for axis, other in (("eps_safe", "eps_del"), ("eps_del", "eps_safe")):
        held = d[d[other] == DESIGN[1 if axis == "eps_safe" else 0]]
        if len(held) > 1:
            f = held["mv_usd_day"].max() / held["mv_usd_day"].min()
            print(f"  MV factor across {axis} at fixed {other}: {f:.2f}")
    print(f"  deepest excursion over the grid: {d['episode_max_K'].max():.2f} K")
    print(f"  clean-in-box failures over the grid: "
          f"{int(d['fail_clean_in_box'].sum())}")


if __name__ == "__main__":
    main()
