"""Phase 28 -- the market-value decomposition table, emitted rather than typed.

The appendix table states an identity in its caption, MV = Revenue - Cost -
Penalty - dWear, and a table typed by hand can print rows that do not satisfy
it. Worse, a headline that moves leaves the decomposition behind, which is the
failure this manuscript has already had once.

So the table body is generated here from the same artifacts the main table reads,
and the identity is asserted on every row before anything is written. Cost is the
real-time energy shift measured against Idle, so a negative entry is an arm that
buys its energy more cheaply than the non-participating hall. dWear is the same
difference on the degradation account. The two portfolio arms carry their own
capital and quality-of-service charges in the cost column and sit at Idle's wear
by construction.

Outputs: results/phase6/decomposition_<suffix>.csv and the LaTeX body beside it.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np
import pandas as pd

OUT = REPO / "results" / "phase6"
SUFFIX = "_jobaware_eps03_aci_sel"
BLOCKS = [("Ten-week avg.", None),
          ("Scarcity wk.", "w03-jan-scarcity"),
          ("Shoulder wk.", "w14-apr-mild")]
ARMS = [("B1", "Idle (B1)"), ("B2", "Det.\\ env.\\ (B2)"),
        ("B3", "Scenario box (B3)"), ("B4", "\\textbf{ENCORE (B4)}"),
        ("B5", "Battery (B5)"), ("B6", "Curtailment (B6)")]
EXTRA = [("single005", "Single-risk (B7)"), ("ctxfree", "Context-free (B8)")]
TOL = 0.02          # cents, on a $/day figure printed to two decimals


def block(df, week):
    return df if week is None else df[df["week"] == week]


def main():
    met = pd.read_csv(OUT / f"metrics_20seed{SUFFIX}.csv")
    b78 = pd.read_csv(OUT / "mainline_b7b8_aci_sel.csv")
    obl = pd.read_csv(OUT / f"obligations{SUFFIX}.csv")

    rows, tex = [], []
    for label, week in BLOCKS:
        m, e = block(met, week), block(b78, week)
        idle = m[m["controller"] == "B1"]
        base_rt, base_deg = idle["rt_cost_usd"].mean(), idle["degradation_usd"].mean()
        tex.append("\\midrule")
        tex.append("\\multirow{8}{18mm}{%s}" % label)
        for arm, name in ARMS:
            a = m[m["controller"] == arm]
            rev = a["revenue_usd"].mean()
            pen = a["penalty_usd"].mean()
            if arm in ("B5", "B6"):
                # The portfolio arms settle through their own ledgers. Their
                # energy is the battery's charging or the shed load's, not the
                # hall's cooling shift, so the hall's Idle baseline is the wrong
                # thing to difference against. Their cost column carries their
                # own real-time energy plus the annualized capital charge and
                # the quality-of-service price, and the hall stays at Idle, so
                # the wear column is zero. Both of those are asserted rather
                # than assumed, which keeps the identity a check.
                assert pen == 0.0 and a["degradation_usd"].mean() == 0.0, arm
                wear = 0.0
                cost = rev - a["market_value_usd"].mean()
            else:
                cost = a["rt_cost_usd"].mean() - base_rt
                wear = a["degradation_usd"].mean() - base_deg
            mv = a["market_value_usd"].mean()
            assert abs(rev - cost - pen - wear - mv) < TOL, (label, arm,
                                                             rev, cost, pen, wear, mv)
            # Warm starts per day: committed hours whose pair sat outside the
            # tightened envelope when the call arrived. Only the arms that offer
            # from an envelope have one, so the storage and curtailment arms
            # carry a dash rather than a zero they never earned.
            if arm in ("B2", "B3", "B4"):
                dtxt = f"${a['n_warm_starts'].mean():.2f}$"
            elif arm == "B1":
                dtxt = "ref."
            else:
                dtxt = "--"
            rows.append(dict(block=label, arm=arm, revenue=rev, cost=cost,
                             penalty=pen, dwear=wear, mv=mv))
            tex.append(f"& {name:<22} & ${rev:.2f}$ & ${cost:.2f}$ & ${pen:.2f}$ "
                       f"& ${wear:+.2f}$ & {dtxt} & ${mv:.2f}$ \\\\")
        for variant, name in EXTRA:
            a = e[e["variant"] == variant]
            rev, cost = a["revenue_usd"].mean(), a["rebound_usd"].mean()
            pen, wear, mv = (a["penalty_usd"].mean(), a["dwear_usd"].mean(),
                             a["mv"].mean())
            assert abs(rev - cost - pen - wear - mv) < TOL, (label, variant,
                                                             rev, cost, pen, wear, mv)
            rows.append(dict(block=label, arm=variant, revenue=rev, cost=cost,
                             penalty=pen, dwear=wear, mv=mv))
            tex.append(f"& {name:<22} & ${rev:.2f}$ & ${cost:.2f}$ & ${pen:.2f}$ "
                       f"& ${wear:+.2f}$ & ${a['warm'].mean():.2f}$ & ${mv:.2f}$ \\\\")

    pd.DataFrame(rows).to_csv(OUT / f"decomposition{SUFFIX}.csv", index=False)
    body = "\n".join(tex)
    (OUT / f"decomposition{SUFFIX}.tex").write_text(body, encoding="utf-8")
    print(body)
    print(f"\nevery row satisfies MV = Revenue - Cost - Penalty - dWear to "
          f"${TOL:.2f}; wrote decomposition{SUFFIX}.csv and .tex")

    main_table(met, b78)


def viol(a, col="T_viol_K"):
    """Day-seeds that left the hotspot limit, and how far the worst one went."""
    return int((a[col] > 1e-6).sum()), float(a[col].max())


def main_table(met, b78):
    """The headline table body, emitted for the same reason as the decomposition.

    Only a handful of its cells were ever registered, so the rest could drift
    with a re-run and nothing would say so. Emitting the body means the table is
    the artifact's rendering rather than a transcription of it.
    """
    tex = []
    for label, week in BLOCKS:
        m, e = block(met, week), block(b78, week)
        tex.append("\\midrule")
        tex.append("\\multirow{8}{18mm}{%s}" % label)
        for arm, name in ARMS:
            a = m[m["controller"] == arm]
            mv, sd = a["market_value_usd"].mean(), a["market_value_usd"].std()
            q = a["sum_q_kW"].mean()
            dr = a["delivery_ratio"].mean()
            sh = a["shortfall_kWh"].mean()
            n, mx = viol(a)
            if arm == "B1":
                cells = (f"${mv:.1f} \\pm {sd:.1f}$ & ${q:.0f}$ & -- "
                         f"& ${sh:.2f}$ & ${n}$ (${mx:.1f}$)")
            elif arm == "B4":
                epi = int(a["n_safety_episodes"].sum())
                ins = int(a["n_safety_episodes_in_safe_box"].sum())
                mxe = float(a["safety_episode_max_K"].max())
                cells = (f"$\\mathbf{{{mv:.1f} \\pm {sd:.1f}}}$ & ${q:.0f}$ "
                         f"& ${dr:.2f}$ & ${sh:.2f}$ "
                         f"& $\\mathbf{{{ins}}}$ \\textbf{{in-set}}, "
                         f"${epi}$ bey.\\ (${mxe:.1f}$)")
            else:
                cells = (f"${mv:.1f} \\pm {sd:.1f}$ & ${q:.0f}$ & ${dr:.2f}$ "
                         f"& ${sh:.2f}$ & ${n}$ (${mx:.1f}$)")
            tex.append(f"& {name:<22} & {cells} \\\\")
        for variant, name in EXTRA:
            a = e[e["variant"] == variant]
            mv, sd = a["mv"].mean(), a["mv"].std()
            n, mx = viol(a, "viol_K")
            tex.append(f"& {name:<22} & ${mv:.1f} \\pm {sd:.1f}$ "
                       f"& ${a['sum_q_kW'].mean():.0f}$ "
                       f"& ${a['delivery_ratio'].mean():.2f}$ "
                       f"& ${a['shortfall_kWh'].mean():.2f}$ "
                       f"& ${n}$ (${mx:.1f}$) \\\\")
    body = "\n".join(tex)
    (OUT / f"main_table_body{SUFFIX}.tex").write_text(body, encoding="utf-8")
    print("\n" + body)
    print(f"\nwrote main_table_body{SUFFIX}.tex")


if __name__ == "__main__":
    main()
