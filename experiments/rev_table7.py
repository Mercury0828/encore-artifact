"""Revision R1.4b — the rows of the main results table, from the frozen 20-seed ledgers.

The submitted table printed market value to one decimal while the text printed
two. This regenerates every row from the files the table was built from, so the
revised table carries one precision per quantity (market value and its standard
deviation to two decimals, committed depth as an integer, ratios and energies to
two decimals, excursions to two decimals), and prints the one-decimal version
beside it so the regeneration can be checked against the submitted table.

Inputs: results/phase6/metrics_20seed_jobaware_eps03_aci_sel.csv (B1-B6) and
results/phase6/mainline_b7b8_aci_sel.csv (B7, B8), both regenerated bit-for-bit
by E0. Output: results/revision_r1/tables/table_summary_rows.tex and .csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "results" / "phase6"
OUT = REPO / "results" / "revision_r1" / "tables"
NAMES = {"B1": "Idle (B1)", "B2": "Uncertified env.\\ (B2)", "B3": "Scenario box (B3)",
         "B4": "\\textbf{ENCORE (B4)}", "B5": "Battery (B5)", "B6": "Curtailment (B6)",
         "B7": "Single-risk (B7)", "B8": "Context-free (B8)"}
BLOCKS = {"Ten-week avg.": None, "Scarcity wk.": "w03-jan-scarcity",
          "Shoulder wk.": "w14-apr-mild"}


def ledger() -> pd.DataFrame:
    a = pd.read_csv(SRC / "metrics_20seed_jobaware_eps03_aci_sel.csv")
    a = a.rename(columns={"market_value_usd": "mv"})
    b = pd.read_csv(SRC / "mainline_b7b8_aci_sel.csv")
    b = b[b.variant.isin(["single005", "ctxfree"])].copy()
    b["controller"] = b.variant.map({"single005": "B7", "ctxfree": "B8"})
    b = b.rename(columns={"viol_K": "T_viol_K", "shortfall_kWh": "shortfall_kWh"})
    cols = ["week", "date", "seed", "controller", "mv", "sum_q_kW", "delivery_ratio",
            "shortfall_kWh", "T_viol_K"]
    return pd.concat([a[cols], b[cols]], ignore_index=True)


def rows(df: pd.DataFrame, week: str | None, digits: int) -> list[dict]:
    d = df if week is None else df[df.week == week]
    out = []
    for c in NAMES:
        x = d[d.controller == c]
        viol = x[x.T_viol_K > 1e-9]
        out.append({"controller": c,
                    "mv_mean": round(float(x.mv.mean()), digits),
                    "mv_std": round(float(x.mv.std()), digits),
                    "committed": int(round(float(x.sum_q_kW.mean()))),
                    "delivery": (round(float(x.delivery_ratio.mean()), 2)
                                 if x.delivery_ratio.notna().any() else None),
                    "shortfall": round(float(x.shortfall_kWh.mean()), 2),
                    "viol_days": int(len(viol)),
                    "viol_max": round(float(x.T_viol_K.max()), 2)})
    return out


def main():
    df = ledger()
    OUT.mkdir(parents=True, exist_ok=True)
    tex, flat = [], []
    for label, week in BLOCKS.items():
        for r in rows(df, week, 2):
            flat.append({"block": label, **r})
        tex.append(f"% {label}")
        for r in rows(df, week, 2):
            dl = "--" if r["delivery"] is None else f"${r['delivery']:.2f}$"
            tex.append(f"& {NAMES[r['controller']]} & ${r['mv_mean']:.2f} \\pm {r['mv_std']:.2f}$ "
                       f"& ${r['committed']}$ & {dl} & ${r['shortfall']:.2f}$ "
                       f"& ${r['viol_days']}$ (${r['viol_max']:.2f}$) \\\\")
        print(label)
        for r1 in rows(df, week, 1):
            print("   ", r1["controller"], r1["mv_mean"], r1["mv_std"], r1["committed"],
                  r1["delivery"], r1["shortfall"], r1["viol_days"], r1["viol_max"])
    pd.DataFrame(flat).to_csv(OUT / "table_summary_rows.csv", index=False)
    (OUT / "table_summary_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
