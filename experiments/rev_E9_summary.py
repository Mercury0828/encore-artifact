"""Revision E9 (R1.2b) — summary of the two-trace comparison, as pre-registered.

Reads from results/revision_r1/E9/ (filled by rev_collect.py) the 20-seed metrics of
the PAI 2020 trace and of the AcmeTrace Seren 2023 measured power, both under the
hour-of-day climatology forecast, and writes e9_summary.csv: for B2, B3 and B4 of
each trace the market value, committed depth, calls, failures inside the certified
domain, safety episodes inside the safety set, delivery ratio (mean of day-seeds),
violating day-seeds and deepest excursion; and, per trace, the paired difference
B4 - B3 in market value with its week-cluster bootstrap 95 % interval (the functions of
Section 6.2's interval, phase25_paired_ci). Judgment item (JUDGMENT.md): Seren B4 value and committed depth within
+/- 25 % of the PAI climatology configuration.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))
from phase25_paired_ci import SEED, cluster_boot, paired_differences  # noqa: E402

E9 = REPO / "results" / "revision_r1" / "E9"
TRACES = [("PAI 2020", "_pai_clim_eps03_aci_sel"), ("Seren 2023", "_seren_clim_eps03_aci_sel"),
          # amendment of 01:17 (JUDGMENT.md): the 46 usable PAI days of the main replay
          ("PAI 2020, 46 days", "_paitrim_clim_eps03_aci_sel")]


def paired(m: pd.DataFrame, a: str, b: str):
    """B_a - B_b in market value with the week-cluster percentile interval of
    Section 6.2, computed by the same functions (phase25_paired_ci: paired rows,
    whole weeks resampled, N_BOOT draws, generator seeded with SEED)."""
    wide = paired_differences(m[m.controller.isin([a, b])], "market_value_usd")
    d = (wide[a] - wide[b]).to_numpy(dtype=float)
    lo, hi = cluster_boot(d, wide["week"].to_numpy(), np.random.default_rng(SEED))
    return float(d.mean()), float(lo), float(hi)


def main():
    rows, pairs = [], []
    for name, sfx in TRACES:
        f = E9 / f"metrics_20seed{sfx}.csv"
        if not f.exists():
            print(f"(not yet collected: {f.name})")
            continue
        m = pd.read_csv(f)
        for c in ("B2", "B3", "B4"):
            g = m[m.controller == c]
            rows.append({"trace": name, "participant": c,
                         "mv": g.market_value_usd.mean(), "committed": g.sum_q_kW.mean(),
                         "calls": int(g.n_obligations.sum()),
                         "failures_in_domain": int(g.n_fail_clean_in_box.sum()),
                         "episodes_in_safety_set": int(g.n_safety_episodes_in_safe_box.sum()),
                         "delivery_ratio": g.delivery_ratio.mean(),
                         "viol_day_seeds": int((g.T_viol_K > 1e-9).sum()),
                         "viol_max_K": g.T_viol_K.max(), "day_seeds": len(g)})
        d, lo, hi = paired(m, "B4", "B3")
        pairs.append({"trace": name, "B4_minus_B3": d, "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(E9 / "e9_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(E9 / "e9_paired.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(out.round(3).to_string(index=False))
        print(pd.DataFrame(pairs).round(3).to_string(index=False))
    b4 = out[out.participant == "B4"].set_index("trace")
    if "Seren 2023" in b4.index:
        for ref in ("PAI 2020", "PAI 2020, 46 days"):
            if ref not in b4.index:
                continue
            for col in ("mv", "committed"):
                r = (b4.loc["Seren 2023", col] / b4.loc[ref, col] - 1
                     if b4.loc[ref, col] else float("nan"))
                print(f"Seren vs {ref}, B4 {col}: {r:+.1%}")


if __name__ == "__main__":
    main()
