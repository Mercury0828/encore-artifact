"""Revision E4 (R2.6) — the price-forecast ladder, summarized as pre-registered.

Reads from results/revision_r1/E4/ (filled by rev_collect.py) the metrics and the
hourly-offer dumps of the six information sets and writes e4_summary.csv: market
value, committed depth, delivery ratio (mean of day-seeds, as in the main table),
the certificate columns, the deepest excursion, and the overlap of ENCORE's
committed hours with the perfect-foresight hours (Jaccard index per day-seed,
averaged over every day-seed of the run; 1 = the same hours, including a day-seed
on which neither commits any hour).
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E4 = REPO / "results" / "revision_r1" / "E4"
MODES = [("perfect", "_perfectpx"), ("noise10", "_noise10px"), ("noise25", "_noise25px"),
         ("noise50", "_noise50px"), ("persist", "_persistpx"), ("causal", "")]
BASE = "_jobaware_eps03_aci_sel"


def hours(df: pd.DataFrame) -> pd.Series:
    d = df[df.q_B4_kW > 0]
    return d.groupby(["date", "seed"])["hour"].apply(frozenset)


def main():
    perf = hours(pd.read_csv(E4 / f"offers_hourly{BASE}_perfectpx.csv"))
    rows = []
    for name, tag in MODES:
        m = pd.read_csv(E4 / f"metrics_20seed{BASE}{tag}.csv")
        b4 = m[m.controller == "B4"]
        h = hours(pd.read_csv(E4 / f"offers_hourly{BASE}{tag}.csv"))
        # every day-seed of the run, as registered (E4/JUDGMENT.md): a day-seed on
        # which neither information set commits an hour has the same (empty) hours
        keys = sorted(set(zip(b4["date"], b4["seed"])))
        assert set(perf.index) | set(h.index) <= set(keys)
        jac = []
        for k in keys:
            a, b = perf.get(k, frozenset()), h.get(k, frozenset())
            u = a | b
            jac.append(1.0 if not u else len(a & b) / len(u))
        rows.append({"information_set": name, "mv": b4.market_value_usd.mean(),
                     "committed": b4.sum_q_kW.mean(),
                     "delivery_ratio": b4.delivery_ratio.mean(),
                     "cib": int(b4.n_fail_clean_in_box.sum()),
                     "isb": int(b4.n_safety_episodes_in_safe_box.sum()),
                     "viol_max_K": b4.T_viol_K.max(),
                     "overlap_with_perfect": float(np.mean(jac)),
                     "overlap_day_seeds": len(keys)})
    out = pd.DataFrame(rows)
    out.to_csv(E4 / "e4_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
