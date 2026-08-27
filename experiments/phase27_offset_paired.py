"""Phase 27 -- is the selection offset doing anything, on the unit that varies.

Table 12's intervals resample whole trace days, because the held-out block is
384 hours drawn from 16 days and the replay draws those days many times over.
Sixteen independent units is not many, so each construction's own interval is
wide and the two overlap. That is the right interval for the question "what is
this construction's rate", and it is the wrong interval for the question "does
the offset change the rate", because the two constructions are scored on the
same sixteen days and most of the width is shared between them.

This computes the paired statistic instead. For each trace day, the committed
hours that drew that day are scored under both constructions, and the bootstrap
resamples days rather than hours. The difference is what the design question
asks about, and pairing removes the day-to-day variation both arms share.

Outputs: results/phase12/offset_paired.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd

OUT = REPO / "results" / "phase12"
SEED = 20260610
B = 20000


def committed(tag):
    d = pd.read_csv(OUT / f"test_points{tag}.csv")
    return d[d["committed"]]


def per_day(df, col):
    """Hits and count per trace day, so a day can be resampled as one unit."""
    g = df.groupby("trace_day")[col]
    return g.sum().astype(float), g.size().astype(float)


def paired_ci(a, b, col="in_del", seed=SEED, n_boot=B):
    """Bootstrap the difference in rate, resampling trace days with replacement.

    Both arms contribute the same resampled day, which is what makes the
    interval paired. A day that appears in one arm and not the other would
    break the pairing, so the day index is the intersection.
    """
    sa, na = per_day(a, col)
    sb, nb = per_day(b, col)
    days = sorted(set(sa.index) & set(sb.index))
    sa, na = sa[days].to_numpy(), na[days].to_numpy()
    sb, nb = sb[days].to_numpy(), nb[days].to_numpy()
    m = len(days)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, m, size=(n_boot, m))
    ra = sa[pick].sum(axis=1) / na[pick].sum(axis=1)
    rb = sb[pick].sum(axis=1) / nb[pick].sum(axis=1)
    d = ra - rb
    return {
        "rate_with": float(sa.sum() / na.sum()),
        "rate_without": float(sb.sum() / nb.sum()),
        "diff": float(sa.sum() / na.sum() - sb.sum() / nb.sum()),
        "diff_ci_lo": float(np.percentile(d, 2.5)),
        "diff_ci_hi": float(np.percentile(d, 97.5)),
        "excludes_zero": bool(np.percentile(d, 2.5) > 0
                              or np.percentile(d, 97.5) < 0),
        "n_trace_days": int(m),
    }


def main():
    with_off = committed("_aci_sel")
    without = committed("_aci")
    out = {
        "delivery": paired_ci(with_off, without, "in_del"),
        "safety": paired_ci(with_off, without, "in_safe"),
        "n_committed_with_offset": int(len(with_off)),
        "n_committed_without_offset": int(len(without)),
        "n_boot": B,
        "unit": "trace day, paired across the two constructions",
    }
    (OUT / "offset_paired.json").write_text(json.dumps(out, indent=2))
    for k in ("delivery", "safety"):
        r = out[k]
        print(f"{k:9} with {r['rate_with']:.4f}  without {r['rate_without']:.4f}  "
              f"diff {r['diff']:+.4f} [{r['diff_ci_lo']:+.4f}, {r['diff_ci_hi']:+.4f}]  "
              f"excludes zero: {r['excludes_zero']}")
    print("wrote", OUT / "offset_paired.json")


if __name__ == "__main__":
    main()
