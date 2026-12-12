"""Revision E4 regression gate: the causal and perfect-foresight endpoints of the
price ladder must reproduce the submitted Table 7 and Table 8 files exactly.

    python experiments/rev_E4_gate.py [<run dir>] [<reference dir>]

Defaults: run dir results/revision_r1/runs (where run_revision.sh writes),
reference dir results/phase6 (the submitted replay, unchanged by every revision
run). Compares metrics_20seed, main_table and obligations of the ENCORE design
point for both endpoints, byte for byte after normalizing line endings, and exits
non-zero on the first difference, so the ladder does not proceed.
"""

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEMS = ("metrics_20seed", "main_table", "obligations")
SUFFIXES = ("_jobaware_eps03_aci_sel", "_jobaware_eps03_aci_sel_perfectpx")


def digest(f: Path) -> str:
    return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "revision_r1" / "runs"
    ref = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "results" / "phase6"
    bad = 0
    for sfx in SUFFIXES:
        for stem in STEMS:
            a, b = run / f"{stem}{sfx}.csv", ref / f"{stem}{sfx}.csv"
            if not a.exists():
                print(f"MISSING {a}")
                bad += 1
                continue
            same = digest(a) == digest(b)
            print(f"{'SAME' if same else 'DIFF'} {a.name} sha256={digest(a)[:16]}")
            bad += 0 if same else 1
    print("E4 gate:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
