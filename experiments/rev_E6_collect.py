"""Revision E6 (R2.7) — assemble the 20-seed risk-budget grid of record.

    python experiments/rev_E6_collect.py [<phase16 results dir>]

Reads the risk_pareto file of each registered point (results/revision_r1/E6/
JUDGMENT.md and its amendment: the eight admissible points of Table S2, then
(0.01, 0.05)), checks that each file holds exactly one row and that the row is
its own point, copies the files and their manifests into results/revision_r1/E6/,
and writes the rows in the registered order to risk_pareto_grid_20seed.csv with
the source files' sha256 in e6_collect.json. Any missing or malformed point stops
the script.
"""

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
E6 = REPO / "results" / "revision_r1" / "E6"
POINTS = [(0.01, 0.1), (0.01, 0.3), (0.01, 0.5), (0.05, 0.1), (0.05, 0.3),
          (0.05, 0.5), (0.10, 0.3), (0.10, 0.5), (0.01, 0.05)]


def tag(es: float, ed: float) -> str:
    return f"_aci_sel_es{es:g}_ed{ed:g}".replace(".", "p")


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "phase16"
    E6.mkdir(parents=True, exist_ok=True)
    rows, files = [], {}
    for es, ed in POINTS:
        f = src / f"risk_pareto{tag(es, ed)}.csv"
        d = pd.read_csv(f)
        if len(d) != 1:
            raise SystemExit(f"{f.name}: {len(d)} rows, expected 1")
        r = d.iloc[0]
        if d.isna().any(axis=None):
            raise SystemExit(f"{f.name}: empty cell in {list(d.columns[d.isna().any()])}")
        if not (math.isclose(float(r.eps_safe), es, abs_tol=1e-12)
                and math.isclose(float(r.eps_del), ed, abs_tol=1e-12)):
            raise SystemExit(f"{f.name}: row is ({r.eps_safe}, {r.eps_del}), expected ({es}, {ed})")
        rows.append(d)
        files[f.name] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        shutil.copy2(f, E6 / f.name)
        man = src / f"provenance_phase16{tag(es, ed)}.json"
        if man.exists():
            shutil.copy2(man, E6 / man.name)
    grid = pd.concat(rows, ignore_index=True)
    grid.to_csv(E6 / "risk_pareto_grid_20seed.csv", index=False)
    (E6 / "e6_collect.json").write_text(json.dumps(
        {"source_dir": str(src), "points": POINTS, "sha256_lf": files}, indent=1),
        encoding="utf-8")
    print(grid.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
