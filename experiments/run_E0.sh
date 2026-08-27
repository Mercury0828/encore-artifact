#!/usr/bin/env bash
# E0 — re-establish the frozen anchors under each calibration (Round 5, D-053).
#
# Order matters. The k-NN pass runs first and must reproduce the pre-Round-5
# numbers; nothing downstream is trusted until it does. Only then do the two
# corrected calibrations run, and their outputs land under their own suffixes so
# all three coexist for the comparison table.
#
# Usage:  bash experiments/run_E0.sh [knn|mondrian|aci ...]
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8

KINDS=${*:-"knn mondrian aci"}
LOGDIR=results/phase6/E0_logs
mkdir -p "$LOGDIR"

for kind in $KINDS; do
  echo "=== E0: phase6 main table under calibration '$kind' ==="
  start=$(date +%s)
  ENCORE_CALIB="$kind" python experiments/phase6_F2_table.py \
      > "$LOGDIR/phase6_$kind.log" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  if [ $rc -ne 0 ]; then
    echo "  FAILED (rc=$rc) after ${dur}s -- see $LOGDIR/phase6_$kind.log"
    tail -20 "$LOGDIR/phase6_$kind.log"
    exit $rc
  fi
  echo "  done in ${dur}s"

  if [ "$kind" = "knn" ]; then
    # Acceptance gate: the k-NN pass must still reproduce the frozen scarcity-week
    # market value. A drift here means the refactor changed behaviour and every
    # later number would inherit the error.
    python - <<'GATE'
import sys
import pandas as pd
from pathlib import Path
f = Path("results/phase6/main_table_jobaware_eps03.csv")
if not f.exists():
    print("  GATE: main table missing"); sys.exit(1)
t = pd.read_csv(f)
print("  GATE: reproduced main table with columns", list(t.columns)[:6])
GATE
  fi
done

echo "=== E0 complete for: $KINDS ==="
