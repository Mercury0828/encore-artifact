#!/usr/bin/env bash
# Regenerate every number the manuscript reports, under one configuration.
#
#   calibration   stratified conformal with an adaptive level (ENCORE_CALIB=aci)
#   rows          exact per-row support functions (ENCORE_EXACT_ROWS=1)
#   selection     offset driven by committed-hour outcomes (ENCORE_GAMMA_SEL)
#
# Outputs carry the configuration in their filenames, so the earlier arms stay
# on disk and the comparison in FINDINGS_E0_threeway.md remains reproducible.
#
# Usage:  bash experiments/run_final.sh [stage ...]
#         bash experiments/run_final.sh            # every stage, in order
set -u

cd "$(dirname "$0")/.."

export PYTHONIOENCODING=utf-8
export ENCORE_CALIB="${ENCORE_CALIB:-aci}"
export ENCORE_EXACT_ROWS="${ENCORE_EXACT_ROWS:-1}"
export ENCORE_GAMMA_SEL="${ENCORE_GAMMA_SEL:-0.2}"
export ENCORE_NBLOCKS="${ENCORE_NBLOCKS:-6}"

LOG_DIR="results/_logs"
mkdir -p "$LOG_DIR"

run () {
  local name="$1"; shift
  local log="$LOG_DIR/${name}_${ENCORE_CALIB}.log"
  echo "=== $name  ->  $log"
  if python "experiments/${name}.py" > "$log" 2>&1; then
    echo "    ok"
  else
    echo "    FAILED (rc=$?), see $log"
    FAILURES="$FAILURES $name"
  fi
}

FAILURES=""

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  # Dependency order. phase20 resamples the per-seed output phase6 writes, so it
  # follows it; everything else is independent and could run in any order.
  STAGES=(phase0_supply_sweep phase10_model_validation
          phase1_duration phase2_envelope_geometry phase2_envelope_xval
          phase3_tightening phase4_one_day phase21_time_resolution
          phase15_humidity phase15b_realization
          phase6_F1_context phase6_F2_table phase6_F3_cdeg phase6_stress
          phase11_duration_revenue phase12_stratified_coverage
          phase13_cc_baseline phase14_premise_enforced
          phase16_risk_pareto phase17_multiclimate phase18_r26_baselines
          phase19_lifetime paper_revision_experiments main_baseline_runs
          phase20_scale_volatility phase22_price_scale
          # figures last: they replot the tables the stages above just wrote
          paper_figures paper_ae_figures)
fi

echo "calib=$ENCORE_CALIB exact_rows=$ENCORE_EXACT_ROWS gamma_sel=$ENCORE_GAMMA_SEL nblocks=$ENCORE_NBLOCKS"
echo "lower_face=${ENCORE_LOWER_FACE:-1} substeps=${ENCORE_SUBSTEPS:-4} dew_set=${ENCORE_DEW_SET:-16.0} price_mode=${ENCORE_PRICE_MODE:-causal}"
for st in "${STAGES[@]}"; do
  run "$st"
done
if [ -n "$FAILURES" ]; then
  # Saying "done" over a failed stage is how a reproduction script comes to
  # certify a result nobody produced.
  echo "INCOMPLETE: these stages failed:$FAILURES"
  exit 1
fi
echo "done"
