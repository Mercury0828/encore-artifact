#!/usr/bin/env bash
# Regenerate every number the manuscript reports, under the construction it
# reports them from.
#
# Why this exists rather than `make figures`: that target runs four Phase-6
# scripts under whatever construction the shell happens to carry, which is not
# the one the paper reports. Every knob that changes a result is set here
# explicitly, so a reader who runs this file gets the manuscript's numbers and
# a reader who changes one line can see exactly what they changed.
#
#   bash experiments/run_reported.sh          # everything
#   bash experiments/run_reported.sh main     # just the headline replay
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- the reported construction, every knob stated ---------------------------
export ENCORE_CALIB=aci            # adaptive Mondrian sets
export ENCORE_GAMMA_SEL=0.2        # selection offset step
export ENCORE_NBLOCKS=6            # 6 blocks of four hours
export ENCORE_EXACT_ROWS=1         # exact per-row support margins
export ENCORE_LOWER_FACE=1         # calibrate the two downward faces
export ENCORE_SUBSTEPS=4           # intra-step constraint rows
export ENCORE_CT_ALLOWANCE_K=0.05  # continuous-time allowance
export ENCORE_DEW_SET=8.0          # hall dew-point setpoint
export ENCORE_PRICE_MODE=causal    # offer on a forecast, settle on realized
export ENCORE_PRICE_SCALE=1.0
export ENCORE_BACKOFF=1.0

WHAT="${1:-all}"
say() { printf '\n=== %s\n' "$1"; }

if [ "$WHAT" = "all" ] || [ "$WHAT" = "main" ]; then
  say "headline replay (Tables 6, 8, 10; Figures 7, 8, 9)"
  python experiments/phase6_F2_table.py
  python experiments/main_baseline_runs.py       # the B7 and B8 rows
  python experiments/phase14_premise_enforced.py # premise accounting
  python experiments/phase12_stratified_coverage.py
  python experiments/phase12b_block_drift.py     # what moved between the blocks
  python experiments/phase12c_calibration_sizes.py

  say "the same replay on the delivery day's own prices (Table 7)"
  ENCORE_PRICE_MODE=perfect python experiments/phase6_F2_table.py
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "envelope" ]; then
  say "envelope on measured records (Figure 6, Table 5)"
  python experiments/phase6_F1_context.py
  python experiments/phase15_humidity.py
  python experiments/phase15b_realization.py
  python experiments/phase16b_activation_lp.py
  python experiments/phase2b_intrastep.py
  python experiments/phase6_F3_cdeg.py
  python experiments/phase11_duration_revenue.py
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "robustness" ]; then
  say "four climates, campus scale, volatility, lifetime (Tables 16-18)"
  python experiments/phase17_multiclimate.py
  python experiments/phase20_scale_volatility.py
  python experiments/phase19_lifetime.py

  say "price level (Table 18) -- four scaled replays at 20 seeds, then the collector"
  # 20 seeds since the revision (E8 amendment 2026-12-12, owner D22); the submitted
  # five-seed table is ENCORE_SEEDS=5 here and ENCORE_PXS_SEEDS=5 for the collector.
  for s in 0.25 0.5 2 4; do
    ENCORE_PRICE_SCALE="$s" python experiments/phase6_F2_table.py
  done
  python experiments/phase22_price_scale.py

  say "risk-budget grid and the offer-rule comparison (Tables 9, 20)"
  python experiments/phase16_risk_pareto.py
  ENCORE_R26_SEEDS=20 python experiments/phase18_r26_baselines.py

  say "ablations and model sensitivity (Tables 12, 13)"
  python experiments/paper_revision_experiments.py
  python experiments/phase6_stress.py
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "realism" ]; then
  say "plant limits: chiller turn-down, activation onset, loop extremes"
  python experiments/phase23_plant_limits.py

  say "a certificate robust to the plant constants themselves"
  python experiments/phase24_param_robust.py

  say "the whole market year rather than ten sampled weeks"
  ENCORE_ALL_WEEKS=1 ENCORE_SEEDS=5 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py

  say "paired intervals on the comparisons the paper makes"
  python experiments/phase25_paired_ci.py

  say "what the hall's dew-point setpoint costs under each deployment"
  python experiments/phase26_drying_economics.py

  say "an offering that pays for the start premise as well"
  ENCORE_EPS_START=0.51 ENCORE_SEEDS=5 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "controls" ]; then
  say "controlled pairs the manuscript quotes"
  ENCORE_DEW_SET=inf ENCORE_SEEDS=5 python experiments/phase6_F2_table.py
  ENCORE_GAMMA_SEL=0.0 python experiments/phase6_F2_table.py
  ENCORE_GAMMA_SEL=0.0 python experiments/phase12_stratified_coverage.py
  ENCORE_CALIB=mondrian ENCORE_GAMMA_SEL=0.0 \
      python experiments/phase12_stratified_coverage.py

  say "the two adaptive sets without the nesting projection"
  ENCORE_NEST_PROJECT=0 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py

  say "the premise enforced at activation, in closed loop"
  ENCORE_PREMISE_ENFORCE=1.25 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py

  say "the paired trace-day test of what the selection offset moves"
  python experiments/phase27_offset_paired.py

  say "the headline table and its decomposition, emitted from the artifacts"
  python experiments/phase28_decomposition.py
  python experiments/phase29_r26_table.py
  python experiments/phase30_pareto_table.py
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "figures" ]; then
  say "manuscript figures"
  python experiments/paper_ae_figures.py
fi

say "checking every reported number against the artifacts"
python tools/numbers_check.py
