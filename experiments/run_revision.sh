#!/usr/bin/env bash
# APEN-D-26-20356 revision r1: the runs behind results/revision_r1/<E#>/.
#
# Every run was pre-registered before it started, and every run listed here is
# reported. The eleven
# construction knobs are those of run_reported.sh, unchanged; each run adds only
# the knob that defines its experiment, and every such knob tags the files it
# writes. ENCORE_REVISION=1 sends every file of the replay script to
# results/revision_r1/runs/ (results/phase6, the submitted replay, is never
# written) and adds the selected configurations to run-level manifest names.
# The runs of record were executed in separate git worktrees with the default
# destination and collected with experiments/rev_collect.py; the files are the
# same, only the directory differs. Run from here, each experiment ends with
# rev_collect.py reading results/revision_r1/runs/ (`runs`), so the
# post-processors read the files this invocation just wrote.
#
#   bash experiments/run_revision.sh E1|E2|E3|E4|E5|E6|E7|E8|E9|all
#
# The runs inside one experiment are independent and were executed as parallel
# processes; the order below is the order of record, not a dependency.
set -euo pipefail
cd "$(dirname "$0")/.."

export ENCORE_CALIB=aci
export ENCORE_GAMMA_SEL=0.2
export ENCORE_NBLOCKS=6
export ENCORE_EXACT_ROWS=1
export ENCORE_LOWER_FACE=1
export ENCORE_SUBSTEPS=4
export ENCORE_CT_ALLOWANCE_K=0.05
export ENCORE_DEW_SET=8.0
export ENCORE_PRICE_MODE=causal
export ENCORE_PRICE_SCALE=1.0
export ENCORE_BACKOFF=1.0
export ENCORE_REVISION=1

WHAT="${1:-all}"
case "$WHAT" in
  E1|E2|E3|E4|E5|E6|E7|E8|E9|all) ;;
  *) echo "unknown selector: $WHAT" >&2; exit 2 ;;
esac
want() { [ "$WHAT" = "all" ] || [ "$WHAT" = "$1" ]; }

if want E1; then   # R2.4: every week of 2024, 20 seeds (tag _yr)
  ENCORE_ALL_WEEKS=1 ENCORE_CONFIGS=jobaware_eps03 python experiments/phase6_F2_table.py
  python experiments/rev_collect.py E1 runs '_*_yr'
fi

if want E2; then   # R2.4: every week of 2025, 20 seeds (tag _yr2025); data: fetch_ercot_prices.py
  # (ENCORE_FETCH_YEARS=2025,2026) and fetch_kiah_weather_2025_2026.py
  ENCORE_ALL_WEEKS=1 ENCORE_MARKET_YEAR=2025 ENCORE_CONFIGS=jobaware_eps03 \
    python experiments/phase6_F2_table.py
  python experiments/rev_collect.py E2 runs '_*_yr2025'
fi

if want E3; then   # R2.2: ECRS rules, one-hour product, both delivery budgets
  CAL=results/revision_r1/E3/ercot_ecrs_releases_2024.csv
  # A1: the recorded 2024 ECRS releases, at their start hours, ten 2024 weeks
  ENCORE_D_MIN=60 ENCORE_ACT_CALENDAR="$CAL" ENCORE_CALL_METRICS=1 ENCORE_DUMP_OFFERS=1 \
    python experiments/phase6_F2_table.py
  # A2: Bernoulli calls at three frequencies, ten 2024 weeks
  for pa in 0.02 0.05 0.15; do
    ENCORE_D_MIN=60 ENCORE_P_ACT="$pa" ENCORE_CALL_METRICS=1 ENCORE_DUMP_OFFERS=1 \
      python experiments/phase6_F2_table.py
  done
  # B: the first RTC+B year, Bernoulli calls, one process per delivery budget
  for cfg in jobaware_eps03 jobaware_eps01; do
    for pa in 0.02 0.05 0.15; do
      ENCORE_PERIOD=2025-12-05:2026-11-30 ENCORE_D_MIN=60 ENCORE_P_ACT="$pa" \
        ENCORE_CALL_METRICS=1 ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS="$cfg" \
        python experiments/phase6_F2_table.py
    done
  done
  # Added runs (JUDGMENT.md amendment of 02:02): the same configurations with the
  # cooling power held at or above the pre-call reading minus 1.5 times the offer
  # (tag _cap1p5); A1 had no call and is not rerun. The runs of record were split
  # by seed set (ENCORE_SEED_SET, halves or quarters of the 20 seeds) after the
  # 02:30 reboot and merged
  # with experiments/rev_merge_seeds.py, which matches the unsplit run to 5.7e-14
  # (results/revision_r1/merge_check.txt).
  for cfg in jobaware_eps03 jobaware_eps01; do
    for pa in 0.02 0.05 0.15; do
      ENCORE_RESP_CAP=1.5 ENCORE_D_MIN=60 ENCORE_P_ACT="$pa" \
        ENCORE_CALL_METRICS=1 ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS="$cfg" \
        python experiments/phase6_F2_table.py
      ENCORE_RESP_CAP=1.5 ENCORE_PERIOD=2025-12-05:2026-11-30 ENCORE_D_MIN=60 \
        ENCORE_P_ACT="$pa" ENCORE_CALL_METRICS=1 ENCORE_DUMP_OFFERS=1 \
        ENCORE_CONFIGS="$cfg" python experiments/phase6_F2_table.py
    done
  done
  python experiments/rev_collect.py E3 runs '_*_d60_*'
  python experiments/rev_E3_summary.py   # e3_summary.csv, e3_exposure.csv
  python experiments/rev_E3_pooled.py    # e3_pooled.csv
  python experiments/rev_E3_minoffer.py  # e3_minoffer.csv
  python experiments/rev_E3_table.py     # Table tab:ecrs rows
fi

if want E4; then   # R2.6: six price information sets, offers dumped for the overlap
  # the two endpoints first; they must reproduce the submitted Table 7 and 8 files
  for m in causal perfect; do
    ENCORE_PRICE_MODE="$m" ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py
  done
  python experiments/rev_collect.py E4 runs _jobaware_eps03_aci_sel '_*perfectpx'
  python experiments/rev_E4_gate.py      # exits non-zero (set -e) on any difference
  for m in noise10 noise25 noise50 persist; do
    ENCORE_PRICE_MODE="$m" ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS=jobaware_eps03 \
      python experiments/phase6_F2_table.py
  done
  python experiments/rev_collect.py E4 runs '_*px'
fi

if want E5; then   # R2.3, R2.7: break-even points from the frozen 20-seed ledger
  python experiments/rev_E5_breakeven.py
  # per price level (Table tab:pricescale columns), from the 20-seed scaled replays
  # that experiments/run_reported.sh writes (E8 amendment 2026-12-12)
  python experiments/rev_E5_pricescale.py
fi

if want E6; then   # R2.7: risk-budget grid at 20 seeds, one process per admissible point
  for pt in 0.01:0.1 0.01:0.3 0.01:0.5 0.05:0.1 0.05:0.3 0.05:0.5 0.10:0.3 0.10:0.5 0.01:0.05; do
    ENCORE_PARETO_SEEDS=20 ENCORE_EPS_SAFE_GRID="${pt%%:*}" ENCORE_EPS_DEL_GRID="${pt##*:}" \
      python experiments/phase16_risk_pareto.py
  done
  python experiments/rev_E6_collect.py   # one row per point, registered order
fi

if want E7; then   # R1.1: chilled-water tank (envelope sweep; 30 MJ/K closed loop)
  python experiments/rev_E7_cold_storage.py
  ENCORE_C_TANK_MJK=30 ENCORE_CONFIGS=jobaware_eps03 python experiments/phase6_F2_table.py
  # D1: the same tank with the fallback gain held at the base design (tag _tank30kb)
  ENCORE_C_TANK_MJK=30 ENCORE_TANK_KEEP_GAIN=1 ENCORE_CONFIGS=jobaware_eps03 \
    python experiments/phase6_F2_table.py
  # D2: the same tank with the selection offset off (tag _aci_tank30)
  ENCORE_C_TANK_MJK=30 ENCORE_GAMMA_SEL=0.0 ENCORE_CONFIGS=jobaware_eps03 \
    python experiments/phase6_F2_table.py
  python experiments/rev_collect.py E7 runs '_*tank30*'
fi

if want E8; then   # R1.4b: the no-dehumidification hall at 20 seeds (tag _nodry)
  ENCORE_DEW_SET=inf ENCORE_CONFIGS=jobaware_eps03 python experiments/phase6_F2_table.py
  python experiments/rev_collect.py E8 runs '_*_nodry'
  # Amendment 2026-12-12 (owner D22): the price-level sweep at 20 seeds is the
  # robustness block of experiments/run_reported.sh (tags _px0p25 ... _px4).
fi

if want E9; then   # R1.2b: AcmeTrace Seren 2023 measured server power vs PAI, same forecast
  python experiments/preprocess_acme_seren.py
  ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS=pai_clim_eps03 python experiments/phase6_F2_table.py
  ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS=seren_clim_eps03 python experiments/phase6_F2_table.py
  # control added in JUDGMENT.md at 01:17: PAI on the same 46 usable days
  ENCORE_DUMP_OFFERS=1 ENCORE_CONFIGS=paitrim_clim_eps03 python experiments/phase6_F2_table.py
  python experiments/rev_collect.py E9 runs '_*_clim_eps03_aci_sel'
  python experiments/rev_E9_envelope_marker.py
fi
