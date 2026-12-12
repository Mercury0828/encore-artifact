# ENCORE artifact (revised manuscript)

Code, configuration, experiment scripts and derived result files behind
*Certified envelopes for day-ahead cooling-side flexibility from liquid-cooled AI
data-center thermal inertia in electricity markets* (Applied Energy,
manuscript APEN-D-26-20356, revised version).

Every number in the manuscript and its Supplementary Material is produced by a
script listed below. The analyses of the first submission are reproduced by
`experiments/run_reported.sh`; the analyses added in the revision are reproduced by
`experiments/run_revision.sh`.

## Environment

```
python >= 3.11                           # matches pyproject.toml
pip install -r requirements.txt          # numpy, scipy, pandas, matplotlib, pyyaml, pytest
```

The reported numbers were produced on Python 3.11 with numpy 2.2.6 and scipy
1.17.1; `requirements.txt` records the lower bound each API needs and the version
each result was produced under. The envelope and recourse problems are linear
programs solved by `scipy.optimize.linprog` with the HiGHS backend, so no solver
license is needed.

## Checking and reproducing

```
python -m pytest -q                       # runs on what ships, no inputs needed
python tools/freshness_check.py           # no result file predates the code that writes it
bash experiments/run_reported.sh          # the analyses of the first submission (needs the inputs)
bash experiments/run_revision.sh all      # the analyses added in the revision (needs the inputs)
bash experiments/run_revision.sh E3       # one revision experiment, here the ECRS assessment
```

The tests that need the public inputs or the manuscript source skip themselves
when those are absent; the rest run on this bundle alone.

`tools/numbers_check.py` is the machine-readable map from every number the paper
states to the result file and the expression that produce it, which is the
quickest way to go from a claim to the file behind it. Running it needs the
manuscript source, which is not part of this bundle.

`run_reported.sh` sets each of the eleven `ENCORE_*` variables that change a
result, so the construction does not depend on the shell it is launched from.
`run_revision.sh` uses the same eleven settings and adds, per experiment, only the
variable that defines that experiment; every such variable is written into the
names of the files it produces, so runs coexist instead of overwriting each other.
The replays split by seed (`ENCORE_SEED_SET`) are merged with
`experiments/rev_merge_seeds.py` into the files an unsplit run writes, row for
row, and `experiments/rev_collect.py` collects each experiment into
`results/revision_r1/<experiment>/`.

## Data

The inputs are public and are not redistributed here, except the five-minute
hall-power series derived from the AcmeTrace Seren measurements (CC BY 4.0,
Shanghai AI Laboratory), which ships aggregated and rescaled under
`data/traces/acme2023_seren/`. Each script stops with a message naming the file it
needs when an input is missing. `data/README.md` lists
every file, its source and the script that fetches or derives it.

| Source | What it supplies | Where it goes |
|---|---|---|
| Alibaba PAI GPU cluster trace (2020) | workload heat residuals of the main replay | `data/traces/alibaba2020/` |
| AcmeTrace, Seren cluster (2023) | measured GPU-server power for the second workload | `data/traces/acme2023_seren/` |
| Google Borg trace (2019, cell a) | a second residual record for the volatility sweep | `data/traces/google2019a/` |
| IEM ASOS archive and Open-Meteo previous-runs API | dew-point observations and archived day-ahead forecasts, four sites | `data/weather/` |
| ERCOT public market reports | day-ahead and real-time settlement point prices, ancillary-service clearing prices, 2023–2026 | `data/ercot/` |

## The eleven construction variables

| Variable | Reported value | What it selects |
|---|---|---|
| `ENCORE_CALIB` | `aci` | conformal construction (`knn`, `mondrian`, `aci`) |
| `ENCORE_GAMMA_SEL` | `0.2` | step size of the committed-hour selection offset |
| `ENCORE_NBLOCKS` | `6` | hour-of-day strata of four hours |
| `ENCORE_EXACT_ROWS` | `1` | per-row support tightening |
| `ENCORE_LOWER_FACE` | `1` | the two downward faces of the disturbance set |
| `ENCORE_SUBSTEPS` | `4` | rows holding the temperature limits between control samples |
| `ENCORE_CT_ALLOWANCE_K` | `0.05` | continuous-time allowance on those limits [K] |
| `ENCORE_DEW_SET` | `8.0` | hall dew-point setpoint [°C] |
| `ENCORE_PRICE_MODE` | `causal` | prices the offering rule reads |
| `ENCORE_PRICE_SCALE` | `1.0` | multiplier on every market price |
| `ENCORE_BACKOFF` | `1.0` | fraction of the certified envelope an offer may reach |

Variables that define a revision experiment: `ENCORE_ALL_WEEKS` and
`ENCORE_MARKET_YEAR` (full-year replays), `ENCORE_PERIOD` (a date window),
`ENCORE_D_MIN`, `ENCORE_P_ACT`, `ENCORE_RESP_CAP` and `ENCORE_ACT_CALENDAR` (the
one-hour ECRS product, its call model and the response limit),
`ENCORE_PRICE_MODE=perfect|noise10|noise25|noise50|persist` (price information
sets), `ENCORE_PRICE_SCALE` (price level), `ENCORE_C_TANK_MJK` and
`ENCORE_TANK_KEEP_GAIN` (chilled-water tank), `ENCORE_CONFIGS` (which workload
and forecast), and `ENCORE_SEEDS` / `ENCORE_SEED_SET` (seed count and seed sets).

## What produces what

Numbers refer to the revised manuscript (Table, Fig.) and its Supplementary
Material (Table S, Fig. S). Scripts are under `experiments/`.

| Paper object | Script | Result files |
|---|---|---|
| Fig. 4, one week of the measured inputs | `rev_figB_inputs.py` | inputs under `data/`; figure in the manuscript source |
| Table 5, plant parameters | `config/plant.yaml`, calibrated by `phase0_supply_sweep.py` | `results/phase0/` |
| Fig. 6, exact deliverable-set slices | `phase2_envelope_geometry.py`, `rev_envelope_nominal.py`, `paper_ae_figures.py` | `results/phase2/`, `results/revision_r1/figs/envelope_nominal.json` |
| Fig. 7, offer against product duration | `phase1_duration.py`, `paper_ae_figures.py` | `results/phase1/` |
| Fig. 8, envelope on measured records | `phase6_F1_context.py`, `rev_E9_envelope_marker.py`, `paper_ae_figures.py` | `results/phase6/F1_*`, `results/revision_r1/E9/` |
| Table 7, dehumidification trade-off | `phase15_humidity.py`, `phase26_drying_economics.py` | `results/phase15/` |
| Table 8, closed-loop market performance | `phase6_F2_table.py`, `main_baseline_runs.py`, `rev_table7.py` | `results/phase6/metrics_20seed_*`, `main_table_*`, `mainline_b7b8_*` |
| Fig. 9, weekly market value | `phase6_F2_table.py`, `paper_ae_figures.py` | `results/phase6/metrics_20seed_*` |
| Fig. 10, value against hotspot excursion | `phase6_F2_table.py`, `paper_ae_figures.py` | `results/phase6/F2_portfolio_*` |
| Fig. 11, the replay's highest-value day | `paper_ae_figures.py` | `results/revision_r1/figs/day_trace_summary.json` |
| Table 9, the two clauses on held-out hours | `phase6_F2_table.py`, `phase14_premise_enforced.py` | `results/phase6/obligations_*`, `certificate_validity_*`, `results/phase14/` |
| Break-even costs (Section 6.3) | `rev_E5_breakeven.py`, `rev_E5_pricescale.py`, `rev_E12_breakeven.py` | `results/revision_r1/E5/`, `results/revision_r1/E1/e12_breakeven.csv` |
| Table 10, the replays of 2024 and 2025 | `run_revision.sh E1`, `E2`; `rev_E12_summary.py`, `rev_E12_table.py`, `rev_E12_start_err.py`, `rev_E12_modeA.py` | `results/revision_r1/E1/`, `E2/` |
| Table 11, price information sets | `run_revision.sh E4`; `rev_E4_gate.py`, `rev_E4_summary.py` | `results/revision_r1/E4/` |
| Table 12, the one-hour product under ECRS rules | `run_revision.sh E3`; `rev_E3_summary.py`, `rev_E3_pooled.py`, `rev_E3_minoffer.py`, `rev_E3_table.py` | `results/revision_r1/E3/` |
| Fig. 12, risk levels | `run_revision.sh E6` (`phase16_risk_pareto.py` at 20 seeds); `rev_E6_collect.py`, `rev_fig_risklevels.py` | `results/revision_r1/E6/` |
| Second workload trace, Seren 2023 (Section 6.6) | `preprocess_acme_seren.py`; `run_revision.sh E9`; `rev_E9_summary.py`, `rev_E9_table.py` | `results/revision_r1/E9/` |
| Table S1, populations behind each headline result | the experiments it lists | as listed in the table |
| Table S2, premise-enforced operation | `phase14_premise_enforced.py` | `results/phase14/` |
| Table S3, conformal coverage | `phase12_stratified_coverage.py` | `results/phase12/` |
| Table S4, selection offsets and clips | `phase6_F2_table.py`, `phase31_sweep_tables.py` | `results/phase6/certificate_validity_*` |
| Table S5, premise accounting | `phase6_F2_table.py` | `results/phase6/obligations_*` |
| Table S6, settlement decomposition | `phase28_decomposition.py` | `results/phase6/metrics_20seed_*` |
| Table S7, risk-budget grid | `run_revision.sh E6`; `phase30_pareto_table.py` | `results/revision_r1/E6/`, `results/phase16/` |
| Table S8, adversarial stress days | `phase6_stress.py` | `results/phase6/stress_*` |
| Tables S9 and S10, ablations and envelope sensitivity | `paper_revision_experiments.py` | `results/phase6/revision_ablation_*`, `revision_sensitivity_*` |
| Tables S11 and S12, chilled-water tank | `run_revision.sh E7`; `rev_E7_cold_storage.py`, `rev_E7_diag.py` | `results/revision_r1/E7/` |
| Table S13, identification range | `phase24_param_robust.py` | `results/phase24/` |
| Table S14, plant limits | `phase23_plant_limits.py` | `results/phase23/` |
| Table S15, product duration | `phase11_duration_revenue.py` | `results/phase11/` |
| Table S16, four climates | `phase17_multiclimate.py` | `results/phase17/` |
| Table S17, workload volatility and campus scale | `phase20_scale_volatility.py` | `results/phase20/` |
| Table S18, price level (20 seeds) | `run_reported.sh` (price-level block), `phase22_price_scale.py`, `rev_E5_pricescale.py` | `results/phase22/`, `results/phase6/*_px*`, `results/revision_r1/E8/` |
| Table S19, workload traces | `run_revision.sh E9`; `rev_E9_table.py` | `results/revision_r1/E9/` |
| Table S20, lifetime accounting | `phase19_lifetime.py` | `results/phase19/` |
| Fig. S1, degradation-cost supply curve | `phase6_F3_cdeg.py`, `paper_ae_figures.py` | `results/phase6/F3_cdeg_*` |
| Table S21, four offer rules | `phase18_r26_baselines.py`, `phase29_r26_table.py` | `results/phase18/` |
| No-dehumidification hall at 20 seeds | `run_revision.sh E8` | `results/revision_r1/E8/` |
| Reproduction of the submitted replay | `run_E0.sh` | `results/revision_r1/E0/` |
| Day-ahead price forecast of the offering rule | `src/encore/data/price_forecast.py` | selected on 2023, see the module |

## Library layout

```
src/encore/
  envelope/     deliverable-set geometry, exact reachability, support functions
  tighten/      conformal calibration (k-NN, Mondrian, adaptive), tube margins
  market/       offering problem, settlement, baselines
  plant/        thermal dynamics, psychrometrics, power maps, cyclic fatigue
  control/      certified fallback policy and the max-offer solve
  data/         loaders for the public sources, residual pools, price forecasts
  utils/        provenance manifests, statistics, plotting style
```

Every result directory carries `provenance_*.json` manifests written at run time
with the git hash, the configuration hash, the seed and the library versions the
numbers were produced under.
