# ENCORE artifact

Code, configuration, and experiment scripts behind *Certified envelopes for
cooling-side flexibility: day-ahead offering of liquid-cooled AI data-center
thermal inertia in electricity markets*.

Every number in the manuscript is produced by a script listed below. The
mapping runs the other way too: if a table or figure is not in the table at the
bottom of this file, it is not in the paper.

## Environment

```
python >= 3.11                           # matches pyproject.toml
pip install -r requirements.txt          # numpy, scipy, pandas, matplotlib, PyMuPDF
```

The reported numbers were produced on Python 3.11.4 with numpy 2.2.6 and scipy
1.17.1; `requirements.txt` records both the lower bound each API needs and the
version each result was produced under. The envelope and recourse problems are
linear programs solved by `scipy.optimize.linprog` with the HiGHS backend, and no
solver license is needed.

## Reproducing what the paper reports

```
python -m pytest -q                       # runs on what ships, no inputs needed
python tools/freshness_check.py           # no result file predates the code that writes it
bash experiments/run_reported.sh          # every reported number, hours (needs the inputs)
bash experiments/run_reported.sh main     # the headline replay only
```

The first two commands need nothing but this bundle. The suite reports `418
passed` and six failures in `test_price_forecast.py`, which reads the price
record; placing the inputs as `data/DATA_REQUEST.md` describes clears those and
is also what `run_reported.sh` needs.

`tools/numbers_check.py` is included for reading rather than for running. Its
registry is the machine-readable map from every number the paper states to the
result file and the expression that produce it, which is the quickest way to go
from a claim to the artifact behind it. Running it needs `paper_apen/`, the
manuscript source, which is not part of this bundle.

`run_reported.sh` sets each of the eleven `ENCORE_*` variables that change a
result, so the construction does not depend on the shell it is launched from.
`make figures` is a narrower target that regenerates the Phase-6 figures under
whatever construction is currently exported, which is useful while iterating and
is not how the paper's numbers were produced.

## Data

Three public sources. None is redistributed here, and each script fails with an
explicit message naming the file it wants if the download is missing.

| Source | What it supplies | Where it goes |
|---|---|---|
| Alibaba PAI GPU cluster trace | workload heat residuals | `data/traces/` |
| Open-Meteo previous-runs API, IEM ASOS archive | day-ahead dew-point forecasts and observations, four sites | `data/weather/` |
| ERCOT public market reports | DAM and RTM settlement point prices, ancillary-service clearing prices | `data/ercot/` |

Acquisition scripts:

```
python experiments/preprocess_alibaba_trace.py      # workload
python experiments/fetch_ercot_prices.py            # prices
python experiments/fetch_nwp_dew.py                 # Houston forecast residuals
python experiments/fetch_multiclimate_dew.py        # all four sites, forecasts
python experiments/fetch_multiclimate_asos.py       # all four sites, observations
python experiments/build_jobaware_forecast.py       # job-aware day-ahead forecast
```

## Reproducing the manuscript

One configuration produces every reported number.

```
export ENCORE_CALIB=aci ENCORE_EXACT_ROWS=1 ENCORE_GAMMA_SEL=0.2 ENCORE_NBLOCKS=6
export ENCORE_LOWER_FACE=1 ENCORE_SUBSTEPS=4 ENCORE_DEW_SET=8.0
export ENCORE_PRICE_MODE=causal
bash experiments/run_final.sh
```

Each variable names one modelling choice, and each can be turned off on its own,
so what it contributes is measurable rather than asserted.

| Variable | What it selects | Turning it off |
|---|---|---|
| `ENCORE_CALIB` | conformal construction: `knn`, `mondrian`, `aci`, `aci_raw` | `knn` is the first submission's |
| `ENCORE_EXACT_ROWS` | per-row support tightening in place of summed componentwise margins | `0` |
| `ENCORE_GAMMA_SEL` | step size of the committed-hour selection offset | `0.0` |
| `ENCORE_NBLOCKS` | hour-of-day strata | `1` pools all hours |
| `ENCORE_LOWER_FACE` | the two downward faces of the disturbance set | `0` pins the set at zero from below |
| `ENCORE_SUBSTEPS` | rows holding the temperature limits between control samples | `0` bounds the samples only |
| `ENCORE_CT_ALLOWANCE_K` | continuous-time allowance on those limits [K] | `0` |
| `ENCORE_DEW_SET` | hall dew-point setpoint [degC] | a large value leaves the hall at the outdoor dew point |
| `ENCORE_PRICE_MODE` | prices the offering rule may read, `causal` or `perfect` | `perfect` hands it the delivery day's own prices |

Setting `ENCORE_CALIB=knn ENCORE_EXACT_ROWS=0 ENCORE_LOWER_FACE=0
ENCORE_SUBSTEPS=0 ENCORE_CT_ALLOWANCE_K=0 ENCORE_DEW_SET=99
ENCORE_PRICE_MODE=perfect` reproduces the behaviour of the first submission,
which is why the earlier arms remain runnable and their outputs keep their own
filenames.

Outputs carry the configuration in their names, so runs coexist rather than
overwrite. A run under the configuration above writes `*_aci_sel.*`.

## Tests

```
python -m pytest -q
```

The suite proves rather than asserts in the places where that is possible. The
row-support margins are checked against an explicit linear program over eight row
shapes, the conformal sets are checked for partition independence and for the
documented behaviour when the requested rank does not exist, and the rainflow
counter is checked against the ASTM E1049 worked example and against the
invariant that a repeating history must count its full peak-to-valley swing.
Both adaptive recursions are pinned to the projected identity their propositions
telescope, per stratum and on the day-level path the replay actually drives, so
the residual each bound carries is a recorded quantity rather than an assumed
one. A further gate reads every artifact the manuscript quotes against the code
that writes it and fails on any that predates its own dependencies.

## What produces what

Table and figure numbers refer to the manuscript. Scripts are under
`experiments/`.

| Paper object | Script | Result files |
|---|---|---|
| Fig. 4, exact deliverable-set slices | `phase2_envelope_geometry.py` | `results/phase2/` |
| Fig. 5, offer against product duration | `phase1_duration.py`, `paper_ae_figures.py` | `results/phase1/` |
| Fig. 6, envelope on measured records | `phase6_F1_context.py` | `results/phase6/F1_*` |
| Table 4, plant parameters | `config/plant.yaml`, calibrated by `phase0_supply_sweep.py` | `results/phase0/` |
| Table 5, dehumidification trade-off | `phase15_humidity.py` | `results/phase15/` |
| Fig. 7, weekly market value | `phase6_F2_table.py`, `paper_ae_figures.py` | `results/phase6/metrics_20seed_*` |
| Table 6, closed-loop market performance | `phase6_F2_table.py`, `main_baseline_runs.py` | `results/phase6/main_table_*`, `mainline_b7b8_*` |
| Fig. 8, value against excursion | `phase6_F2_table.py` | `results/phase6/F2_portfolio_*` |
| Fig. 9, closed-loop traces | `phase4_one_day.py` | `results/phase4/` |
| Table 7, premise accounting | `phase6_F2_table.py` | `results/phase6/certificate_validity_*` |
| Table 8, joint risk-budget grid | `phase16_risk_pareto.py` | `results/phase16/risk_pareto_*` |
| Table 9, premise-enforced settlement | `phase14_premise_enforced.py` | `results/phase14/` |
| Table 10, adversarial stress days | `phase6_stress.py` | `results/phase6/stress_*` |
| Table 11, component ablations | `paper_revision_experiments.py` | `results/phase6/revision_ablation_*` |
| Table 12, envelope-level sensitivity | `paper_revision_experiments.py` | `results/phase6/revision_sensitivity_*` |
| Table 13, product-duration sweep | `phase11_duration_revenue.py` | `results/phase11/` |
| Table 14, conformal coverage | `phase12_stratified_coverage.py` | `results/phase12/` |
| Table 15, four climates | `phase17_multiclimate.py` | `results/phase17/` |
| Table 16, workload volatility | `phase20_scale_volatility.py` | `results/phase20/volatility_sweep_*` |
| Campus scale, in the same section | `phase20_scale_volatility.py` | `results/phase20/portfolio_scale_*` |
| Table 17, lifetime accounting | `phase19_lifetime.py` | `results/phase19/` |
| Table 18, four offer rules head to head | `phase18_r26_baselines.py` | `results/phase18/` |
| Fig. 10, degradation-cost supply curve | `phase6_F3_cdeg.py` | `results/phase6/F3_cdeg_*` |
| Actuator realizability check, and the pump draw the meter books | `phase15b_realization.py` | `results/phase15b/` |
| Size and runtime of the activation-time solve | `phase16b_activation_lp.py` | `results/phase6/activation_lp_timing.json` |
| What the intra-step rows buy, on the envelope's own boundary | `phase2b_intrastep.py` | `results/phase2/intrastep_ablation.json` |
| Drift between the fit and the held-out block | `phase12b_block_drift.py` | `results/phase12/block_drift.json` |
| Calibration records a stratum holds, and the counts a level needs | `phase12c_calibration_sizes.py` | `results/phase12/calibration_sizes.json` |
| Plant-model validation | `phase10_model_validation.py` | `results/phase10/` |
| Time-step refinement of the reported peak | `phase21_time_resolution.py` | `results/phase21/` |
| Price-level sweep | `phase22_price_scale.py`, over `phase6_F2_table.py` runs at `ENCORE_PRICE_SCALE` | `results/phase22/` |
| Day-ahead price forecast used by the offering rule | `src/encore/data/price_forecast.py` | selected on 2023, see the module |
| Every figure the manuscript includes | `paper_figures.py` (day trace, duration sweep), `paper_ae_figures.py` (the rest) | `results/phase6/`, `paper_apen/figs/` |

## Library layout

```
src/encore/
  envelope/     deliverable-set geometry, exact reachability, support functions
  tighten/      conformal calibration (k-NN, Mondrian, adaptive), tube margins
  market/       offering problem, settlement, baselines (DRO, two-stage stochastic)
  plant/        thermal dynamics, psychrometrics, power maps, cyclic fatigue
  control/      certified fallback policy and the max-offer solve
  data/         loaders for the three public sources, residual pools
  utils/        provenance manifests, statistics, plotting style
```

Every result directory carries a `provenance_*.json` written at run time with the
git hash, the configuration hash, the seed, and the library versions the numbers
were produced under.
