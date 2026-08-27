# Phase 12 — Stratified conformal-coverage report (paper-ready)

- Data: alibaba_jobaware heat residuals + REAL KIAH NWP dew residuals + REAL ERCOT prices.
- Held-out test hours: 33600 (10 weeks x 7 days x 20 seeds x 24 h), replayed identically to the phase6 certificate replay.
- Boxes: ConditionalBoxes split-conformal, k=80, k_cal=150; delivery eps=0.3 (target 0.70), safety eps=0.05 (target 0.95); n_bootstrap=1000.

## 1. Marginal coverage

| set | coverage | test-boot 95% CI | calib-boot 95% CI | target |
|---|---|---|---|---|
| delivery | 0.6799 | [0.5614, 0.7827] | [0.7527, 0.8575] | 0.70 |
| safety | 0.9565 | [0.9040, 0.9861] | [0.9418, 0.9727] | 0.95 |

Marginal coverage against target: delivery 0.680 < 0.70; safety 0.957 >= 0.95.

## 2. Stratified coverage (test-bootstrap 95% CI)

| stratum | set | coverage | 95% CI | n |
|---|---|---|---|---|
| scarcity | delivery | 0.7193 | [0.5908, 0.8360] | 3360 |
| scarcity | safety | 0.9708 | [0.9200, 1.0000] | 3360 |
| non-scarcity | delivery | 0.6756 | [0.5604, 0.7863] | 30240 |
| non-scarcity | safety | 0.9550 | [0.9028, 0.9844] | 30240 |
| humid(Tdew_fc>18C) | delivery | 0.7171 | [0.5921, 0.8241] | 18580 |
| humid(Tdew_fc>18C) | safety | 0.9709 | [0.9190, 1.0000] | 18580 |
| dry(Tdew_fc<=18C) | delivery | 0.6340 | [0.5298, 0.7362] | 15020 |
| dry(Tdew_fc<=18C) | safety | 0.9388 | [0.8890, 0.9689] | 15020 |
| hour_night_0-5 | delivery | 0.8294 | [0.7206, 0.9192] | 8400 |
| hour_night_0-5 | safety | 0.9719 | [0.9394, 0.9898] | 8400 |
| hour_morning_6-11 | delivery | 0.6137 | [0.4116, 0.7959] | 8400 |
| hour_morning_6-11 | safety | 0.9469 | [0.8575, 0.9894] | 8400 |
| hour_afternoon_12-17 | delivery | 0.6226 | [0.4960, 0.7343] | 8400 |
| hour_afternoon_12-17 | safety | 0.9679 | [0.9103, 0.9949] | 8400 |
| hour_evening_18-23 | delivery | 0.6540 | [0.4612, 0.8237] | 8400 |
| hour_evening_18-23 | safety | 0.9395 | [0.8751, 0.9747] | 8400 |
| block_0 | delivery | 0.8812 | [0.7891, 0.9645] | 5600 |
| block_0 | safety | 0.9964 | [0.9952, 0.9976] | 5600 |
| block_1 | delivery | 0.6764 | [0.5008, 0.8321] | 5600 |
| block_1 | safety | 0.9348 | [0.8695, 0.9719] | 5600 |
| block_2 | delivery | 0.6070 | [0.3790, 0.8214] | 5600 |
| block_2 | safety | 0.9470 | [0.8470, 0.9976] | 5600 |
| block_3 | delivery | 0.6227 | [0.4627, 0.7785] | 5600 |
| block_3 | safety | 0.9625 | [0.8750, 1.0000] | 5600 |
| block_4 | delivery | 0.5295 | [0.3405, 0.7034] | 5600 |
| block_4 | safety | 0.9164 | [0.8065, 0.9684] | 5600 |
| block_5 | delivery | 0.7629 | [0.5846, 0.8923] | 5600 |
| block_5 | safety | 0.9821 | [0.9790, 0.9848] | 5600 |

Delivery coverage across strata runs from 0.529 (block_4) to 0.881 (block_0); the safety set stays at or above 0.916 in every stratum. The k-NN construction states a marginal rate, so its per-stratum column is a diagnostic. The stratified construction states a rate conditional on the block, so the same column is a claim.

## 3. Selection coverage — the crux

| subset | set | coverage | 95% CI | n | coverage (sets that were issued) | n issued | stand-down |
|---|---|---|---|---|---|---|---|
| all | delivery | 0.6799 | [0.5599, 0.7964] | 33600 | 0.6799 | 33600 | 0.000 |
| all | safety | 0.9565 | [0.9009, 0.9863] | 33600 | 0.9565 | 33600 | 0.000 |
| committed | delivery | 0.5907 | [0.4275, 0.7354] | 2260 | 0.5907 | 2260 | 0.000 |
| committed | safety | 0.9434 | [0.8593, 0.9884] | 2260 | 0.9434 | 2260 | 0.000 |
| activated | delivery | 0.5764 | [0.3879, 0.7665] | 314 | 0.5764 | 314 | 0.000 |
| activated | safety | 0.9268 | [0.8207, 0.9968] | 314 | 0.9268 | 314 | 0.000 |

Selection composition: committed hours are {'evening': 0.681, 'afternoon': 0.177, 'morning': 0.142} by daypart and 61% humid (vs 55% of all hours). 

### Verdict

Delivery coverage: all-hours 0.680, committed 0.591 [0.428, 0.735], activated 0.576 [0.388, 0.766]; target 1-eps=0.70; stand-down rate on committed hours 0.000. Selected-hour coverage is below the target in point estimate and its 95% interval covers the target, so the selected-hour rate is the number to quote and it is consistent with the promise.
