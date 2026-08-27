# Phase 12 — Stratified conformal-coverage report (paper-ready)

- Data: alibaba_jobaware heat residuals + REAL KIAH NWP dew residuals + REAL ERCOT prices.
- Held-out test hours: 33600 (10 weeks x 7 days x 20 seeds x 24 h), replayed identically to the phase6 certificate replay.
- Boxes: ConditionalBoxes split-conformal, k=80, k_cal=150; delivery eps=0.3 (target 0.70), safety eps=0.05 (target 0.95); n_bootstrap=1000.

## 1. Marginal coverage

| set | coverage | test-boot 95% CI | calib-boot 95% CI | target |
|---|---|---|---|---|
| delivery | 0.6920 | [0.6041, 0.7661] | [nan, nan] | 0.70 |
| safety | 0.9490 | [0.9346, 0.9602] | [nan, nan] | 0.95 |

Marginal coverage against target: delivery 0.692 < 0.70; safety 0.949 < 0.95.

## 2. Stratified coverage (test-bootstrap 95% CI)

| stratum | set | coverage | 95% CI | n |
|---|---|---|---|---|
| scarcity | delivery | 0.7167 | [0.6019, 0.8235] | 3360 |
| scarcity | safety | 0.9869 | [0.9686, 1.0000] | 3360 |
| non-scarcity | delivery | 0.6893 | [0.6046, 0.7652] | 30240 |
| non-scarcity | safety | 0.9447 | [0.9315, 0.9559] | 30240 |
| humid(Tdew_fc>18C) | delivery | 0.7158 | [0.6103, 0.7987] | 18580 |
| humid(Tdew_fc>18C) | safety | 0.9651 | [0.9470, 0.9802] | 18580 |
| dry(Tdew_fc<=18C) | delivery | 0.6625 | [0.5826, 0.7351] | 15020 |
| dry(Tdew_fc<=18C) | safety | 0.9290 | [0.9203, 0.9362] | 15020 |
| hour_night_0-5 | delivery | 0.6833 | [0.5844, 0.7778] | 8400 |
| hour_night_0-5 | safety | 0.9443 | [0.9293, 0.9565] | 8400 |
| hour_morning_6-11 | delivery | 0.6954 | [0.5666, 0.8049] | 8400 |
| hour_morning_6-11 | safety | 0.9519 | [0.9282, 0.9695] | 8400 |
| hour_afternoon_12-17 | delivery | 0.7206 | [0.6374, 0.7861] | 8400 |
| hour_afternoon_12-17 | safety | 0.9570 | [0.9447, 0.9641] | 8400 |
| hour_evening_18-23 | delivery | 0.6687 | [0.5143, 0.8055] | 8400 |
| hour_evening_18-23 | safety | 0.9426 | [0.9223, 0.9587] | 8400 |
| block_0 | delivery | 0.6955 | [0.5886, 0.8004] | 5600 |
| block_0 | safety | 0.9475 | [0.9339, 0.9608] | 5600 |
| block_1 | delivery | 0.6784 | [0.5579, 0.7814] | 5600 |
| block_1 | safety | 0.9450 | [0.9234, 0.9628] | 5600 |
| block_2 | delivery | 0.6941 | [0.5367, 0.8272] | 5600 |
| block_2 | safety | 0.9518 | [0.9235, 0.9737] | 5600 |
| block_3 | delivery | 0.7005 | [0.5936, 0.7859] | 5600 |
| block_3 | safety | 0.9554 | [0.9389, 0.9643] | 5600 |
| block_4 | delivery | 0.6887 | [0.5597, 0.8005] | 5600 |
| block_4 | safety | 0.9463 | [0.9286, 0.9588] | 5600 |
| block_5 | delivery | 0.6946 | [0.5308, 0.8261] | 5600 |
| block_5 | safety | 0.9479 | [0.9270, 0.9640] | 5600 |

Delivery coverage across strata runs from 0.663 (dry(Tdew_fc<=18C)) to 0.721 (hour_afternoon_12-17); the safety set stays at or above 0.929 in every stratum. The k-NN construction states a marginal rate, so its per-stratum column is a diagnostic. The stratified construction states a rate conditional on the block, so the same column is a claim.

## 3. Selection coverage — the crux

| subset | set | coverage | 95% CI | n | coverage (sets that were issued) | n issued | stand-down |
|---|---|---|---|---|---|---|---|
| all | delivery | 0.6920 | [0.5997, 0.7728] | 33600 | 0.6885 | 33228 | 0.011 |
| all | safety | 0.9490 | [0.9338, 0.9600] | 33600 | 0.9449 | 31140 | 0.073 |
| committed | delivery | 0.6721 | [0.5303, 0.7912] | 1900 | 0.6721 | 1900 | 0.000 |
| committed | safety | 0.9616 | [0.9356, 0.9803] | 1900 | 0.9616 | 1900 | 0.000 |
| activated | delivery | 0.6818 | [0.5360, 0.8182] | 242 | 0.6818 | 242 | 0.000 |
| activated | safety | 0.9587 | [0.9258, 0.9908] | 242 | 0.9587 | 242 | 0.000 |

Selection composition: committed hours are {'evening': 0.671, 'afternoon': 0.183, 'morning': 0.142, 'night': 0.004} by daypart and 64% humid (vs 55% of all hours). 

### Verdict

Delivery coverage: all-hours 0.692, committed 0.672 [0.530, 0.791], activated 0.682 [0.536, 0.818]; target 1-eps=0.70; stand-down rate on committed hours 0.000. Selected-hour coverage is below the target in point estimate and its 95% interval covers the target, so the selected-hour rate is the number to quote and it is consistent with the promise.
