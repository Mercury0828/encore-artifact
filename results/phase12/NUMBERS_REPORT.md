# Phase 12 — Stratified conformal-coverage report (paper-ready)

- Data: alibaba_jobaware heat residuals + REAL KIAH NWP dew residuals + REAL ERCOT prices.
- Held-out test hours: 33600 (10 weeks x 7 days x 20 seeds x 24 h), replayed identically to the phase6 certificate replay.
- Boxes: ConditionalBoxes split-conformal, k=80, k_cal=150; delivery eps=0.3 (target 0.70), safety eps=0.05 (target 0.95); n_bootstrap=1000.

## 1. Marginal coverage

| set | coverage | test-boot 95% CI | calib-boot 95% CI | target |
|---|---|---|---|---|
| delivery | 0.8253 | [0.8214, 0.8292] | [0.7527, 0.8575] | 0.70 |
| safety | 0.9738 | [0.9721, 0.9754] | [0.9418, 0.9727] | 0.95 |

Marginal coverage against target: delivery 0.825 >= 0.70; safety 0.974 >= 0.95.

## 2. Stratified coverage (test-bootstrap 95% CI)

| stratum | set | coverage | 95% CI | n |
|---|---|---|---|---|
| scarcity | delivery | 0.8792 | [0.8682, 0.8890] | 3360 |
| scarcity | safety | 0.9875 | [0.9836, 0.9911] | 3360 |
| non-scarcity | delivery | 0.8193 | [0.8151, 0.8232] | 30240 |
| non-scarcity | safety | 0.9723 | [0.9704, 0.9742] | 30240 |
| humid(Tdew_fc>18C) | delivery | 0.8642 | [0.8593, 0.8688] | 18580 |
| humid(Tdew_fc>18C) | safety | 0.9872 | [0.9856, 0.9888] | 18580 |
| dry(Tdew_fc<=18C) | delivery | 0.7772 | [0.7708, 0.7839] | 15020 |
| dry(Tdew_fc<=18C) | safety | 0.9573 | [0.9539, 0.9602] | 15020 |
| hour_night_0-5 | delivery | 0.9371 | [0.9323, 0.9423] | 8400 |
| hour_night_0-5 | safety | 0.9952 | [0.9937, 0.9967] | 8400 |
| hour_morning_6-11 | delivery | 0.7451 | [0.7358, 0.7539] | 8400 |
| hour_morning_6-11 | safety | 0.9500 | [0.9451, 0.9546] | 8400 |
| hour_afternoon_12-17 | delivery | 0.8521 | [0.8445, 0.8596] | 8400 |
| hour_afternoon_12-17 | safety | 0.9905 | [0.9882, 0.9924] | 8400 |
| hour_evening_18-23 | delivery | 0.7667 | [0.7573, 0.7760] | 8400 |
| hour_evening_18-23 | safety | 0.9595 | [0.9554, 0.9637] | 8400 |
| block_0 | delivery | 0.9750 | [0.9709, 0.9789] | 5600 |
| block_0 | safety | 0.9964 | [0.9948, 0.9979] | 5600 |
| block_1 | delivery | 0.8113 | [0.8014, 0.8205] | 5600 |
| block_1 | safety | 0.9839 | [0.9804, 0.9871] | 5600 |
| block_2 | delivery | 0.7371 | [0.7248, 0.7479] | 5600 |
| block_2 | safety | 0.9375 | [0.9313, 0.9441] | 5600 |
| block_3 | delivery | 0.8788 | [0.8707, 0.8875] | 5600 |
| block_3 | safety | 1.0000 | [1.0000, 1.0000] | 5600 |
| block_4 | delivery | 0.7188 | [0.7075, 0.7307] | 5600 |
| block_4 | safety | 0.9571 | [0.9518, 0.9621] | 5600 |
| block_5 | delivery | 0.8307 | [0.8211, 0.8404] | 5600 |
| block_5 | safety | 0.9679 | [0.9629, 0.9723] | 5600 |

Delivery coverage across strata runs from 0.719 (block_4) to 0.975 (block_0); the safety set stays at or above 0.938 in every stratum. The k-NN construction states a marginal rate, so its per-stratum column is a diagnostic. The stratified construction states a rate conditional on the block, so the same column is a claim.

## 3. Selection coverage — the crux

| subset | set | coverage | 95% CI | n | coverage (sets that were issued) | n issued | stand-down |
|---|---|---|---|---|---|---|---|
| all | delivery | 0.8253 | [0.8211, 0.8292] | 33600 | 0.8253 | 33600 | 0.000 |
| all | safety | 0.9738 | [0.9721, 0.9756] | 33600 | 0.9738 | 33600 | 0.000 |
| committed | delivery | 0.7121 | [0.6922, 0.7345] | 2060 | 0.7121 | 2060 | 0.000 |
| committed | safety | 0.9650 | [0.9568, 0.9723] | 2060 | 0.9650 | 2060 | 0.000 |
| activated | delivery | 0.6826 | [0.6280, 0.7339] | 293 | 0.6826 | 293 | 0.000 |
| activated | safety | 0.9659 | [0.9420, 0.9863] | 293 | 0.9659 | 293 | 0.000 |

Selection composition: committed hours are {'evening': 0.738, 'afternoon': 0.146, 'morning': 0.117} by daypart and 63% humid (vs 55% of all hours). 

### Verdict

Delivery coverage: all-hours 0.825, committed 0.712 [0.692, 0.734], activated 0.683 [0.628, 0.734]; target 1-eps=0.70; stand-down rate on committed hours 0.000. Selected-hour coverage is below the target in point estimate and its 95% interval covers the target, so the selected-hour rate is the number to quote and it is consistent with the promise.
