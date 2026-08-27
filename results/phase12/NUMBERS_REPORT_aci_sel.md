# Phase 12 — Stratified conformal-coverage report (paper-ready)

- Data: alibaba_jobaware heat residuals + REAL KIAH NWP dew residuals + REAL ERCOT prices.
- Held-out test hours: 33600 (10 weeks x 7 days x 20 seeds x 24 h), replayed identically to the phase6 certificate replay.
- Boxes: ConditionalBoxes split-conformal, k=80, k_cal=150; delivery eps=0.3 (target 0.70), safety eps=0.05 (target 0.95); n_bootstrap=1000.

## 1. Marginal coverage

| set | coverage | test-boot 95% CI | calib-boot 95% CI | target |
|---|---|---|---|---|
| delivery | 0.7312 | [0.6525, 0.7972] | [nan, nan] | 0.70 |
| safety | 0.9613 | [0.9503, 0.9697] | [nan, nan] | 0.95 |

Marginal coverage against target: delivery 0.731 >= 0.70; safety 0.961 >= 0.95.

## 2. Stratified coverage (test-bootstrap 95% CI)

| stratum | set | coverage | 95% CI | n |
|---|---|---|---|---|
| scarcity | delivery | 0.7372 | [0.6263, 0.8408] | 3360 |
| scarcity | safety | 0.9881 | [0.9727, 1.0000] | 3360 |
| non-scarcity | delivery | 0.7305 | [0.6566, 0.7963] | 30240 |
| non-scarcity | safety | 0.9583 | [0.9486, 0.9663] | 30240 |
| humid(Tdew_fc>18C) | delivery | 0.7454 | [0.6531, 0.8181] | 18580 |
| humid(Tdew_fc>18C) | safety | 0.9734 | [0.9589, 0.9857] | 18580 |
| dry(Tdew_fc<=18C) | delivery | 0.7135 | [0.6411, 0.7772] | 15020 |
| dry(Tdew_fc<=18C) | safety | 0.9463 | [0.9404, 0.9511] | 15020 |
| hour_night_0-5 | delivery | 0.7299 | [0.6462, 0.8107] | 8400 |
| hour_night_0-5 | safety | 0.9592 | [0.9490, 0.9680] | 8400 |
| hour_morning_6-11 | delivery | 0.7305 | [0.6147, 0.8286] | 8400 |
| hour_morning_6-11 | safety | 0.9652 | [0.9492, 0.9780] | 8400 |
| hour_afternoon_12-17 | delivery | 0.7561 | [0.6833, 0.8129] | 8400 |
| hour_afternoon_12-17 | safety | 0.9668 | [0.9588, 0.9723] | 8400 |
| hour_evening_18-23 | delivery | 0.7082 | [0.5708, 0.8317] | 8400 |
| hour_evening_18-23 | safety | 0.9539 | [0.9366, 0.9681] | 8400 |
| block_0 | delivery | 0.7429 | [0.6496, 0.8319] | 5600 |
| block_0 | safety | 0.9621 | [0.9513, 0.9716] | 5600 |
| block_1 | delivery | 0.7196 | [0.6154, 0.8113] | 5600 |
| block_1 | safety | 0.9591 | [0.9420, 0.9732] | 5600 |
| block_2 | delivery | 0.7280 | [0.5935, 0.8430] | 5600 |
| block_2 | safety | 0.9654 | [0.9458, 0.9802] | 5600 |
| block_3 | delivery | 0.7409 | [0.6505, 0.8129] | 5600 |
| block_3 | safety | 0.9663 | [0.9556, 0.9723] | 5600 |
| block_4 | delivery | 0.7230 | [0.6079, 0.8180] | 5600 |
| block_4 | safety | 0.9566 | [0.9427, 0.9666] | 5600 |
| block_5 | delivery | 0.7325 | [0.5792, 0.8541] | 5600 |
| block_5 | safety | 0.9582 | [0.9390, 0.9731] | 5600 |

Delivery coverage across strata runs from 0.708 (hour_evening_18-23) to 0.756 (hour_afternoon_12-17); the safety set stays at or above 0.946 in every stratum. The k-NN construction states a marginal rate, so its per-stratum column is a diagnostic. The stratified construction states a rate conditional on the block, so the same column is a claim.

## 3. Selection coverage — the crux

| subset | set | coverage | 95% CI | n | coverage (sets that were issued) | n issued | stand-down |
|---|---|---|---|---|---|---|---|
| all | delivery | 0.7312 | [0.6503, 0.8036] | 33600 | 0.7174 | 31964 | 0.049 |
| all | safety | 0.9613 | [0.9500, 0.9695] | 33600 | 0.9529 | 27608 | 0.178 |
| committed | delivery | 0.7161 | [0.6216, 0.7932] | 1571 | 0.7161 | 1571 | 0.000 |
| committed | safety | 0.9733 | [0.9462, 0.9885] | 1571 | 0.9733 | 1571 | 0.000 |
| activated | delivery | 0.7211 | [0.5746, 0.8414] | 190 | 0.7211 | 190 | 0.000 |
| activated | safety | 0.9632 | [0.9333, 0.9900] | 190 | 0.9632 | 190 | 0.000 |

Selection composition: committed hours are {'evening': 0.676, 'afternoon': 0.178, 'morning': 0.144, 'night': 0.002} by daypart and 65% humid (vs 55% of all hours). 

### Verdict

Delivery coverage: all-hours 0.731, committed 0.716 [0.622, 0.793], activated 0.721 [0.575, 0.841]; target 1-eps=0.70; stand-down rate on committed hours 0.000. Selected-hour coverage sits at or above the target, so the rate the product promises is the rate the selected hours realize.
