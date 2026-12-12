# Dew-point forecast lead time — the number behind one sentence of Section 5.1 (written before the fetch)

2026-12-10 23:45. Research-side code review R4 (R1-04): the replay's dew-point input is Open-Meteo `dew_point_2m_previous_day1`, the value forecast about 24 h before each hour; for hours after 10:00 that model run is issued after the 10:00 offer deadline, while the method states the offer is fixed at the deadline. The submission's construction is kept (GUIDE red line; all numbers stay comparable). Section 5.1 will say so in one sentence and give its size:

> "…the value forecast about 24 h before each hour, which for the hours after 10:00 comes from a model run issued after the offer deadline; the run issued two days ahead, available at the deadline for every hour, has a residual standard deviation of X K at this site against Y K."

X and Y are computed by `experiments/rev_dew_lead.py` over the same 2024 hours as `data/weather/kiah_dew_forecast_2024.csv` (KIAH, 2024-01-19 → 2024-12-31), from `dew_point_2m_previous_day2` (fetched now) and `dew_point_2m_previous_day1` (on disk), both against the same ASOS observations. The sentence is written whatever X is.
