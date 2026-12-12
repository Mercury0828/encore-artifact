# data/

The inputs are public. They are not redistributed in this bundle, except the
derived Seren series below; place each file at the path below. Every derived file is written by the script named in the last
column, and each acquisition script writes a `provenance_*.json` manifest beside
the files it creates.

## Market prices (ERCOT)

| File | Content | Source and route | Script |
|---|---|---|---|
| `ercot/dam_spp_hb_houston_2023_2024.csv`, `ercot/dam_spp_hb_houston_2025_2026.csv` | day-ahead settlement point prices, hub HB_HOUSTON, hourly | ERCOT market information system, through `gridstatus` | `experiments/fetch_ercot_prices.py` |
| `ercot/rtm_spp_hb_houston_2023_2024.csv`, `ercot/rtm_spp_hb_houston_2025_2026.csv` | real-time settlement point prices, hub HB_HOUSTON, 15-minute | same | same |
| `ercot/as_mcpc_2023_2024.csv`, `ercot/as_mcpc_2025_2026.csv` | day-ahead ancillary-service clearing prices (ECRS, and RRS before ECRS existed) | same | same |

The hours at which ERCOT released ECRS to economic dispatch in 2024, used as one
call model of the ECRS assessment, are listed with their sources (ERCOT System
Operations Updates) in `results/revision_r1/E3/ercot_ecrs_releases_2024.csv`.

## Weather

| File | Content | Source and route | Script |
|---|---|---|---|
| `weather/kiah_asos_2023_2024.csv`, `weather/kiah_asos_2025_2026.csv` | hourly air temperature and dew point, Houston Intercontinental (IAH) | Iowa Environmental Mesonet ASOS archive | 2023–2024: download with the query of `experiments/fetch_multiclimate_asos.py` for station IAH; 2025–2026: `experiments/fetch_kiah_weather_2025_2026.py` |
| `weather/kiah_dew_forecast_2024.csv`, `weather/kiah_dew_forecast_2025_2026.csv` | archived numerical-weather-prediction dew point (`dew_point_2m_previous_day1`) joined with the observation | Open-Meteo previous-runs API | `experiments/fetch_nwp_dew.py`, `experiments/fetch_kiah_weather_2025_2026.py` |
| `weather/kiah_dew_forecast_day2_2024.csv` | the same forecast issued one day earlier (`previous_day2`) | Open-Meteo previous-runs API | `experiments/rev_dew_lead.py` |
| `weather/{kden,kmia,kphx}_asos_2024.csv` | hourly observations at Denver, Miami and Phoenix | Iowa Environmental Mesonet ASOS archive | `experiments/fetch_multiclimate_asos.py` |
| `weather/{kden,kmia,kphx}_dew_forecast_2024.csv` | archived dew-point forecasts at the same sites | Open-Meteo previous-runs API | `experiments/fetch_multiclimate_dew.py` |

## Workload traces

| File | Content | Source and route | Script |
|---|---|---|---|
| `traces/alibaba2020/pai_{instance,sensor,machine_metric,machine_spec}*.tar.gz` | Alibaba PAI GPU cluster trace (2020) | github.com/alibaba/clusterdata, `cluster-trace-gpu-v2020` | download |
| `traces/alibaba2020/hall_profile_5min.csv` | the trace summed per worker and mapped to a 1 MW hall, 5-minute | derived | `experiments/preprocess_alibaba_trace.py` |
| `traces/alibaba2020/jobaware_residuals.npz` | residuals of the job-aware day-ahead forecast | derived | `experiments/build_jobaware_forecast.py` |
| `traces/acme2023_seren/hall_profile_5min.csv` (included) | measured GPU-server input power of the Seren cluster (16 May – 8 August 2023), aggregated to five minutes and scaled to a 1 MW hall | AcmeTrace (Shanghai AI Laboratory, CC BY 4.0), Hugging Face dataset `Qinghao/AcmeTrace`, files `data/utilization/ipmi/GPU_AB_Power.csv` and `GPU_C_Power.csv`, streamed (nothing raw is stored) | `experiments/preprocess_acme_seren.py` |
| `traces/google2019a/instance_usage-*.parquet.gz` | Google Borg trace (2019, cell a), four shards | public Google Cloud Storage bucket `clusterdata_2019_a` | download |
| `traces/google2019a/hall_profile_5min.csv` | the shards summed and mapped to a 1 MW hall, 5-minute | derived | `experiments/preprocess_google_trace.py` |

The PAI and Seren clocks are relative to the start of each trace. The replay
pairs trace hours with market hours by index, as the manuscript describes.
