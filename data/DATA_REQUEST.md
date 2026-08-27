# DATA_REQUEST — exact file list for Phases 3–6 (guide §9)

Owner downloads (or approves agent download where feasible); drop files under the paths
given; everything in `data/` stays gitignored. Update `data/README.md` rows on arrival.

## 1. ERCOT prices (Zone-2 data; C3 economics)

Source: ERCOT MIS public reports (https://www.ercot.com/mp/data-products). Two products,
full calendar years **2023 and 2024** (gives mild + humid-summer + scarcity days):

| # | Product | Report ID | What to grab | Drop at |
|---|---|---|---|---|
| 1 | DAM Settlement Point Prices | **NP4-190-CD** | monthly zips; we filter settlement point `HB_HOUSTON` | `data/ercot/dam_spp/` |
| 2 | DAM Ancillary Service Plan / MCPC (capacity prices: ECRS, RRS, REGUP, NSPIN) | **NP4-188-CD** | monthly zips, all hours | `data/ercot/dam_as_mcpc/` |
| 3 | (optional, Phase 5+ settlement realism) RTM Settlement Point Prices, 15-min | **NP6-785-CD** | `HB_HOUSTON` only | `data/ercot/rtm_spp/` |

Note: π^cap proxy = a short-duration AS price series (ECRS MCPC preferred); model stays
stylized per guide 2.3 — no ECRS rule text enters the formulation.

## 2. Houston weather / dew point (KIAH)

Source: Iowa Environmental Mesonet ASOS download
(https://mesonet.agron.iastate.edu/request/download.phtml), network **TX_ASOS**,
station **IAH (Houston Intercontinental)**:

- Variables: `tmpf, dwpf, relh` (we convert to °C), **hourly**, 2023-01-01 → 2024-12-31,
  UTC timestamps, CSV, missing as blank.
- Drop at `data/weather/kiah_asos_2023_2024.csv`.
- Agent can fetch this one itself (single CSV GET) on your OK — say the word.

## 3. GPU / IT heat traces

Either of (preference: both, Alibaba primary):

| Trace | Source | Files | Drop at |
|---|---|---|---|
| Alibaba GPU cluster 2020 | github.com/alibaba/clusterdata → cluster-trace-gpu-v2020 | `pai_group_tag_table`, `pai_task_table`, `pai_sensor_table` (the utilization/power-relevant tables) | `data/traces/alibaba2020/` |
| Azure LLM inference 2023/24 | github.com/Azure/AzurePublicDataset | `AzureLLMInferenceTrace_*.csv` (code + conv) | `data/traces/azure_llm/` |

Preprocessing (agent-side, Phase 3): utilization → power via affine GPU model, aggregate
to a 1 MW hall, per-5-min **mean and peak** series, burst-tail quantiles for the
synthetic overlays (replaces D-008's placeholder bursts).

## Until data lands

Phase 3 proceeds on a **seeded synthetic contextual ground truth** (so quantile-box
coverage is verifiable against a known distribution — methodologically cleaner for the
machinery tests); the k-NN conditional estimator refits on the real (c, w) records the
moment they arrive, no code changes.
