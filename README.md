# Heat fluxes after rainfall at Gyirong, Tibet

Jing Xia and Qiuling Wang · University of Emergency Management, Langfang, China

[Download the data and code (v1.0.0)](https://github.com/tolqj/gyirong-rainfall-fluxes/archive/refs/tags/v1.0.0.zip) · [File index](file_index.csv) · [Source observations](preprocessing/source_files.csv)

We compared daytime heat fluxes after rain with observations at the same hour on dry days at Gyirong (28.86° N, 85.29° E, 4140 m). The main sample covers May–September 2023–2025. Each difference is the observed flux minus the mean of its dry references. The estimates below give each eligible event equal weight.

| Hours since rain ended | Events | Matched hours | Sensible heat, H (W m⁻²) | Latent heat, LE (W m⁻²) |
| --- | ---: | ---: | ---: | ---: |
| 1–24 | 48 | 477 | −37.66 | +40.57 |
| 25–72 | 43 | 683 | −18.21 | +14.63 |

The two windows have different event counts. [Table S21](review4/Table_S21.csv) compares both windows for the same 43 events. [Main estimates](results/effect_summary.csv) include the conditional block bootstrap intervals. The differences describe one site and do not establish a causal effect of rain.

## Check the estimates

Extract the archive and open a terminal in the directory containing `replay.py`. With Python 3.12, these commands need only the standard library.

```sh
python -X utf8 replay.py --verify-only
python -X utf8 check_fluxes.py
```

The first command checks the archived files against [SHA256SUMS.txt](SHA256SUMS.txt). The second reads the hourly observations and 5,746 selected pairs, averages the differences within each event and then across events, and checks the four means above.

## Rebuild from the source tables

Use a fresh Python 3.12 environment. Run both commands in the same directory.

```sh
python -m pip install -r requirements.txt
python -X utf8 replay.py --from-raw
```

The script verifies the 24 original CSVs, aligns them by hour and checks every field against the archived input (49,545 rows, 46 fields). It then uses that verified input to reconstruct the analysis grid (32,025 hours), select events and references, fit the models and repeat the uncertainty analyses. Each run writes to a new directory under `runs/`. The archived results stay unchanged.

Omit `--from-raw` to start at the hourly input, or add `--no-figures` to skip Figures S1–S3. The script compares 60 result tables and flags differences in line endings separately. For numerical differences it checks the parsed values with relative tolerance 10⁻⁸ and absolute tolerance 10⁻⁹. All 60 tables matched byte for byte in the Windows validation run with Python 3.12.14 and the package versions in [requirements.txt](requirements.txt).

## Trace an observation

For event `2023_050410`, rain ended at 11:00 on 4 May 2023. At 12:00 the next day (lag 25 h), H was 119.14 W m⁻². The five dry observations at noon on 1, 2, 3, 7 and 9 May averaged 147.58 W m⁻². The resulting difference was −28.44 W m⁻². All times are UTC+8.

| Record | How to find it |
| --- | --- |
| [Event catalogue](results/event_catalog.csv) | Select `period = main` and `eligible = True`. Join on `event_id`. |
| [Post-rainfall hours](results/event_hourly.csv) | Find the event and lag. Match `time_local` to `case_time`. |
| [Selected dry observations](results/matched_control_links.csv) | Use `qc = 3` and 2023–2025 case dates. Look up each `control_time` in [the hourly data](data/). |
| [Candidate pairs](review4/candidate_pairs.csv) | The `decision` field records selection or the reason for exclusion. See [screening and paired comparisons](review4/README.md). |
| [Event means](results/event_window_effects.csv) | Each supported event contributes one mean per window, based on at least three matched hours. |
| [Data S1](revision/analysis_reuse/Data_S1_reference_reuse.csv) | Follow each dry time across events and calendar blocks. |
| [Data S2](revision/analysis_energy/Data_S2_event_support_and_weights.csv) | Compare event weights, observation counts and energy balance coverage. |

A blank flux denotes a missing or excluded observation. The main screen requires both H and LE to have quality flags 1–3. The comparisons for 2021–2022 and the incomplete 2026 season are separate. [Table S12 identifiers](frozen_identifiers.csv) distinguish the original files from the portable paths and formatted code in this release.

## Data sources

Ma, Y., Ma, W., Xie, Z., Wang, B., Chen, X. and Han, C. (2026). *Hourly Integrated Land–Atmosphere Interaction Observation Dataset for the High-Altitude Mountainous Region of Gyirong, Tibet (2021–2026).* National Tibetan Plateau Data Center, 27 August 2026. [DOI 10.11888/Atmos.tpdc.303600](https://doi.org/10.11888/Atmos.tpdc.303600) · [TPDC record](https://data.tpdc.ac.cn/en/data/5b09afd1-d11b-4150-a291-50f0484dddf1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [24 source tables](preprocessing/raw/) are unchanged. We removed missing-value codes, applied quality flags, aligned the records and derived the events, matches and statistics. When reusing the observations, credit the data authors and TPDC, link to the licence and describe any changes. The source DOI and licence refer to the observations. Associated studies listed by TPDC include [Xie et al. (2026)](https://doi.org/10.1007/s00376-026-6282-3) and [Wang et al. (2026)](https://doi.org/10.5194/essd-18-1147-2026).

The replay covers the flux analyses and supplementary plots. The separate terrain check requires an external elevation grid. See [site data](review4/README.md#site-data).
