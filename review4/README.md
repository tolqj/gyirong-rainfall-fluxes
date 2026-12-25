# Flux availability and paired comparisons

## Which hours enter the comparison?

[Event follow-up](event_followup.csv) starts after the last wet hour. Follow-up stops at the next positive or missing precipitation record. A censoring time of 73 indicates complete follow-up through hour 72.

The 48 events yielded 1,552 [daylight observations](post_opportunities.csv) before flux screening. Twelve fell in October. Of the 1,164 hours with acceptable H and LE measurements, four lacked three valid dry references. The remaining 1,160 hours had 5,746 matches to 1,154 distinct dry times.

[Candidate pairs](candidate_pairs.csv) lists all 33,795 potential matches before screening. Each dry reference is within 30 days in the same year and local hour, with no precipitation at that hour or during the preceding 72 hours. A missing precipitation record breaks the dry sequence. Both fluxes must pass quality control at both times. We selected the nearest three to five eligible dates, favouring the earlier date in a tie.

[Table S19](Table_S19.csv) reports coverage for each time window. Count unique dry times **after** selecting the window. The same dry observation can occur in several windows. [Seasonal coverage](seasonal_availability.csv) restricts both dates to May–September. Its 1,154 valid post-rainfall hours and the 1,154 distinct selected dry hours above are different sets.

## What changes when the sample is held fixed?

[Paired hours](paired_hours.csv) includes 1,104 hours across 43 events with at least three matches in both windows. The flag `both_baselines_delayed` identifies 648 hours in 42 events with both calendar and weather baselines. The calendar difference uses the mean of dry observations. The weather-adjusted difference uses the fitted dry-weather estimate.

[Table S21](Table_S21.csv) averages [event means](paired_event_means.csv) with equal weights. Each comparison uses the same 2,000 draws for both fluxes and all alternatives. The script starts a new random stream with seed 20261109 and processes the window comparison first. It resamples event-end blocks within year and preserves the original annual event shares. Block numbers are the integer part of day of year divided by 14, counting 1 January as day 1. The 95% intervals condition on the selected matches and fitted predictions. Endpoints can differ slightly from the main estimates because the draw sequences differ.

## Site data

[Soil water](daylight_soil_water.csv) summarises measurements at 0.1 m with a quality flag of zero. It covers all 6,128 daylight hours in the three main seasons, irrespective of flux quality.

[Terrain statistics](local_terrain.csv) describe the 16 km square used for Figure 1c. The [elevation archive](https://www.ncdc.ac.cn/portal/emergency/download_emer_data/68be3002-a5ca-49e8-a94a-7c58c58f1d66) is separate from the station observations. The raster is excluded. The recorded hash identifies the local 12.5 m grid in EPSG:32645. With Rasterio 1.5.2 installed, run `python review4/check_terrain.py GRID.tif` from the repository root to compare a compatible grid. A different grid produces a comparison only.
