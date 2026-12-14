# Groundwater validation · Finals 3.2

## Measured station study, 15 December 2026

The separate Punjab departmental archive yielded 183,526 six-hourly source records for the three districts. After duplicate and coordinate checks and a minimum of two distinct timestamps per station-day, the release contains 46,727 daily medians from 158 monitoring stations. Data acquisition reaches 13 December 2026. A station median is a measurement on that sensor’s recorded scale. Local pumping can affect it. Use data/station_daily.csv and reports/station_sources.json to reproduce the study.

**Datum and sign.** CGWB reports Punjab manual water depths in metres below local ground level. A larger positive depth is deeper water. The separate Punjab telemetry resource specifies metres and leaves the reduced-level-to-MSL field empty for every one of the 183,526 pilot-district rows. Both positive and negative native readings occur. Neither a universal sign nor a surveyed sensor-to-ground offset is documented. The public CGWB manual archive contains 602 pilot-district rows, 599 numeric readings, from 179 named wells through January 2024. The 2026 manual resource had zero pilot rows; there are no exact station-name matches or common dates to tie these manual readings to 2026 sensors. No absolute farm depth or elevation is inferred. Field readings and intake depths must use the same local ground reference. [CGWB statement on Punjab](https://sansad.in/getFile/annex/270/AU1848_5IF0GZ.pdf?source=pqars) · [NWIC state telemetry](https://nwdp.nwic.gov.in/en/dataset/ground-water-level-telemetry-hourly-punjab-ground-water-department)

**Protocol.** The point baseline holds the most recent station daily median constant. The magnitude of a same-station change is invariant to a constant offset and a reversal of sign. Origins are spaced 14 days apart from 1 January, with exact 30-, 60- and 90-day matches. A fixed hash assigns about one-quarter of station names to holdout. The remaining sites supply calibration residuals only where the target predates September. Held-out origins begin in September; their observations never determine the radius. The district/horizon radius is the order statistic at ceil(0.90 × (n+1)) of earlier absolute changes. The study includes 176 later station/horizon comparisons. A pair is not an independent farm or a prospective trial. No interval width was chosen from test coverage.

| District | days | Calibration pairs | Test pairs / sites | Coverage | Full width m | RMSE m | Interval score m |
|---|---|---|---|---|---|---|---|
| Sangrur | 30 | 575 | 45 / 11 | 95.6% | 2.22 | 0.52 | 2.80 |
| Ludhiana | 30 | 635 | 23 / 7 | 78.3% | 1.73 | 14.52 | 63.21 |
| Moga | 30 | 395 | 28 / 6 | 96.4% | 2.75 | 0.45 | 2.77 |
| Sangrur | 60 | 501 | 29 / 10 | 96.6% | 3.98 | 0.84 | 4.38 |
| Ludhiana | 60 | 521 | 16 / 6 | 81.2% | 3.27 | 1.21 | 5.50 |
| Moga | 60 | 342 | 16 / 6 | 100.0% | 5.15 | 0.70 | 5.15 |
| Sangrur | 90 | 407 | 8 / 8 | 100.0% | 5.52 | 0.79 | 5.52 |
| Ludhiana | 90 | 441 | 6 / 6 | 100.0% | 4.31 | 1.05 | 4.31 |
| Moga | 90 | 279 | 5 / 5 | 100.0% | 6.83 | 0.62 | 6.83 |

**Interpretation.** Sangrur 30-day coverage was 43/45 on 11 held-out stations. Ludhiana 30-day coverage was 18/23 and its 14.52 m persistence RMSE reflects a large excursion. Source anomalies remain in the test. All 90-day cells have eight or fewer test pairs. A few broad bands covering every case do not establish reliable 90% coverage. Nearby stations and overlapping dates share shocks. The interface withholds a current band for weak coverage, small validation samples or a reading over seven days old. These display thresholds are engineering rules. The station estimate has no demonstrated advantage over persistence because it is persistence. It is not evidence of improved district LSTM accuracy.

**Forecast clocks.** District replay is frozen on 2 October 2026. The 30- and 60-day targets elapsed on 1 November and 1 December; the 90-day target is 31 December and still originates in October. The station outlook uses a separate dated public sensor reading and native scale. Weather refresh changes atmospheric assumptions only. Raw-source highlights, hashes and retrieval URLs are in station_sources.json. To reproduce from the bundled daily data run python evaluate_station.py. To rebuild daily medians supply a directory containing telemetry, manual_prior and manual_latest CSVs and the matching NWIC resource JSON metadata under those base names.

## Archived 3.1 evaluation

**Decision boundary.** AquaCast can compare plausible farming plans. It cannot forecast the safe yield of a particular borewell. A farm-specific decision needs measured intake, groundwater depth, discharge, available pumping hours, recent operating drawdown and an adviser.

## Frozen external check

The original manual inventory still has 31 observations in 10 monitoring wells with zero eligible exact outer-fold pairs. We located a separate Punjab Ground Water Department six-hourly telemetry source on NWIC. The retrieved file contains 1,220,044 rows and includes observations through 12 December 2026 in all three districts. The release includes 1,093 source rows for the three test dates, daily matching protocol, raw-source hash and pair-level residuals. This newer archive does not update the district reconstruction ending 2 October 2026. [Punjab telemetry resource](https://nwdp.nwic.gov.in/en/dataset/ground-water-level-telemetry-hourly-punjab-ground-water-department/resource/bb91daa1-98e5-4870-ba07-f93806c8dbea)

We evaluated already frozen October district forecasts retrospectively. For each station we compared predicted district change with the station's observed change between exact dates. Count a station once per horizon. Use median within each day and exclude mixed-sign or nonnegative endpoints. Treat a more negative level as deeper and report reverse-sign sensitivity. The archive describes level in metres; its station datum and sign convention require publisher confirmation. Records from one origin and nearby wells are correlated.

| District | Horizon | Matched wells | Archived district interval covering wells | New district interval covering wells |
|---|---:|---:|---:|---:|
| Sangrur | 30 d | 34 | 11.8% | 0.0% |
| Sangrur | 60 d | 33 | 15.2% | 9.1% |
| Ludhiana | 30 d | 28 | 21.4% | 10.7% |
| Ludhiana | 60 d | 27 | 29.6% | 18.5% |
| Moga | 30 d | 21 | 19.0% | 4.8% |
| Moga | 60 d | 17 | 17.6% | 5.9% |

There are 160 well/horizon pairs across 88 unique wells. In Sangrur the 30-day conditional RMSE is 1.349 m versus persistence 1.448 m. Reversing the sign gives 1.593 m, worse than persistence. At 60 days the conditional errors are 1.498 m versus 1.773 m for persistence. The 90-day target of 31 December had not occurred at this audit. There is no prospective accuracy or field water-saving claim.

## District calibration

Five candidate methods compete on earlier reconstructed district data. Separate validation, calibration and later outer windows protect the test from model selection and residual fitting within each fold. Both original and chronological LSTM checkpoints are preserved. Calibration uses the finite-sample order statistic for a 90% target. The seasonal alternative takes neighbouring calendar dates (±45 days), with at least 35 calibration examples and a pooled fallback. Across 18 district/horizon/fold cells, entirely covered cells fell from 16 to 12. Equal-cell mean width moved from 0.4970 to 0.4628 m and mean interval score from 0.5052 to 0.4729 m. The development team already knew the earlier pooled results. This is a retrospective recalibration comparison; a fresh prospective block is needed.

The narrower interval improved the historical district score but **worsened transfer to individual wells** in all six observed cells. The app labels these bands as district-only. The pumping screen uses the larger district radius and an additional adverse change based on the 90th percentile of absolute measured changes in the district sample. It uses the weaker empirical coverage for the conservative branch; this stress statistic is an engineering planning assumption. It has no guaranteed probability of protecting a particular pump. Shallow remaining margin at low confidence triggers a stop and field check. A 2 m planning buffer is a declared heuristic, not a statutory or site-certified design margin.

## Reproduction

Run `python evaluate_intervals.py` and then `python evaluate_external.py` from the extracted source. See FIELD_PROTOCOL.md for exact selection rules, external_source.json for URL and hash, external_pairs.csv for each comparison and external_validation.json for RMSE, bias, MAE, both interval coverages and sensitivity. Run on CPU with the supplied checkpoints. Re-evaluate after a genuinely new issue date with inputs available at that date and record predictions before observing outcomes.
