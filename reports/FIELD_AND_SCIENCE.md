# Scientific validation · AquaCast 3.1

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
