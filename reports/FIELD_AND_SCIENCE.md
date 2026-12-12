# What AquaCast can establish

## District reconstruction and model selection

The original LSTM checkpoint and its historical replay remain available. The second checkpoint was trained on earlier windows through 31 May 2023. Early stopping used June–December 2023. Temperature, rain, crop demand and district priors drive the reconstructed daily target. The district curve is a model output even on days with measured weather. Rain and temperature are blended station inputs. Gap-filled values remain identified in the source columns.

The five candidates are persistence, previous-season level, the change relative to the previous season, a training-only linear trend and the chronological LSTM. Horizon-specific validation RMSE selects a provider, then a separate calibration period supplies the 90% absolute-error radius at rank ceil(0.90 × (n+1)), capped at the calibration sample size. Positive error means an overestimate of depth below ground. The same issue/target pairs are used for all five methods within each comparison. Sequences reserve the longest horizon, including in shorter-horizon tests.

| Outer evaluation | Selection period | Interval calibration | Subsequent evaluation targets |
|---|---|---|---|
| Fold 1 | Jan–Jun 2024 | Jul–Dec 2024 | 2025 |
| Fold 2 | 2024 | 2025 | Jan–2 Oct 2026 |

Each block excludes any issue date whose target falls beyond its boundary. Fold 2 can use older material that had become historical by its issue date. The raw periods were already available to the 2.0 research team. These are retrospective, nested temporal comparisons. Adjacent daily origins are correlated, and residuals can shift by season. Coverage near 100% can signal an unnecessarily wide interval. A new prospective holdout is still needed.

**Read the evidence.** model_scores.csv contains 90 rows, covering every district, horizon, model and fold. adaptive.json gives exact issue dates, target dates, sample counts, RMSE, MAE, signed bias, R², directional agreement, interval widths, coverage and artifact hashes. The latest selected intervals cover 83.2–100% of the reconstructed targets. At 90 days in Sangrur, the LSTM has 0.098 m RMSE and 94.6% coverage for a 0.401 m full width across 184 overlapping origins. Moga at 90 days has 83.2% coverage. Show both when discussing the 90% target. Fold 1 overcovers in every selected cell.

## Measured groundwater and external cross-check

The supplied India-WRIS groundwater workbooks contain 31 distinct station-date records across 10 station series, from 10 January 2021 to 1 January 2024. Several wells have just one or two observations. measured_wells.json lists dates, counts, depth ranges and exact-horizon pair counts. There are zero measured records in either outer evaluation period, hence no measured-well RMSE or independent interval coverage. An imported station CSV lets an adviser inspect dated readings. It does not retrain a district model.

The official May 2025 CGWB bulletin describes 27 monitoring sites in Sangrur, 32 in Ludhiana and 8 in Moga. It reports local variation, including very deep patches in Sangrur. Its district map and station counts cannot be treated as time-matched targets for our forecasts. The target districts lack an independently obtained daily series in this release. [Official bulletin, tables and map](https://gwdata.cgwb.gov.in/download/Bulletin/Punjab_Chandigarh-WL-Bulletin-Pre-monsoon2025.pdf)

## Data inventory and rights

data_inventory.json identifies every bundled data file by path, size and SHA-256. Spreadsheets include parsed timestamps, units and row counts. Adaptive and replay CSVs report dates, observed weather days and missing cells. GIS files without publisher metadata have explicitly unknown reuse terms. The public application uses the supplied original datasets. Confirm original redistribution terms before a broader commercial release. The district-centre forecast refresh uses Open-Meteo. User-supplied price histories can override all six crop valuations, with a separate direct maize quote option. Live mandi ingestion is pending. [Official mandi data catalog](https://www.data.gov.in/catalog/current-daily-price-various-commodities-various-markets-mandi)

## Field protocol

Ask the farmer what decision they must make and by when. Record baseline crops, irrigation hours, pump flow, depth measurement method, seasonal receipts, input expenses, buyer conditions, available cash and minimum reserve before showing the tool. Ask an adviser to verify crop suitability, calendar and parameter ranges for the actual plot. This is particularly important for cotton versus paddy in the illustrative Sangrur case. Take a dealer quote or a dated buyer offer, rerun the comparison and ask which assumption changes the decision. On the agreed date, record the action taken or the reason for deferral. Keep contact details outside the public repository and obtain permission before using quotes, village details or receipts in the pitch.

For forecast verification, register station ID, coordinates, aquifer/screen, depth datum, reading time and method. Freeze all forecasts and interval bounds before collection. Revisit the same well at each intended horizon. Compare forecast changes against measured changes, report missing visits and separate well-level transfer error from district reconstruction skill. For impact, measure pumping time and flow, harvested quantities, actual sales and costs for comparable periods. The blank pilot templates are included. No human responses, commitments or field savings were available.
