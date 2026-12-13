# AquaCast 3.0 release verification

Test environment: Windows x64, 13 December 2026. The source is a Streamlit app with four registered pages. The ZIP keeps both the submitted historical checkpoint and the chronological research checkpoint. The presentation is a separate artifact.

| Check | How it was exercised | Evidence |
|---|---|---|
| Scientific comparisons | Two outer blocks × three districts × three horizons × five approaches. Selection uses earlier RMSE; calibration and target periods are disjoint. | adaptive.json, model_scores.csv |
| Decision and numerical regressions | 19 unittest cases covering chronological cells and providers, pumping constraint reversal, soil and rain, stage coefficients, market quote units, crop areas, matching downside, EMI, subsidy delay, monthly balance and malformed imports. | unit-tests.txt, tests/test_release.py, tests/test_v3.py |
| Adverse financing and weather | Eleven variants of the same illustrative transition; individual failures are retained. | decision_stress.csv, audit_decisions.py |
| Farm to Phone | Load Farmer, analyze, apply, compare exported and active ID/finance, switch to all three phone languages, change farm scope, restore the original, and open regional views. | offline-windows.txt |
| Forecast Lab | All five providers render in Windows AppTest. Original and research LSTMs use separate actual checkpoints. | offline-windows.txt |
| Offline release | Extracted donor runtime and launchers, copied shipping source, imported dependencies and checked all nine forecast outputs. Ran four-screen journey with external Python socket connections denied. Browser map tiles and optional web services remain network-dependent. | offline-windows.txt |
| Presentation and report | Opened the editable deck in PowerPoint and exported its 18-page PDF. Rendered slide pages and example farm report to inspect visual layout. The phone slide includes an actual browser screenshot. | AquaCast-3.0-RISE.pptx, AquaCast-3.0-RISE.pdf, example_action_plan.pdf, farmer-phone.png |
| Human and environmental evidence | Counted 31 unique station-date records in ten wells. No observed targets in the outer periods. Blank pilot records are supplied. | measured_wells.json, FIELD_AND_SCIENCE.md, pilot/ |

## Public deployment and submitted source

The anonymous browser run on 13 December 2026 checked the final application after the market-schema rollout. Farmer rendered ten Plotly charts, Climate Operations seven and Forecast Lab fourteen. Each counted chart contained traces and a computed layout. Farmer Phone rendered real handset HTML and the active scenario ID at a 390 px viewport. The browser downloaded a valid PDF, the finance CSV, the 1,828-row Sangrur daily CSV and the 122-row well-risk CSV. It uploaded a dated illustrative cotton price in INR/quintal and checked the parsed source label. No sign-in or subscription was used. [Public AquaCast](https://aquacast-rise-full.streamlit.app/)

A pre-release hosted instance reused the previous farm schema during hot reload. The final build versions the cached plan calculation, migrates older scenario objects, and was verified in a fresh browser after the host rebuilt. A separate mobile screenshot check caught escaped HTML from a Markdown container; the shipped phone renders sanitized HTML directly. Earlier partial or failed checks were superseded by the complete run in public-browser.txt.

The 41 datasets from the original submitted AquaCast-RISE-Final.zip were individually compared with the release and are byte-identical. The original model weights also match (SHA-256 247921bcfbd9d04eea9faf726b3de086b0ee72241c66bb7eb4d49b4e7076448e). Three additional causal reconstruction CSVs support the new provider.

## Reference calculation

Sangrur 2 ha, balanced option, scenario 230ce6fc1bec. Screening retains 535 of 8,404 candidates. The modeled plan is 2 ha cotton in Kharif, 1.2 ha wheat and 0.8 ha oilseeds in Rabi, flood irrigation and residue collection. It depends on local agronomic suitability and buyers. Both remain unverified.

| Annual / first-year quantity | Retain current rotation | Balanced option |
|---|---:|---:|
| Groundwater pumped (m³/year) | 18,000 | 11,024 |
| Annual farm cash after debt (INR) | 130,966 | 131,516 |
| Upfront change (INR) | 0 | 7,000 |
| Net cash in year one (INR) | 130,966 | 124,516 |
| EMI (INR/month) | 0 | 0 |

The default 5-year incremental equity NPV is about −INR 4,804. Keeping the current rotation preserves about INR 6,450 more cash in year one. The balanced option puts a 35% weight on water savings. Default opening cash is unknown. A favorable annual comparison does not establish that the grower can meet in-season costs.

## Reproduction and limits

Use the commands in USER_GUIDE.md. The anonymous browser driver verifies the release marker, applied ID, finance CSV, PDF signature, Plotly trace presence, phone HTML on a 390-pixel viewport, daily and well-risk CSV headers/row counts, and local market import. public-browser.txt records actual output. The separate archive verification record contains final ZIP hashes, CRC and parity results. The shipped runtime smoke test uses a loopback server. Package verification excludes generated Python caches. This is a development-team check; external load, accessibility, security, agronomy and field outcome validation remain pending.
