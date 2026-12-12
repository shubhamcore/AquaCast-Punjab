# Implementation status and remaining acceptance work

Reviewed against sections 3–38 of the supplied 3.0 brief. The release is a working competition prototype. A "partial" item describes a concrete limit even when the associated workflow runs.

| Section | State | Change and evidence | Remaining work |
|---|---|---|---|
| 3 | Implemented | Five fixed model candidates, district × horizon selection, two later outer folds. See adaptive.json and model_scores.csv. | Prospective evaluation on future targets. |
| 4 | Partial | Target 90%, dedicated calibration and comparable width, coverage and sample counts. | Consistent coverage near 90% across regimes. Fold 1 overcovers; Moga 90 days falls below target in fold 2. |
| 5 | Implemented | Five Forecast Lab modes including the original replay and actual research weights. check_journey.py exercises all. | Research and replay diagnostics require trained local files. |
| 6 | Partial | Ten source wells audited, real dates and geographic context reconciled with CGWB bulletin. | Fresh same-well targets for independent accuracy. |
| 7 | Partial | File hashes, classes, record counts and provenance display. | Publisher/license confirmation for supplied GIS/raster inputs. |
| 8 | Implemented | Selected forecast, calibration spread, intake margin and pump capacity affect feasible candidates. Opposite forecast scenarios tested. | Local hydrogeological validation of guardrails. |
| 9 | Partial | Rainfall now changes field demand, pumping and recharge. Daily rotation has stage-specific Kc and ET. | Validate soil storage, runoff, crop stress-yield and field efficiencies by site. |
| 10 | Partial | Farm area, crop mix, soil, village, intake, groundwater, pump flow, hours, incremental operating cost and local quotes. | GPS calibration, multi-year grower yields, pump equipment inventory and simultaneous multi-plot calibration. |
| 11 | Partial | Opt-in five-day district weather changes the active season on recalculation. Timeout, range checks and historical offline scenario. | Persistent offline weather snapshot and broad provider fault/load validation. |
| 12 | Implemented for applied plan | One financial payload powers active case, farmer finance, phone, case summary and exports. Unapplied manual scenarios remain explanatory comparisons. | Formal financial review and field costs. |
| 13 | Partial | Configurable transition allowance; baseline-matched price/yield/input shocks, delayed sale, interest and quote controls. | Itemized local quotes, crop-specific insurance, storage and procurement. |
| 14 | Implemented at planning level | Monthly cash, reserve, household draws, EMI, delayed subsidy/sales, multi-year cash and NPV. | Calendar and cost timing require grower validation. |
| 15 | Implemented for modeled rotations | Normalized season shares, crop suitability and summer capacity; tested area agreement. | Intercropping and district/variety-specific windows. |
| 16 | Partial | All six crops accept local market history in INR/quintal, with min/modal/max checks, quote dates, market selection, unit conversion and cost deductions. Direct maize quotes also supported. | Automated mandi history, buyer verification and automated procurement/MSP verification. |
| 17 | Implemented | Enter, analyze, compare, apply, share and export. Clear response for infeasible conditions. | Usability trial with a first-time farmer. |
| 18 | Partial | ID fingerprints model/data and calculates from normalized scenario and terms. Farm tabs, phone, regional case and exports use the active case. | Forecast Lab remains an independently controlled district research view; file/quote text and retrieval timestamp live in export context. |
| 19 | Implemented with local files | Save, reopen, recalculate and compare two local JSON files. Clear session and remove files on device. Reject malformed/version-mismatched imports. | No shared user accounts or managed farm database. |
| 20 | Partial | Three languages, manual WhatsApp, local voice when available, SMS text, removed fake delivery ticks. | Automatic consent-based delivery requires provider credentials; device voices vary. |
| 21 | Partial | Applied case, pumping reason, cash trade-off and deterministic rules. | Farmer comprehension and regional translations require field review. |
| 22 | Partial | Water balance, footprint and modeled emission ranges shown. | Metered withdrawals, return flow, verified environmental outcomes and carbon MRV. |
| 23–24 | Implemented for supported geography | Three pilot districts, four screens, separate public-sector scenario and farm case, original models/data. | No validated statewide coverage or actual portfolio performance. |
| 25 | Partial | Demo entry, saved inputs, comparison, readable affordability controls and phone viewport checks. | Device and assistive-technology testing beyond tested browser. |
| 26 | External | Blank pilot forms, Hinglish interviews and dated follow-up protocol included. | Farmer, adviser, local quote, consent and observed decision. |
| 27–28 | Implemented | Stage narrative tied to a decision and a downside; PDF, CSV and JSON match computation. | Local language report typography and independent user review. |
| 29–31 | Implemented for release scope | Unit tests, app journey, browser downloads, Windows runtime and source manifests. | Security review, high-concurrency capacity, paid uptime SLA and certification outside this prototype. |
| 32–33 | Implemented | One-click demo, 18 editable slides, PDF, demo script, Q&A and generated example. | Rehearse on actual venue hardware. |
| 34–38 | Audited | PROGRESS.md, evidence, issue matrix, assessment, two verified release packages. | P2 external services, satellite/IoT credentials, field sites and expanded coverage remain unavailable. |

A public hosting check is a point-in-time result. See public-browser.txt and VERIFICATION.md for the tested build. Field-dependent limitations are intentionally visible in the deck.
