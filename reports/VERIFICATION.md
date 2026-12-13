# AquaCast 3.1 verification

**Acceptance case.** Sangrur, 2 ha, Load demo for this farm, Balanced Sustainability. Scenario ID 0101322d8755. Check the ID in the public app, Phone advisory, PDF, JSON, monthly and summary CSV and deck_facts.json.

| Check | Actual evidence |
|---|---|
| Original assets | original_asset_parity.json records SHA-256 for all 48 original data and model files from the preceding source ZIP. Compared byte-for-byte. |
| Science | Recomputed the fixed-origin six-cell external station evaluation and all 18 chronological seasonal interval comparisons. Numeric results, source hash and row-level pair file are included. |
| Automated regression | unit-tests.txt records test names, failures if any and actual elapsed time. Coverage includes intake reversal, zero-cash input, severe monthly balance, dated debt, weather failure, price units, historic horizon dates, field imports and Unicode reports. |
| Stateful UI | journey-run.txt records the applied/exported ID, restore, district/area scope, all phone languages and five forecast modes. example_action_plan.pdf/JSON come from the form and report engine. |
| Public browser | public-browser.txt records a fresh anonymous visit, the four page names, rendered Plotly traces, cash/ledger/PDF/JSON downloads, daily and well CSV row counts, mobile screenshot and a dated price upload. The 3.1 release was deployed to the existing free Streamlit Community Cloud app. |
| Release files | package_release.py verifies every ZIP CRC and compares all shared file bytes. tests/verify_archives.py independently checks manifest digests, extracts the portable ZIP and starts the embedded runtime. The adjacent final archive verification log has the SHA-256 for the delivered files. |
| Offline browser | See windows-browser.txt when present and the adjacent final archive verification log. The offline acceptance runner blocks external Python connections and browser requests, visits all four screens, renders the chart traces, previews Punjabi on a mobile viewport and downloads the actual case and research exports. |
| Presentation | PowerPoint rendered the 18 editable slides into the 18-page PDF. Reviewed a raster contact sheet for all pages and checked the figures against the scenario and evidence files. |

A first local development browser pass lost the PDF transfer during a rerun. The download controls now avoid triggering a Streamlit rerun. The subsequent anonymous browser run downloaded and inspected the PDF, JSON and both cash exports successfully. The phone page is an advisory and mobile view; its rendered message and active scenario identity are tested. The regional portfolio screens display modelled scenarios. Browser checks cover data-bearing Plotly renders and named downloads, not a pixel-by-pixel audit of every possible input combination.

A Cloud hot reload initially served the earlier 3.1 module without the new case export. Rebuilding the connected worker and testing the explicit final-build marker resolved this. The subsequent public run downloaded the standalone case document and checked its active ID and pending-feedback label. deployment_parity.json records the exact deployed program commit and 105 compared runtime inputs. The 34 regression tests include this release's intake, crop screening, cash timing and report checks.

The offline test exposed a cold-start timing issue in the instrumented chart pass. The archive now contains feature attribution calculated from the actual replay checkpoint for each district (8 features and 180 horizon/day gradient rows per district), keyed to model, data and calculation-code hashes. The original calculations run if the hashes differ. The test waits for completed charts and lender subtabs. Case downloads display the local case reference, engine and export ID, including after reopening a saved file. All 46 data-inventory hashes and the case versus deck financial results were checked directly.

Consult LIMITATIONS.md for site-specific, operational and independent validation boundaries. No paid service was provisioned.
