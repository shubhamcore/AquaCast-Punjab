# AquaCast Finals 3.2 verification

**Public result, 15 December 2026.** Free Streamlit Community Cloud app [aquacast-rise-full.streamlit.app](https://aquacast-rise-full.streamlit.app/). A new unauthenticated Chrome session observed the explicit 3.2 release marker, selected the default case and matched ID 7430f71c9375 with the exported calculations. The free worker required a wake request. No paid service was added.

| Check | Executed evidence |
|---|---|
| Numerical and integration regression | 42 tests passed. unit-tests.txt includes the original suite and all-weather limits, intermediate-horizon risks, strict Pareto eligibility, paired cash, small-rate loans, local crop evidence and the station holdout/expiry groups. |
| Public dashboards | Farmer rendered 10 Plotly graphs, Climate Operations 7 and Forecast Lab 14. Farmer Phone rendered the advisory at a 390 px viewport. All four screens completed without a Streamlit exception. public-browser.txt records tabs, lender subtabs and accepted downloads. |
| Actual public downloads | Finance CSV, three-scenario 180-row monthly ledger, case HTML, scenario JSON and PDF matched the active case. Forecast Lab exported 1,828 daily rows and 122 mapped-well rows. The risk-table count does not describe the station validation sample. |
| Public drought regression | In a second anonymous session the retain option showed its warning and the Apply button was disabled. Its exported water verdicts matched 18,000/18,529/20,116 m³ and excesses 0/529/2,116 m³. public-water-cap.txt. |
| Case journey | Entered and reopened an explicitly synthetic case, downloaded its recalculated ID, imported a dated price fixture, verified Phone in English, Hindi and Punjabi, restored the original and switched forecast providers. journey-run.txt and browser logs. |
| Offline-source rehearsal | Bundled Windows Python with outbound Python/browser network requests blocked. All four screens; 390 px phone, local exports and two isolated concurrent sessions tested. windows-browser.txt. |
| Source integrity | All 50 data/model entries shipped with 3.1 matched it byte for byte. Added official monitoring measurements separately. prior_assets_3_1.json. |
| Deployment parity | 110 application/runtime inputs compared with committed deployment 3baf126e4fded3a44605475b3fc049e617c305db. No mismatches. deployment_parity.json. |
| Stage material | 18 editable slides exported through PowerPoint to 18 PDF pages. Visual review of the rendered deck. Demo, 55 judge answers, field kit and source evaluation code included. |

**Exact ZIP test.** The final bundle contains Archive-Verification.txt alongside the Windows and source ZIPs. This is generated after packaging. It covers the actual downloaded-style extraction, both archive hashes, shared project-byte comparison, the packaged tests and complete offline four-screen run. The independent deployment and source rehearsals above are separate checks.

**Interpretation.** The test fixtures demonstrate software behaviour. This was neither a prospective farm trial nor a large concurrent-user benchmark. Recent sensor measurements cannot establish an individual farmer's aquifer depth, market access or future income. See FIELD_AND_SCIENCE.md, FARM_AND_FINANCE.md, ISSUE_MATRIX.md and LIMITATIONS.md.
