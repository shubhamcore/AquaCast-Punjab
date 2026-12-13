# AquaCast 3.0 release map

Start with USER_GUIDE.md for installation, first use, demo and recovery. The four application pages are Farmer, Farmer Phone, Climate Operations and Forecast Lab. Pitch files are standalone.

| 2.0 behavior | 3.0 behavior | Evidence |
|---|---|---|
| Original replay used for operational forecast; separate research model | District/horizon adaptive inference with original replay as a visible option | adaptive.json, model_scores.csv |
| Unreliable intervals from validation errors | Separate calibration and later outer evaluation, including observed width and coverage | FIELD_AND_SCIENCE.md |
| Rain changed recharge while reference crop draft stayed fixed | Soil- and season-dependent pump demand responds to rain | test_v3.py, decision_stress.csv |
| No binding connection from district outlook to farm search | Intake stress and discharge capacity constrain exact farm candidates | test_forecast_changes_feasible_set |
| Potentially free crop change; yearly cash dominated | Transition cost, matched shocks, verified quote override, monthly liquidity and baseline year-one cash | FARM_AND_FINANCE.md |
| Phone could price an applied case independently | Applied ID, contribution, EMI and cash reused from the same result | check_journey.py |
| Session-only application | Local versioned save, load, compare two files and recalculate | src/scenario_io.py |
| Original balanced demo under earlier assumptions | Different exact-outcome ranking and a visible year-one sacrifice | deck_facts.json, RISE_DEMO.md |

## Architecture and workflow

1. The ingestion module parses original WRIS workbooks. District priors, real and gap-filled weather produce a reconstructed district record. The active research history fixes fitting information at the training cutoff.
2. evaluate_adaptive.py writes the three district CSVs and a frozen evaluation report. src/adaptive.py verifies hashes and issues 30/60/90-day predictions. The bundled chronological network and original network are both preserved.
3. The Farmer form constructs a FarmScenario and Terms. Pump limits, the crop calendar and exact evaluation screen alternatives. Cash flow calls the June–May ledger. Balanced scoring combines relative changes in cash, water and modeled emissions using declared weights.
4. Apply keeps the exact active farm and result in session. Exported inputs can be restored locally. Phone uses the active result; regional operations keep the case distinct from their example portfolio. Forecast Lab allows independent analysis by district and provider.
5. generate_demo_facts.py, browser downloads, the editable deck and example report share the same numerical engine. See ISSUE_MATRIX.md for remaining gaps.

See VERIFICATION.md for the final test record, ASSESSMENT.md for the previous and updated rubric, RISE_DEMO.md for the stage script and 55 answers, and pilot/ for blank field materials. Data and checkpoint versions are in release_manifest.json and adaptive.json.
