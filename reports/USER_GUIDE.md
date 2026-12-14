# Use AquaCast at the finals

## Windows offline

Extract the entire Windows x64 ZIP to a short local folder, for example C:\AquaCast. Double-click CHECK AQUACAST.cmd for the environment and model checks, then START FULL LAB.cmd. Keep the terminal open during the demo. If the browser does not open, type the Local URL printed in the terminal into your browser. Press Ctrl+C in the terminal to stop. The launcher binds only to the loopback interface. Crop search, reconstructed district forecasts, charts, core advisories and report exports use bundled files. Some map basemaps, WhatsApp handoff, optional online narration and the weather refresh need connectivity. A local device voice must be installed for read-aloud.

## From source

Use a 64-bit Python installation in a virtual environment. Run the following commands from the extracted source root. Dependency installation requires internet. Streamlit Community Cloud uses Python 3.12 on Linux and the specified CPU Torch wheel. On other platforms pip selects a compatible Torch distribution. For an offline Windows machine use the runtime ZIP.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

## First visit

1. Open Farmer. Choose the farm district and land area. The app displays hectares and acres. Use Load demo for this farm to reproduce the reference scenario, or expand Farm profile and affordability to enter actual inputs. Use Sangrur / 2 ha for the deck.
2. Enter the current crops and available transition budget. Enter a loan limit of zero if new debt is unacceptable. Starting household/farm cash and the minimum reserve allow a monthly solvency check. Open Production and downside limits for the adverse scenarios and pump measurements. Local quotes and measured inputs take priority over the defaults. For cotton or other local offers, upload a CSV of crop,market,date,min_inr_q,modal_inr_q,max_inr_q. Use matching commodity and grade, INR/quintal and YYYY-MM-DD. Select the market, subtract per-quintal transport and fees, then analyze. The latest row for each crop in that market is used. If a direct maize override is also supplied it takes precedence for maize.
3. Analyze. Compare options across pumping, capital, EMI and cash. A water-saving choice might leave less cash in year one than keeping the current rotation. Show the adviser that difference. Confirm a buyer and installed quote before acting.
4. Apply Recommended Plan. Read its ID in Farmer, Climate Finance and Farmer Phone. The Climate Operations farm case references that ID separately from the district portfolio assumptions. Forecast Lab lets an adviser independently inspect providers, dates, data provenance and the original replay.
5. Save Scenario JSON to keep the case across restarts. Reopen the file in Farmer with its district and area selected, then recalculate. Compare two saved files side by side. The output is recomputed from inputs. Opening a file never trusts a stored loan or prediction. To forget a case, clear the session and delete the downloaded file using your device. Sharing a JSON or PDF also shares its entered village and price-source text.
6. Download the PDF, standalone Unicode case report, summary CSV, monthly CSV or JSON. All case exports are pinned to the applied ID; before applying they use the displayed comparison. The candidate catalogue covers the entire eligible grid. Use Farmer Phone to read the advisory in Punjabi, Hindi or English. The external WhatsApp client controls sending.

## Recovery and demonstration fallback

- An empty feasible list is a decision outcome. Check the monthly limit, seasonal cash reserve, price/harvest floor and pump availability. Record deferral or compare a smaller pilot area if actually acceptable.
- A weather error uses the seasonal inputs. The market override requires the source and quote date. The bundled October 2026 groundwater reconstruction remains historical after weather refresh.
- A corrupted model/data file should be replaced from the complete archive. Run CHECK AQUACAST.cmd before going on stage. A slow first forecast loads Torch and warms caches.
- The public free host can sleep. Open the link early and use the wake button. The archive is the stage fallback. A previously opened cloud tab may retain an older session. Reload before comparing a new release.
- Use reports/deck_facts.json and example_action_plan.pdf during a venue connectivity interruption. Introduce the figures as model estimates and the example as a demonstration.
- For a signed field result use pilot/02-Farm-record.xlsx and fill the separate results slide only after participant permission and a dated follow-up.

## Maintain and reproduce

Run python -m unittest discover -s tests -v. The Streamlit AppTest journey and browser driver are in tests. To reproduce data products run train_research.py only if rebuilding the checkpoint intentionally, then evaluate_adaptive.py, audit_data.py and generate_demo_facts.py. Retraining can change the winning model, calibration and deck numbers. generate_replay_diagnostics.py rebuilds the archived feature attribution from the shipped checkpoint. build_pitch.cjs regenerates the editable pitch using @oai/artifact-tool. Export the final deck to PDF in PowerPoint. Reverify model hashes, charts and exports before publishing a new edition.


## Finals 3.2

Open the Farmer comparison to see normal, moderate and severe demand, cap and shortfall. Review the payment-delay sensitivity before applying. Under the field-case expander record a crop-by-crop local assessment. In Forecast Lab open Measured monitoring station for station-native observations. The station and district clocks have different sources. The judge deck and PDF are in reports outside the four-page app.
