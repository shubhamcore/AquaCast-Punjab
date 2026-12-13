# AquaCast Punjab 3.1

A four-screen farm decision prototype for Sangrur, Ludhiana and Moga. The core runs locally with the included trained models and data. Farmer compares real calculated options; Farmer Phone carries the applied case; Climate Operations explores regional scenarios; Forecast Lab exposes district forecasts and their evaluation.

**Open the app.** On Windows extract the entire portable ZIP and double-click START FULL LAB.cmd. From source use a virtual environment, install requirements.txt and run python -m streamlit run app.py. Visit the [public deployment](https://aquacast-rise-full.streamlit.app/) or use the [installation and feature guide](reports/USER_GUIDE.md).

**Reproduce the finals case.** Choose Farmer, Sangrur, 2 ha, then Load demo for this farm. Compare Balanced Sustainability and Maximum Income. Compare the first year with keeping the current rotation. Generate the final numbers with python generate_demo_facts.py.

**Enter a real case.** See [the Hinglish field workflow](pilot/06-Enter-verified-case.md). Record a baseline decision, check the evidence, then reopen the saved JSON to add follow-up and regenerate the case PDF.

**Review the evidence.** See [scientific validation](reports/FIELD_AND_SCIENCE.md), [farm and financial checks](reports/FARM_AND_FINANCE.md), [issue resolution](reports/ISSUE_MATRIX.md), [tests](reports/VERIFICATION.md) and [self-assessment](reports/ASSESSMENT.md). The release ZIP also contains the editable pitch, PDF, demo script, pilot kit and release manifest. All farm impacts are modelled. No field trial or automatic delivery is claimed.
