# Reproduce the finals release

Start with README.md and USER_GUIDE.md. Use the Windows ZIP for the stage and extract all files together. Run CHECK AQUACAST.cmd and START FULL LAB.cmd. The app has four screens. The PowerPoint and its PDF live in reports. Pilot materials are local under pilot.

For science run evaluate_intervals.py and evaluate_external.py. For the demo run generate_demo_facts.py and audit_decisions.py. For software run python -m unittest discover -s tests -v, then tests/check_journey.py via the project Python path and tests/browser.cjs with Chrome/Playwright available. The PE runtime is already included in the Windows download; no Node installation is needed for using AquaCast.

package_release.py builds both ZIPs from this folder plus the preserved previous runtime donor. tests/verify_archives.py verifies manifest hashes, exact byte parity, fresh extraction and starts the loopback UI. An adjacent final verification log records post-package checks; its own output cannot be hashed inside the archive it verifies.

Public app: https://aquacast-rise-full.streamlit.app/ · Public deployment branch: https://github.com/shubhamcore/AquaCast-Punjab/tree/rise-community-cloud . Real farm cases are kept out of source control.
