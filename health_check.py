"""Verify the files and essential imports required by the local demo."""
from pathlib import Path
import importlib

ROOT = Path(__file__).resolve().parent
REQUIRED = ("app.py", ".streamlit/config.toml", "models/lstm_aquifer.pth", "models/lstm_chronological.pth", "reports/adaptive.json", "reports/station_evaluation.json", "data/station_daily.csv",
            "pages/1_Farmer.py", "pages/2_Farmer_Phone.py",
            "pages/3_Climate_Operations.py", "pages/5_Forecast_Lab.py")
for file in REQUIRED:
    assert (ROOT / file).is_file(), f"Missing {file}"
for district in ("sangrur", "ludhiana", "moga"):
    assert (ROOT / "data" / "processed" / f"processed_{district}_timeseries.csv").is_file()
for module in ("streamlit", "torch", "geopandas", "openpyxl", "plotly", "reportlab.lib"):
    importlib.import_module(module)
from src.adaptive import issue_forecast
for district in ("Sangrur","Ludhiana","Moga"):
    assert len(issue_forecast(district))==3
from src.action_plan import VERSION
print(f"AquaCast {VERSION} prerequisites, station evidence and nine district replay forecasts are ready.")
