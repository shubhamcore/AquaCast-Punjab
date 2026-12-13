"""Evidence and weather for the expert view. Field uploads stay in the session."""
from datetime import date, datetime, timezone
from pathlib import Path
from io import BytesIO
from urllib.parse import urlencode
from urllib.request import urlopen
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CENTRE = {"Sangrur": (30.25, 75.84), "Ludhiana": (30.90, 75.86), "Moga": (30.82, 75.17)}
CGWB = "https://cgwb.gov.in/en/ground-water-level-monitoring"
WRIS = "https://indiawris.gov.in/wris/"


def parse_field_csv(data):
    if len(data) > 1_000_000:
        raise ValueError("CSV limit is 1 MB.")
    frame = pd.read_csv(BytesIO(data), usecols=["date", "depth_m_bgl"])
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    frame["depth_m_bgl"] = pd.to_numeric(frame.depth_m_bgl, errors="raise")
    if (frame.empty or frame.date.isna().any() or frame.date.duplicated().any()
            or (frame.date.dt.date > date.today()).any()
            or not frame.depth_m_bgl.between(0, 200).all()):
        raise ValueError("Use one row per past or current date, with depths from 0 to 200 m.")
    return frame.sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=1800, max_entries=6, show_spinner=False)
def get_weather(district):
    lat, lon = CENTRE[district]
    query = urlencode(dict(latitude=lat, longitude=lon, timezone="Asia/Kolkata", past_days=5,
                          forecast_days=5, daily="temperature_2m_max,precipitation_sum"))
    with urlopen(f"https://api.open-meteo.com/v1/forecast?{query}", timeout=8) as response:
        payload = json.loads(response.read(80_000))
    frame = pd.DataFrame(payload["daily"])
    if not {"time","precipitation_sum","temperature_2m_max"}<=set(frame):raise ValueError("Weather response is missing daily fields.")
    rain=pd.to_numeric(frame.precipitation_sum,errors="coerce")
    dates=pd.to_datetime(frame.time,errors="coerce")
    if (frame.empty or rain.isna().any() or not rain.between(0,1000).all() or dates.isna().any()
            or dates.duplicated().any() or not dates.is_monotonic_increasing):
        raise ValueError("Weather response failed validation.")
    return frame, datetime.now(timezone.utc).isoformat(timespec="seconds")


def render_data_quality(district, frame, observations, model_config):
    st.subheader("Data provenance and research validation")
    last = pd.Timestamp(frame.date.max()).date()
    days = (date.today() - last).days
    st.caption(f"Historical forecast reference {last.isoformat()} · {max(0, days)} days old")
    if days > 30:
        st.warning("Groundwater replay is stale for current decisions. A weather refresh leaves its reference date unchanged.")
    records = [
        ("Daily groundwater depth", "Reconstructed Data", len(frame), "100% reconstructed",
         "Daily district water balance; m below ground. Calibrated using priors and well telemetry.", CGWB),
        ("Gauge rainfall input", "Measured Data + model gap fill", int((frame.rainfall_src == "telemetry").sum()),
         f"{(frame.rainfall_src != 'telemetry').mean():.1%} generated days",
         "mm/day; telemetry is spatially blended and is not a farm rain gauge.", WRIS),
        ("Air temperature input", "Measured Data + model gap fill", int((frame.temp_src == "telemetry").sum()),
         f"{(frame.temp_src != 'telemetry').mean():.1%} generated days",
         "Daily extremes in °C from station input or generated weather.", WRIS),
        ("Manual water levels", "Measured Data", len(observations), "Sparse station series",
         "m below ground; bundled station files are not a continuous district target.", CGWB),
        ("Farm canopy greenness", "Simulated Estimate", 0, "100% simulated",
         "Dimensionless illustrative NDVI; no satellite time series is used in the farm display.", ""),
        ("Neighbour-well scenarios", "Synthetic Scenario", 0, "100% simulated",
         "Simulated layout for interference analysis; keep separate from official station markers.", ""),
        ("Groundwater replay output", "AI Forecast", 0, "30, 60 and 90 days",
         "District level predicted from bundled inputs; see the external station-change evaluation and its coverage limits.", ""),
    ]
    st.dataframe(pd.DataFrame(records, columns=["Dataset", "Class", "Rows or observed days", "Coverage / gaps",
                                               "Units and processing", "Reference"]), hide_index=True)
    st.caption("Official station and source file dates vary. Redistribution terms for the supplied WRIS extracts and GIS layers require source confirmation before external reuse.")
    if not observations.empty:
        st.dataframe(observations.groupby("station").date.agg(["size", "min", "max"]).reset_index(),
                     hide_index=True)
        st.caption("Well readings and the district curve have different spatial support. These readings also informed calibration, so no independent accuracy claim is made.")
    st.caption(f"Replay checkpoint training date: {model_config.get('trained_at', 'not recorded')}. Its original internal validation used overlapping random windows.")
    research = ROOT / "reports" / "chronological_evaluation.json"
    if research.exists():
        report = json.loads(research.read_text(encoding="utf-8"))
        st.markdown("#### Separate chronological checkpoint")
        st.caption("Train through 31 May 2023, validate June–December 2023, test from January 2024. "
                   "The calibration cutoff is 31 May 2023. The score measures reconstructed-series skill.")
        rows = [{"District": name, "Horizon": horizon, "Model": model, **metrics}
                for name, results in report.items()
                for horizon, models in results["per_horizon"].items()
                for model, metrics in models.items() if isinstance(metrics, dict)]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        winners = [{"District": district_name, "Horizon": horizon,
                    "Lowest test RMSE": min(models, key=lambda name: models[name]["rmse_m"])}
                   for district_name, results in report.items()
                   for horizon, models in results["per_horizon"].items()]
        st.dataframe(pd.DataFrame(winners), hide_index=True)
        st.caption("The validation-residual intervals are experimental. Check their empirical test coverage before interpreting them as uncertainty bounds.")
    upload = st.file_uploader("Compare your own well readings (CSV: date,depth_m_bgl)", type=["csv"])
    if upload:
        try:
            field = parse_field_csv(upload.getvalue())
            st.line_chart(field.set_index("date"))
            st.caption("Farmer-provided readings. Review the well and units before using them to recalibrate a model.")
        except (ValueError, TypeError, UnicodeError) as error:
            st.error(f"Could not use the field CSV. {error}")
    st.markdown("#### Optional district-centre weather")
    st.caption("Open-Meteo model estimates and forecasts. Refresh sends the district-centre coordinates only and leaves groundwater and farm inputs unchanged.")
    key = f"weather_{district}"
    if st.button("Refresh district weather"):
        try:
            st.session_state[key] = get_weather(district)
        except (OSError, ValueError, TypeError, KeyError):
            st.warning("Weather request failed. Last successful results are shown if available.")
    if key in st.session_state:
        weather, retrieved = st.session_state[key]
        st.caption(f"Last successful fetch (UTC) {retrieved}. Source: https://open-meteo.com/")
        st.dataframe(weather, hide_index=True)
