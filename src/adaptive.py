"""Frozen, district-specific selection and empirical intervals on reconstructed depth (m bgl)."""
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .config import DISTRICTS, HORIZONS, TARGET, get_prior

ROOT = Path(__file__).resolve().parents[1]
MODES = ("Adaptive", "Seasonal baseline", "Research LSTM", "Historical replay", "Model comparison")
MODELS = ("Persistence", "Seasonal naive", "Seasonal change", "Linear trend", "Research LSTM")
FOLDS = (("2024-01-01", "2024-07-01", "2025-01-01", "2025-12-31"),
         ("2024-01-01", "2025-01-01", "2026-01-01", "2026-10-02"))


def path_for(district):
    if district not in DISTRICTS:
        raise ValueError("District outside evaluated coverage.")
    return ROOT / "data" / "adaptive" / f"{district.lower()}.csv"


@lru_cache(maxsize=1)
def evidence():
    return json.loads((ROOT / "reports/adaptive.json").read_text())


@lru_cache(maxsize=3)
def history(district):
    path = path_for(district)
    if sha256(path.read_bytes()).hexdigest() != evidence()[district]["dataset_sha256"]:
        raise ValueError("Research dataset changed. Rebuild the evaluation.")
    return pd.read_csv(path, parse_dates=["date"])


def forecasts(frame, origins, horizon, neural):
    depths = frame[TARGET].to_numpy()
    train = frame.date <= "2023-05-31"
    slope, intercept = np.polyfit(np.flatnonzero(train), depths[train], 1)
    last_season = depths[origins + horizon - 365]
    return {"Persistence": depths[origins], "Seasonal naive": last_season,
            "Seasonal change": depths[origins] + last_season - depths[origins - 365],
            "Linear trend": intercept + slope * (origins + horizon), "Research LSTM": neural}


def summarize(truth, pred, start, radius):
    error = pred - truth
    return dict(n=len(error), rmse_m=float(np.sqrt(np.mean(error**2))), mae_m=float(np.mean(abs(error))),
                bias_m=float(error.mean()), r2=float(1 - error.var()/truth.var() - error.mean()**2/truth.var()) if truth.var() else None,
                direction_pct=float(np.mean(np.sign(truth-start)==np.sign(pred-start))*100),
                coverage_pct=float(100*np.mean(abs(error)<=radius)), width_m=2*radius)


def assess(frame, origins, horizon, estimates, fold):
    start, calibration, test, end = map(pd.Timestamp, fold)
    issue = frame.date.to_numpy()[origins]
    target = frame.date.to_numpy()[origins + horizon]
    def mask(lower, upper):
        return (issue >= lower.to_datetime64()) & (target < upper.to_datetime64())
    val, cal, outer = mask(start, calibration), mask(calibration, test), mask(test, end + pd.Timedelta(days=1))
    truth = frame[TARGET].to_numpy()[origins+horizon]
    scores = {m: float(np.sqrt(np.mean((pred[val]-truth[val])**2))) for m,pred in estimates.items()}
    winner = min(scores, key=scores.get)
    results = {}
    for model,pred in estimates.items():
        residuals = np.sort(abs(truth[cal]-pred[cal]))
        radius = float(residuals[min(len(residuals)-1, int(np.ceil(.90*(len(residuals)+1)))-1)])
        results[model] = dict(validation_rmse_m=scores[model], radius_m=radius,
                              **summarize(truth[outer], pred[outer], frame[TARGET].to_numpy()[origins[outer]], radius))
    return dict(selected=winner, validation_n=int(val.sum()), calibration_n=int(cal.sum()),
                periods=list(fold), first_issue=str(pd.Timestamp(issue[outer][0]).date()),
                last_issue=str(pd.Timestamp(issue[outer][-1]).date()), last_target=str(pd.Timestamp(target[outer][-1]).date()),
                candidates=results)


@lru_cache(maxsize=1)
def research_model():
    from .model_lstm import load_model
    path = ROOT / "models/lstm_chronological.pth"
    expected = evidence()[DISTRICTS[0]]["checkpoint_sha256"]
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Research checkpoint failed its integrity check.")
    return load_model(path)


@lru_cache(maxsize=12)
def issue_forecast(district, mode="Adaptive", field_screen=True):
    from .model_lstm import live_window, predict
    frame = history(district)
    report = evidence()[district]
    chosen = [("Seasonal naive" if mode == "Seasonal baseline" else "Research LSTM" if mode == "Research LSTM"
               else report[str(h)][-1]["selected"]) for h in HORIZONS]
    last = len(frame)-1
    neural = [np.nan]*len(HORIZONS)
    if "Research LSTM" in chosen:
        rate = get_prior(district).long_term_decline_m_per_yr/365.25
        x,base,_,_,rates = live_window(frame, trend_rate_m_per_day=rate)
        neural = predict(research_model(), x, base, trend_rate_m_per_day=rates)["mean"][0]
    out = []
    for j,h in enumerate(HORIZONS):
        record = report[str(h)][-1]
        model = chosen[j]
        point = float(forecasts(frame, np.array([last]), h, np.array([neural[j]]))[model][0])
        diagnostic = record["candidates"][model]
        from .forecast_status import intervals,stress_evidence
        stress,field_coverage=stress_evidence(district) if field_screen else (0,0)
        cell=next(r for r in intervals() if r["district"]==district and r["horizon"]==h and r["fold"]==2)
        seasonal = model==cell["model"]
        radius=cell["issue_radius_m"] if seasonal else diagnostic["radius_m"]
        coverage=cell["seasonal"]["coverage_pct"] if seasonal else diagnostic["coverage_pct"]
        out.append(dict(horizon=h, model=model, point=point, radius=radius,pooled_radius=diagnostic["radius_m"],
                        coverage=coverage,field_coverage=field_coverage,field_stress_m=stress, rmse=diagnostic["rmse_m"],
                        reference=str(frame.date.iloc[-1].date()), current=float(frame[TARGET].iloc[-1]),
                        data_version=report["dataset_sha256"][:12], version="3.2",
                        generated=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return out

