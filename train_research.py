"""Build the separate, chronologically trained reconstructed-series checkpoint."""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from src import telemetry_ingest
from src.config import DISTRICTS, HORIZONS, TARGET, get_prior
from src.dataset_generator import build_dataset
from src.model_lstm import build_sequences, predict, save_model, train_model

CUTOFF = "2023-05-31"


def score(rows, rate, model, calibration):
    def windows(part):
        x, residual, base, issue, targets, local_rate = build_sequences(part, trend_rate_m_per_day=rate)
        actual = base[:, None] + residual + local_rate[:, None] * np.asarray(HORIZONS)
        point = predict(model, x, base, trend_rate_m_per_day=local_rate)["mean"]
        return actual, point, base, issue, targets

    val_actual, val_prediction, *_ = windows(rows[rows.date.between("2023-06-01", "2023-12-31")])
    actual, point, base, issue, targets = windows(rows[rows.date >= "2024-01-01"])
    depths = rows.set_index("date")[TARGET]
    trend = np.polyfit(np.arange(len(calibration)), calibration[TARGET], deg=1)
    results = {}
    for j, horizon in enumerate(HORIZONS):
        result = {}
        radius = float(np.quantile(abs(val_actual[:, j] - val_prediction[:, j]), .9, method="higher"))
        season = depths.reindex(pd.DatetimeIndex(issue) + pd.to_timedelta(horizon - 365, unit="D")).to_numpy()
        linear = np.polyval(trend, (pd.DatetimeIndex(targets[:, j]) - rows.date.iloc[0]).days)
        truth = actual[:, j]
        for name, prediction in (("LSTM", point[:, j]), ("Persistence", base),
                                 ("Seasonal naive", season), ("Linear trend", linear)):
            residual = truth - prediction
            result[name] = dict(
                n=len(truth), first_issue=str(pd.Timestamp(issue[0]).date()),
                last_issue=str(pd.Timestamp(issue[-1]).date()),
                last_target=str(pd.Timestamp(targets[-1, j]).date()),
                rmse_m=float(np.sqrt(np.mean(residual ** 2))),
                mae_m=float(np.mean(abs(residual))),
                r2=float(1 - np.mean(residual ** 2) / np.var(truth)),
                direction_match_pct=float(np.mean(np.sign(truth - base) == np.sign(prediction - base)) * 100))
        result["LSTM"].update(validation_n=len(val_actual), empirical_radius_m=radius,
                              test_coverage_pct=float(np.mean(abs(truth - point[:, j]) <= radius) * 100))
        results[f"t+{horizon}"] = result
    return {"per_horizon": results}


def main():
    torch.set_num_threads(2)
    for loader in ("load_all_rainfall", "load_all_temperature", "load_groundwater_observations"):
        setattr(telemetry_ingest, loader, lru_cache(maxsize=4)(getattr(telemetry_ingest, loader)))
    datasets = []
    for district in DISTRICTS:
        print(f"Preparing {district} with calibration cutoff {CUTOFF}", flush=True)
        datasets.append(build_dataset(district, calibration_as_of=CUTOFF, verbose=False)[0])
    rates = [get_prior(district).long_term_decline_m_per_yr / 365.25 for district in DISTRICTS]
    model = train_model(datasets, rates, epochs=12)
    model.config.update(trained_at=datetime.now(timezone.utc).isoformat(), calibration_as_of=CUTOFF,
                        note="Reconstructed district targets; original checkpoint remains the replay model.")
    report = {district: score(frame, rate, model, frame[frame.date <= CUTOFF])
              for district, frame, rate in zip(DISTRICTS, datasets, rates)}
    save_model(model, Path("models/lstm_chronological.pth"))
    Path("reports/chronological_evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
