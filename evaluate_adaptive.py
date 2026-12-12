"""Reproduce the nested temporal audit and freeze per-horizon providers."""
import json
from hashlib import sha256
from functools import lru_cache
import numpy as np
import torch
from src import telemetry_ingest as ti
from src.adaptive import ROOT, FOLDS, HORIZONS, DISTRICTS, assess, forecasts, path_for
from src.config import get_prior
from src.dataset_generator import build_dataset
from src.model_lstm import build_sequences, predict, load_model

def main():
    torch.set_num_threads(2)
    for key in ("load_all_rainfall", "load_all_temperature", "load_groundwater_observations"):
        setattr(ti, key, lru_cache(maxsize=4)(getattr(ti, key)))
    checkpoint = ROOT / "models/lstm_chronological.pth"
    model = load_model(checkpoint)
    report = {}
    for district in DISTRICTS:
        print(district, flush=True)
        frame, _ = build_dataset(district, calibration_as_of="2023-05-31", verbose=False)
        path = path_for(district)
        path.parent.mkdir(exist_ok=True)
        frame.to_csv(path, index=False)
        rate = get_prior(district).long_term_decline_m_per_yr/365.25
        x,_,base,issue,_,rates = build_sequences(frame, trend_rate_m_per_day=rate)
        origins = frame.date.searchsorted(issue)
        valid = origins >= 365
        neural = predict(model,x[valid],base[valid],trend_rate_m_per_day=rates[valid])["mean"]
        origins = np.asarray(origins)[valid]
        report[district] = {"dataset_sha256":sha256(path.read_bytes()).hexdigest(),
                            "checkpoint_sha256":sha256(checkpoint.read_bytes()).hexdigest()}
        for j,h in enumerate(HORIZONS):
            estimates = forecasts(frame,origins,h,neural[:,j])
            report[district][str(h)] = [assess(frame,origins,h,estimates,fold) for fold in FOLDS]
    (ROOT/"reports/adaptive.json").write_text(json.dumps(report, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()

