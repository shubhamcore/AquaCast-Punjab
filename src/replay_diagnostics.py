"""Fixed-checkpoint feature attribution for the archived replay model."""
from hashlib import sha256
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/replay_attribution.json"

def fingerprint(district):
    paths=[ROOT/"models/lstm_aquifer.pth",ROOT/"data/processed"/f"processed_{district.lower()}_timeseries.csv", ROOT/"src/model_lstm.py"]
    return [sha256(p.read_bytes().replace(b"\r\n",b"\n") if p.suffix==".py" else p.read_bytes()).hexdigest() for p in paths]

def compute(district,model,frame):
    from .model_lstm import permutation_importance,input_saliency
    return dict(fingerprints=fingerprint(district),permutation_repeats=3,
                importance=permutation_importance(model,frame,n_repeats=3).to_dict("records"),
                saliency=input_saliency(model,frame).to_dict("records"))

def read(district,model,frame):
    try:
        saved=json.loads(REPORT.read_text(encoding="utf-8"))[district]
    except (OSError,KeyError,ValueError):saved={}
    if saved.get("fingerprints")!=fingerprint(district):
        saved=compute(district,model,frame)
    return pd.DataFrame(saved["importance"]),pd.DataFrame(saved["saliency"])

