"""Regenerate offline feature attributions from the exact packaged model and data."""
import json
from src.config import DISTRICTS
from src.dataset_generator import load_dataset
from src.model_lstm import load_model
from src.replay_diagnostics import compute,REPORT

if __name__=="__main__":
    model=load_model()
    result={}
    for d in DISTRICTS:
        result[d]=compute(d,model,load_dataset(d))
        print(d,len(result[d]["importance"]),"features",len(result[d]["saliency"]),"horizon/day gradients",flush=True)
    REPORT.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")

