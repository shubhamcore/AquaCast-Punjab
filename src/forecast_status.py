from datetime import date,timedelta
from functools import lru_cache
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]/"reports"
def clock_status(reference,horizon,as_of=None):
    origin=date.fromisoformat(reference); today=as_of or date.today()
    target=origin+timedelta(days=horizon)
    return dict(reference=reference,target=str(target),age_days=(today-origin).days,
                elapsed=target<today,mode="Historical district reconstruction",
                status="Target elapsed" if target<today else "Target today" if target==today else "Future target from historical reference")
@lru_cache(maxsize=1)
def validation():
    return json.loads((ROOT/"external_validation.json").read_text())
@lru_cache(maxsize=1)
def intervals():
    return json.loads((ROOT/"seasonal_intervals.json").read_text())
@lru_cache(maxsize=1)
def stress_evidence(district):
    import pandas as pd
    df=pd.read_csv(ROOT/"external_pairs.csv")
    values=df.loc[df.district==district,"conditional_measured_change_m"].abs()
    rates=[min(c["coverage_pct"],c.get("seasonal_coverage_pct",100)) for c in validation()["cells"] if c["district"]==district and c.get("n",0)]
    from .station_outlook import evaluation
    measured=[c.get("radius_m",0) for c in evaluation()["cells"] if c["district"]==district]
    return max(float(values.quantile(.9)),*measured),min(rates)

@lru_cache(maxsize=1)
def observation_source():
    return json.loads((ROOT/"external_source.json").read_text())

