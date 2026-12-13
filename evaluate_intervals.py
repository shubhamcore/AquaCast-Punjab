"""Season-aware retrospective residual calibration. No refitting or outer-label selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.adaptive import ROOT,DISTRICTS,HORIZONS,FOLDS,evidence,history,forecasts,research_model
from src.model_lstm import build_sequences,predict
from src.config import TARGET,get_prior

def day_index(ts):
    # Use a non-leap reference calendar (29 February uses 28 February).
    return np.array([pd.Timestamp(2001,t.month,min(t.day,28) if t.month==2 else t.day).dayofyear for t in ts])
def radius(x):
    return float(np.sort(x)[min(len(x)-1,int(np.ceil(.9*(len(x)+1)))-1)])
def local(cal_days,residuals,day):
    distance=abs(cal_days-day)
    near=np.minimum(distance,365-distance)<=45
    return (radius(residuals[near]),int(near.sum())) if near.sum()>=35 else (radius(residuals),len(residuals))
def score(err,r):
    return dict(coverage_pct=float(np.mean(abs(err)<=r)*100),width_m=float(np.mean(2*np.broadcast_to(r,err.shape))),
                interval_score_m=float(np.mean(2*r+20*np.maximum(0,abs(err)-r))))
def main():
    import torch
    torch.set_num_threads(2)
    output=[]
    for d in DISTRICTS:
        f=history(d); rate=get_prior(d).long_term_decline_m_per_yr/365.25
        x,_,base,issued,_,rates=build_sequences(f,trend_rate_m_per_day=rate)
        ix=f.date.searchsorted(issued); valid=ix>=365
        pred=predict(research_model(),x[valid],base[valid],trend_rate_m_per_day=rates[valid])["mean"]
        ix=np.asarray(ix)[valid]; issue=pd.DatetimeIndex(f.date.iloc[ix]); days=day_index(issue)
        for j,h in enumerate(HORIZONS):
            truth=f[TARGET].to_numpy()[ix+h]; target=pd.DatetimeIndex(f.date.iloc[ix+h])
            preds=forecasts(f,ix,h,pred[:,j])
            for fold,(_,cal,test,end) in enumerate(FOLDS):
                model=evidence()[d][str(h)][fold]["selected"]; errors=preds[model]-truth
                inside=(issue>=cal)&(target<test); outside=(issue>=test)&(target<=end)
                residuals=abs(errors[inside]); cal_days=days[inside]
                adaptive=np.array([local(cal_days,residuals,day)[0] for day in days[outside]])
                curr,count=local(cal_days,residuals,day_index([f.date.iloc[-1]])[0])
                output.append(dict(district=d,horizon=h,fold=fold+1,model=model,n=int(outside.sum()),calibration_n=int(inside.sum()),
                                   issue_radius_m=curr,issue_calibration_n=count,pooled=score(errors[outside],radius(residuals)),
                                   seasonal=score(errors[outside],adaptive)))
    (ROOT/"reports/seasonal_intervals.json").write_text(json.dumps(output,indent=2))
    for method in ("pooled","seasonal"):
        print(method,"100% cells",sum(r[method]["coverage_pct"]==100 for r in output),"mean width",np.mean([r[method]["width_m"] for r in output]),"mean interval score",np.mean([r[method]["interval_score_m"] for r in output]))
if __name__=="__main__":main()

