"""Retrospective fixed-origin paired-well evaluation; no refitting or gap filling."""
import json
import sys
from datetime import date, timedelta
from hashlib import file_digest
from pathlib import Path
import numpy as np
import pandas as pd
from src.adaptive import DISTRICTS,issue_forecast

ROOT=Path(__file__).resolve().parent
REPORT=ROOT/"reports"
SNAPSHOT=ROOT/"data/external_october_station_readings.csv"
ORIGIN=date(2026,10,2)
AS_OF=date(2026,12,13)
URL="https://nwdp.nwic.gov.in/dataset/ff1f7483-583f-44f4-aa70-7c02b7c6a4fc/resource/bb91daa1-98e5-4870-ba07-f93806c8dbea/download/gwl_tel_6_hourly_punjab_gw_pb_2026_2030.csv"
LEVEL="Groundwater Level Telemetry 6 Hourly (meter)"
def extract(raw):
    wanted={str(ORIGIN),*(str(ORIGIN+timedelta(days=h)) for h in (30,60) )}
    parts=[]
    total=0
    last={}
    cols=["Station","District","Data Acquisition Time",LEVEL]
    for chunk in pd.read_csv(raw,usecols=cols,chunksize=60000):
        total+=len(chunk)
        chunk=chunk.loc[chunk.District.str.title().isin(DISTRICTS)].copy()
        chunk["district"]=chunk.District.str.title()
        chunk["timestamp"]=pd.to_datetime(chunk["Data Acquisition Time"],format="%d-%m-%Y %H:%M",errors="raise")
        for d,v in chunk.groupby("district").timestamp.max().items():
            last[d]=max(last.get(d,""),str(v))
        keep=chunk.timestamp.dt.strftime("%Y-%m-%d").isin(wanted)
        parts.append(chunk.loc[keep,["district","Station","timestamp",LEVEL]].rename(columns={"Station":"station",LEVEL:"level_m"}))
    samples=pd.concat(parts,ignore_index=True)
    samples.to_csv(SNAPSHOT,index=False,lineterminator="\n")
    with open(raw,"rb") as fh: digest=file_digest(fh,"sha256").hexdigest()
    (REPORT/"external_source.json").write_text(json.dumps(dict(url=URL,resource="bb91daa1-98e5-4870-ba07-f93806c8dbea",
        producer="Punjab Ground Water Department via National Water Data Portal",retrieved=str(AS_OF),source_rows=total,
        sha256=digest,latest_timestamp_by_district=last,retained_source_rows=len(samples)),indent=2))

def main():
    if len(sys.argv)>1:extract(sys.argv[1])
    df=pd.read_csv(SNAPSHOT,parse_dates=["timestamp"])
    df["day"]=df.timestamp.dt.date
    df["level_m"]=pd.to_numeric(df.level_m,errors="coerce")
    valid=df.level_m.between(-200,200)&df.level_m.ne(0)
    clean=df.loc[valid].drop_duplicates(["district","station","timestamp","level_m"])
    conflicting=clean.duplicated(["district","station","timestamp"],keep=False)
    clean=clean.loc[~conflicting]
    daily=clean.groupby(["district","station","day"]).level_m.median().unstack("day")
    rows=[]; pairs=[]
    for district in DISTRICTS:
        frozen=issue_forecast(district,field_screen=False)
        for fc in frozen:
            assert fc["reference"]==str(ORIGIN)
            h=fc["horizon"]; target=ORIGIN+timedelta(days=h)
            g=daily.loc[daily.index.get_level_values(0)==district].copy()
            g=g.reindex(columns=[ORIGIN,target]).dropna()
            both=len(g)
            eligible=g.loc[(g[ORIGIN]<0)&(g[target]<0)] if target<=AS_OF else g.iloc[:0]
            delta=fc["point"]-fc["current"]
            row=dict(district=district,horizon=h,reference=str(ORIGIN),target=str(target),status="future" if target>AS_OF else "elapsed",
                     provider=fc["model"],predicted_depth_change_m=delta,radius_m=fc.get("pooled_radius",fc["radius"]),both_dates=both,n=len(eligible))
            if len(eligible):
                actual=(eligible[ORIGIN]-eligible[target]).to_numpy()
                err=delta-actual
                row.update(rmse_m=float(np.sqrt(np.mean(err**2))),mae_m=float(np.mean(abs(err))),bias_m=float(err.mean()),
                    persistence_rmse_m=float(np.sqrt(np.mean(actual**2))),coverage_pct=float(100*np.mean(abs(err)<=row["radius_m"])),
                    seasonal_radius_m=fc["radius"],seasonal_coverage_pct=float(100*np.mean(abs(err)<=fc["radius"])),
                    opposite_sign_rmse_m=float(np.sqrt(np.mean((delta+actual)**2))),
                    magnitude_mae_m=float(np.mean(abs(abs(delta)-abs(actual)))))
                for (_,station),r in eligible.iterrows():
                    pairs.append(dict(district=district,station=station,horizon=h,issue_level_m=r[ORIGIN],target_level_m=r[target],
                        predicted_depth_change_m=delta,conditional_measured_change_m=r[ORIGIN]-r[target]))
            rows.append(row)
    result=dict(protocol="Fixed-origin retrospective transfer of district change to individual wells; signed-level convention conditional.",
                invalid_or_zero_rows=int((~valid).sum()),conflicting_timestamp_rows=int(conflicting.sum()),
                station_horizon_pairs=len(pairs),unique_wells=len({(p["district"],p["station"]) for p in pairs}),cells=rows)
    (REPORT/"external_validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    pd.DataFrame(pairs).to_csv(REPORT/"external_pairs.csv",index=False,lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":main()

