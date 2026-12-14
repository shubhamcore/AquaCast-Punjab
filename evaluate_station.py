"""Reproduce station intervals. Optional first argument is the directory of original NWIC CSVs."""
from datetime import timedelta
from hashlib import sha256, file_digest
from pathlib import Path
from math import ceil
import json
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DISTRICTS = ["Sangrur", "Ludhiana", "Moga"]
DAILY = ROOT / "data/station_daily.csv"
MANUAL = ROOT / "data/manual_reference.csv"
REPORT = ROOT / "reports/station_evaluation.json"
META = ROOT / "reports/station_sources.json"

def ingest(folder):
    sources = {}
    for kind in ("telemetry", "manual_prior", "manual_latest"):
        raw = folder / (kind+".csv")
        meta = json.loads((folder / (kind+".json")).read_text())
        with raw.open("rb") as stream:
            digest=file_digest(stream,"sha256").hexdigest()
        frames=[]
        for chunk in pd.read_csv(raw,chunksize=75000,low_memory=False):
            district=chunk.District.str.title()
            chunk=chunk.loc[district.isin(DISTRICTS)].copy()
            chunk["level_m"]=pd.to_numeric(chunk.iloc[:,-1],errors="coerce")
            chunk["district"]=chunk.District.str.title()
            chunk["timestamp"]=pd.to_datetime(chunk["Data Acquisition Time"],format="%d-%m-%Y %H:%M",errors="coerce")
            frames.append(chunk[["district","Station","Latitude","Longitude","RL_MSL","timestamp","level_m"]])
        df=pd.concat(frames,ignore_index=True).rename(columns={"Station":"station"})
        sources[kind]=dict(url=meta["url"],sha256=digest,rows_three_districts=len(df),last_timestamp=str(df.timestamp.max()),datum_populated=int(df.RL_MSL.notna().sum()))
        if kind=="manual_prior":
            df.to_csv(MANUAL,index=False,lineterminator="\n")
        if kind!="telemetry":
            continue
        df=df.dropna(subset=["station","timestamp","level_m"])
        df=df[np.isfinite(df.level_m)].drop_duplicates(["district","station","timestamp","level_m"])
        df=df[~df.duplicated(["district","station","timestamp"],keep=False)]
        # Station name plus district is the provider identifier. Exclude names assigned to multiple coordinates.
        gr=["district","station"]
        varying=df.groupby(gr)[["Latitude","Longitude"]].transform("nunique").gt(1).any(axis=1)
        df=df[~varying].copy()
        df["date"]=df.timestamp.dt.strftime("%Y-%m-%d")
        daily=df.groupby(gr+["date"]).level_m.agg(["median","count"]).reset_index()
        daily[daily["count"]>=2].to_csv(DAILY,index=False,float_format="%.6f",lineterminator="\n")
    META.write_text(json.dumps(sources,indent=2))

def held_station(name):
    return int.from_bytes(sha256(name.encode()).digest()[:4],"big")%4==0

def evaluate(daily):
    df=daily.copy()
    df["date"]=pd.to_datetime(df["date"])
    df["holdout"]=df.station.map(held_station)
    keys=["district","station"]
    results=[]
    for h in [30,60,90]:
        future=df[keys+["date","median"]].rename(columns={"median":"future_m"})
        future["date"]-=pd.Timedelta(days=h)
        pairs=df.merge(future,on=keys+["date"],validate="one_to_one")
        pairs=pairs[(pairs.date-pd.Timestamp("2026-01-01")).dt.days.mod(14)==0].copy()
        pairs["target"]=pairs.date+pd.Timedelta(days=h)
        pairs["error"]=(pairs.future_m-pairs["median"]).abs()
        for district in DISTRICTS:
            part=pairs[pairs.district==district]
            cal=part[(~part.holdout)&(part.target<"2026-09-01")]
            test=part[part.holdout & (part.date>="2026-09-01")]
            n=len(cal)
            row=dict(district=district,horizon=h,calibration_n=n,calibration_stations=int(cal.station.nunique()),
                     test_n=len(test),test_stations=int(test.station.nunique()),test_origins=int(test.date.nunique()),
                     last_cal_target=str(cal.target.max().date()) if n else None,first_test_origin=str(test.date.min().date()) if len(test) else None)
            if n>=30 and cal.station.nunique()>=3:
                rank=min(n,ceil(.90*(n+1)))
                radius=float(cal.error.sort_values().iloc[rank-1])
                row.update(radius_m=radius,width_m=2*radius)
                if len(test):
                    row.update(coverage_pct=float(100*(test.error<=radius).mean()),station_persistence_rmse_m=float(np.sqrt((test.error**2).mean())),
                               mean_interval_score_m=float((2*radius+20*(test.error-radius).clip(lower=0)).mean()))
            results.append(row)
    return results

if __name__=="__main__":
    if len(sys.argv)>1:ingest(Path(sys.argv[1]))
    df=pd.read_csv(DAILY)
    cells=evaluate(df)
    doc=dict(target_coverage_pct=90,method="Native-level persistence with earlier district/horizon absolute-change calibration; disjoint stations and time. No groundwater datum conversion.",daily_rows=len(df),stations=int(df.groupby(["district","station"]).ngroups),latest=df.groupby("district").date.max().to_dict(),cells=cells)
    REPORT.write_text(json.dumps(doc,indent=2,allow_nan=False))
    print(json.dumps(doc,indent=1))

