"""Catalogue bundled files, station holdings and point-in-time evaluation opportunities."""
from hashlib import sha256
from pathlib import Path
import json
import pandas as pd
from src import telemetry_ingest as ti
from src.adaptive import ROOT, HORIZONS, FOLDS, evidence

def main():
    obs=ti.load_groundwater_observations().drop_duplicates(["station","date"])
    holdings=[]
    for station, group in obs.groupby("station"):
        dates=set(group.date)
        pairs={str(h):sum(1 for t in dates if t>=pd.Timestamp(FOLDS[0][2]) and t+pd.Timedelta(days=h) in dates) for h in HORIZONS}
        holdings.append(dict(station=station,n=len(group),first=str(group.date.min().date()),last=str(group.date.max().date()),
                             depth_min_m=group.gw_level_mbgl.min(),depth_max_m=group.gw_level_mbgl.max(),outer_exact_pairs=pairs))
    catalog=[]
    for p in sorted((ROOT/"data").rglob("*")):
        if not p.is_file(): continue
        item=dict(file=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
        if p.name=="external_october_station_readings.csv":
            frame=pd.read_csv(p)
            item.update(kind="Measured six-hourly station telemetry, evaluation subset",records=len(frame),first=frame.timestamp.min(),last=frame.timestamp.max(),units="signed groundwater level in metres, datum/sign requires confirmation",source=json.loads((ROOT/"reports/external_source.json").read_text())["url"])
        elif p.name=="punjab_historical_kapas.csv":
            frame=pd.read_csv(p);item.update(kind="Dated secondary-market APMC seed cotton prices",records=len(frame),first=frame.date.min(),last=frame.date.max(),units="INR/quintal",source="Dated published cotton market circulars; see reports/MARKET.md for both documents.")
        elif p.suffix==".xlsx":
            f=ti.parse_wris_excel(p)
            item.update(kind="Supplied WRIS station extract",records=len(f),first=str(f.ts.min()),last=str(f.ts.max()),
                        units=("m below ground" if p.name.startswith("Ground") else "mm" if p.name.startswith("Rain") else "degrees C"),source="India-WRIS; station and download details in workbook")
        elif p.suffix==".geojson":
            item.update(kind="Supplied spatial layer",records=len(json.loads(p.read_text(encoding="utf-8-sig"))["features"]),source="Attribution and redistribution terms require original layer metadata")
        elif p.parent.name in ("adaptive","processed") and p.suffix==".csv":
            f=pd.read_csv(p)
            item.update(kind="Reconstructed district time series",records=len(f),first=str(f.date.min()),last=str(f.date.max()),
                        measured_rain_days=int((f.rainfall_src=="telemetry").sum()),measured_temp_days=int((f.temp_src=="telemetry").sum()),
                        units="Groundwater m below ground, rainfall mm/day, temperature Celsius", missing_cells=int(f.isna().sum().sum()),
                        source="AquaCast district reconstruction, station weather plus model gap fill")
        else:
            item.update(kind={"raw_telemetry":"Supplied temperature telemetry","rasters":"Supplied geospatial raster","processed":"Derived metadata"}.get(p.parent.name,"Supplied reference"),source="Bundled input; original publisher and license require verification")
        catalog.append(item)
    (ROOT/"reports/data_inventory.json").write_text(json.dumps(catalog,indent=2))
    (ROOT/"reports/measured_wells.json").write_text(json.dumps(holdings,indent=2))
    rows=[]
    for d,data in evidence().items():
        for h in HORIZONS:
            for fold,f in enumerate(data[str(h)],1):
                for model,metrics in f["candidates"].items():
                    rows.append(dict(district=d,horizon=h,fold=fold,selected=model==f["selected"],model=model,**metrics))
    pd.DataFrame(rows).to_csv(ROOT/"reports/model_scores.csv",index=False)
    print(len(catalog),"files;",len(obs),"unique station-date measurements;",len(holdings),"station series;",len(rows),"model evaluation rows")
    print("Exact same-station outer pairs:",{h:sum(s["outer_exact_pairs"][str(h)] for s in holdings) for h in HORIZONS})

if __name__=="__main__": main()

