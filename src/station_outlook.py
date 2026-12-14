"""Station-native levels. Never infer depth below a farm from an unlevelled sensor."""
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def observations():
    return pd.read_csv(ROOT/"data/station_daily.csv")

@lru_cache(maxsize=1)
def evaluation():
    return json.loads((ROOT/"reports/station_evaluation.json").read_text())

def outlook(district, station, horizon, today=None):
    today=today or date.today()
    data=observations()
    subset=data[(data.district==district)&(data.station==station)&(data.date<=today.isoformat())]
    if subset.empty:return None
    row=subset.sort_values("date").iloc[-1]
    origin=date.fromisoformat(row.date)
    cell=next(c for c in evaluation()["cells"] if c["district"]==district and c["horizon"]==horizon)
    # Deliberately withhold operational bands unless observed support and timing pass.
    status="Measured station outlook"
    if (today-origin).days>7 or origin+timedelta(days=horizon)<=today:status="Archived station reading"
    elif cell["test_n"]<20 or cell["test_stations"]<3 or cell.get("coverage_pct",0)<80:status="Insufficient held-out coverage or sample"
    level=float(row["median"])
    radius=cell.get("radius_m") if status=="Measured station outlook" else None
    return dict(status=status,origin=str(origin),target=str(origin+timedelta(days=horizon)),level=level,
                low=level-radius if radius is not None else None,high=level+radius if radius is not None else None,cell=cell)

def render(district,horizon):
    import streamlit as st
    with st.expander("Measured monitoring station · date, native level and outlook"):
        data=observations()
        group=data[data.district==district]
        names=group.groupby("station").date.max().sort_values(ascending=False).index.tolist()
        station=st.selectbox("Monitoring station",names)
        row=outlook(district,station,horizon)
        if not row:
            st.info("No dated reading available by today.")
            return
        cell=row["cell"]
        st.write(f"{row['origin']} · daily median {row['level']:.2f} m on the station's recorded scale.")
        st.caption("Station zero and its relation to ground level are undocumented. Keep this reading separate from farm water depth and pump intake.")
        if row["low"] is None:st.warning(row["status"]+". A current station interval is withheld.")
        else:st.write(f"Hold-last-reading estimate for {row['target']}: {row['level']:.2f} m. Empirical interval {row['low']:.2f} to {row['high']:.2f} m.")
        st.caption("Display rule: reading within seven days, at least 20 later pairs from three stations, and at least 80% observed coverage. These are screening thresholds, not a coverage guarantee.")
        st.caption(f"Nominal 90% band · {cell.get('coverage_pct',0):.1f}% held-out coverage · width {cell.get('width_m',0):.2f} m · {cell['test_n']} pairs from {cell['test_stations']} held-out stations. Repeated dates and nearby wells can share conditions.")
        series=group[group.station==station].set_index("date")["median"].sort_index()
        st.line_chart(series,y_label="Station-native level (m)",x_label="Reading date")

