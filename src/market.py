"""Read a farmer-supplied price history. All prices must use INR per quintal."""
from datetime import date
from io import BytesIO
import pandas as pd
from .crop_library import CROPS

def read_quotes(payload):
    if len(payload)>128000:
        raise ValueError("Price history is limited to 128 KB.")
    expected=["crop","market","date","min_inr_q","modal_inr_q","max_inr_q"]
    frame=pd.read_csv(BytesIO(payload),usecols=expected)
    if frame.empty or len(frame)>1000 or frame.isna().any().any():
        raise ValueError("Supply 1–1000 complete price rows.")
    frame["crop"]=frame.crop.astype(str).str.strip().str.lower()
    frame["market"]=frame.market.astype(str).str.strip()
    frame["date"]=pd.to_datetime(frame.date,format="%Y-%m-%d",errors="raise")
    if (not frame.crop.isin(CROPS).all() or not frame.market.str.len().between(1,80).all()
            or (frame.date.dt.date>date.today()).any() or frame.duplicated(["crop","market","date"]).any()):
        raise ValueError("Check the commodity, market and date. Duplicate quotes are ambiguous.")
    for c in expected[3:]:
        frame[c]=pd.to_numeric(frame[c],errors="raise")
        if not frame[c].between(0,100000).all():
            raise ValueError("Enter valid INR/quintal prices.")
    if ((frame.min_inr_q>frame.modal_inr_q)|(frame.modal_inr_q>frame.max_inr_q)).any():
        raise ValueError("Minimum must be at or below modal price, and modal at or below maximum.")
    return frame.sort_values("date")

def farm_gate_prices(frame,market,deduction_per_q):
    latest=frame.loc[frame.market==market].drop_duplicates("crop",keep="last")
    if latest.empty or not 0<=deduction_per_q<=100000 or (latest.modal_inr_q<deduction_per_q).any():
        raise ValueError("Check the market and per-quintal deductions.")
    return {r.crop:float((r.modal_inr_q-deduction_per_q)*10) for r in latest.itertuples()}

