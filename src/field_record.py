"""Local, anonymised evidence and recurring seasonal schedules."""
from datetime import date
from math import isfinite
from .crop_library import CROPS

def verify_shares(a):
    if not isinstance(a,dict) or not a or not all(c in CROPS and type(v) in (int,float) and isfinite(v) and 0<=v<=1 for c,v in a.items()) or not any(a.values()):
        raise ValueError("Enter valid crop keys and finite shares between 0 and 1.")
    for season in ("Kharif","Rabi"):
        total=sum(v for c,v in a.items() if CROPS[c].season==season)
        if total and abs(total-1)>1e-6:raise ValueError("Shares for each planted main season must sum to 1.")
    from .farm_twin import summer_capacity
    if a.get("pulses",0)>summer_capacity(a)+1e-8:raise ValueError("Summer pulses exceed the available rotation calendar.")

TEXT=("case_id","input_source","adviser","buyer","intended","feedback")
def clean(record):
    if not isinstance(record,dict) or set(record)-set(TEXT)-{"cycle_start","adviser_date","quote_date","quote_inr_q","costs","receipts","review","assessment_date","confirmed_inputs","debt_payments","crop_evidence"}:
        raise ValueError("Unknown field in farm record.")
    out={}
    for key in TEXT:
        v=record.get(key,"")
        if not isinstance(v,str) or len(v)>800:
            raise ValueError("Use short anonymised text for "+key)
        if v.strip():out[key]=v.strip()
    def parsed(v):
        try:return date.fromisoformat(str(v))
        except ValueError as exc:raise ValueError("Use calendar dates in YYYY-MM-DD format.") from exc
    start=parsed(record.get("cycle_start","2026-06-01"))
    if start.month!=6 or start.day!=1:raise ValueError("Use 1 June for the start of the financial year.")
    if record:out["cycle_start"]=str(start)
    for key in ("adviser_date","quote_date","assessment_date"):
        if record.get(key):
            d=parsed(record[key])
            if d>date.today():raise ValueError("Evidence cannot be dated in the future.")
            out[key]=str(d)
    quote=record.get("quote_inr_q")
    if quote is not None:
        if type(quote) not in (float,int) or not isfinite(quote) or not 0<quote<=100000:
            raise ValueError("Enter a positive farm-gate cotton quote in INR/quintal.")
        if not out.get("buyer") or not out.get("quote_date"):raise ValueError("Cotton quote needs a dated buyer reference.")
        out["quote_inr_q"]=float(quote)
    if record.get("review"):
        if record["review"] is not True or not out.get("adviser") or not out.get("adviser_date"):
            raise ValueError("Cotton suitability needs a dated adviser assessment.")
        out["review"]=True
    facts=record.get("crop_evidence",{})
    if isinstance(facts,list):
        if len(facts)>len(CROPS) or any(not isinstance(r,dict) or not isinstance(r.get("crop"),str) or not isinstance(r.get("status"),str) for r in facts):
            raise ValueError("Complete both columns of each crop assessment.")
        if len({r["crop"] for r in facts}) != len(facts):
            raise ValueError("Use one assessment per crop.")
        facts={r["crop"]:r["status"] for r in facts}
    if not isinstance(facts,dict) or not set(facts)<=set(CROPS):
        raise ValueError("Check crop names in the local evidence.")
    for crop, status in facts.items():
        if status not in ("Unsuitable","No buyer","Trial only","Reviewed and market checked"):
            raise ValueError("Choose a supported crop assessment.")
    if facts:
        if not out.get("adviser") or not out.get("adviser_date"):
            raise ValueError("Crop evidence needs a dated local assessment.")
        if "Reviewed and market checked" in facts.values() and not out.get("buyer"):
            raise ValueError("Record the buyer reference for a checked market.")
        out["crop_evidence"]=dict(facts)
    confirmed=record.get("confirmed_inputs",[])
    if not isinstance(confirmed,list) or any(k not in ("farm area","current crops","opening cash","household withdrawals","existing debt","pump reading and intake","transition budget","cultivation expenses","sale dates") for k in confirmed):raise ValueError("Unrecognized confirmed input.")
    if confirmed:
        if not out.get("input_source"):raise ValueError("Add the source and date for the confirmed inputs.")
        out["confirmed_inputs"]=sorted(set(confirmed))
    debt=record.get("debt_payments",[])
    if not isinstance(debt,list) or len(debt)>36:raise ValueError("Check the debt schedule.")
    if debt:
        out["debt_payments"]=[]
        for row in debt:
            if not isinstance(row,dict) or set(row)!={"date","inr"}:raise ValueError("Debt schedule requires date and INR.")
            dt=parsed(row["date"]);v=row["inr"]
            if not 0<=12*(dt.year-start.year)+dt.month-6<12 or type(v) not in (int,float) or not isfinite(v) or not 0<v<=10000000:raise ValueError("Debt payments need positive INR and a date in the first June–May year.")
            out["debt_payments"].append(dict(date=str(dt),inr=float(v)))
    for key in ("costs","receipts"):
        rows=record.get(key,[])
        if not isinstance(rows,list) or len(rows)>80:raise ValueError("Use at most 80 seasonal schedule entries.")
        seen=set(); saved=[]
        for row in rows:
            if not isinstance(row,dict) or set(row)!=( {"crop","date","inr_ha"} if key=="costs" else {"crop","date"} ):
                raise ValueError("Check the seasonal schedule columns.")
            crop=row["crop"]; dt=parsed(row["date"])
            index=12*(dt.year-start.year)+dt.month-6
            if crop not in CROPS or not 0<=index<24 or (key=="costs" and index>=12):
                raise ValueError("Costs belong in the first June–May cycle. Receipts may extend one more year.")
            uniq=crop if key=="receipts" else (crop,dt)
            if uniq in seen:raise ValueError("Combine duplicate crop/date entries.")
            seen.add(uniq)
            r={"crop":crop,"date":str(dt)}
            if key=="costs":
                v=row["inr_ha"]
                if type(v) not in (int,float) or not isfinite(v) or not 0<=v<=5000000:raise ValueError("Check the per-hectare expense.")
                r["inr_ha"]=float(v)
            saved.append(r)
        if saved:out[key]=saved
    return out

def cost_ha(scenario,crop):
    values=[r["inr_ha"] for r in scenario.field_record.get("costs",[]) if r["crop"]==crop]
    return sum(values) if values else CROPS[crop].gross_inr_ha-CROPS[crop].net_return_inr_ha

def month_index(record,stamp):
    d=date.fromisoformat(stamp);start=date.fromisoformat(record["cycle_start"])
    return 12*(d.year-start.year)+d.month-start.month

