"""Standalone Unicode field report. Native browser fonts shape Hindi and Punjabi."""
from html import escape

def case_html(data):
    def e(v):return escape(str(v),quote=True)
    field=data["baseline"].get("field_record",{})
    finance=data["finance"]
    rows="".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k,v in [
        ("Profile",data["profile"]),("Plan",data["priority"]),("Farm area",f"{data['baseline']['hectares']:g} ha"),
        ("Evidence reference",field.get("input_source","Illustrative or undocumented")),
        ("Inputs checked by respondent",", ".join(field.get("confirmed_inputs",[])) or "None recorded"),
        ("Decision before demonstration",field.get("intended","Awaiting field interview")),
        ("What happened afterwards",field.get("feedback","Awaiting dated follow-up")),
        ("Normal first-year net",f"INR {finance['first_year_cash']:,.2f}"),
        ("Severe first-year net",f"INR {finance['monthly_cases']['Severe']['first_year_cash']:,.2f}"),
        ("Opening cash",data["terms"].get("starting_cash") if data["terms"].get("starting_cash") is not None else "Unknown"),
        ("Adviser",field.get("adviser","No assessment recorded")),("Buyer",field.get("buyer","No offer recorded"))])
    sections="".join("<section><h2>"+e(k)+"</h2><ul>"+"".join("<li>"+e(line)+"</li>" for line in lines)+"</ul></section>" for k,lines in data["sections"].items() if k!="Field case and evidence")
    return ("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>AquaCast farm case</title>"
        "<style>body{font:16px/1.5 system-ui,'Nirmala UI',sans-serif;max-width:820px;margin:32px auto;padding:0 18px;color:#15392f}h1{font-size:2rem}h2{font-size:1.2rem}th,td{text-align:left;vertical-align:top;padding:.55rem;border-bottom:1px solid #bdcfc5}th{width:36%}table{width:100%;border-collapse:collapse}section{margin-top:2rem}li{overflow-wrap:anywhere}@media print{h2{break-after:avoid}tr,li{break-inside:avoid}}</style>"
        f"<main><h1>AquaCast farm decision record</h1><p>{e(field.get('case_id','Illustrative or unverified case'))} · {e(data['id'])} · Engine {e(data['version'])} · {e(data['generated'])}</p><table>{rows}</table>{sections}</main></html>")

