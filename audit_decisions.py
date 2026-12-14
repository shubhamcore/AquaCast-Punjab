"""Stress the exact demonstrated rotation without refitting or selecting a new winner."""
from dataclasses import replace
from pathlib import Path
import json
import pandas as pd
from src.action_plan import Terms,cashflow
from src.farm_twin import FarmScenario,evaluate

def main():
    root=Path(__file__).resolve().parent/"reports"
    f=json.loads((root/"deck_facts.json").read_text())
    b,p=FarmScenario(**f["baseline"]),FarmScenario(**f["proposed"])
    t=Terms(**f["terms"])
    cases=[("Demo",b,p,t),
           ("10% lower yield",b,p,replace(t,yield_shock_pct=10)),
           ("10% lower sale price",b,p,replace(t,price_shock_pct=10)),
           ("25% higher cultivation cost",b,p,replace(t,input_shock_pct=25)),
           ("Crop failure: no harvested sales",b,p,replace(t,yield_shock_pct=100)),
           ("Two-month sale delay",b,p,replace(t,sale_delay=2)),
           ("40% rainfall deficit",replace(b,rainfall="-40%"),replace(p,rainfall="-40%"),t),
           ("Delayed monsoon",replace(b,rainfall="delayed"),replace(p,rainfall="delayed"),t),
           ("Working-capital test",b,p,replace(t,starting_cash=100000,reserve=25000)),
           ("Counterfactual financed drip 8%",b,replace(p,irrigation="drip"),replace(t,budget=25000,monthly_limit=9000,annual_rate=8)),
           ("Counterfactual financed drip 14%",b,replace(p,irrigation="drip"),replace(t,budget=25000,monthly_limit=9000,annual_rate=14))]
    rows=[]
    for title,base,plan,terms in cases:
        current,out=evaluate(base),evaluate(plan)
        m=cashflow(base,plan,current,out,terms)
        from src.pump_limits import farm_limit, enforce_water
        from src.adaptive import issue_forecast
        limit,driver=farm_limit(issue_forecast(base.district),current.gw_draft_m3,terms)
        enforce_water(m,limit,driver)
        rows.append(dict(cap_m3=limit.cap_m3,moderate_m3=m["monthly_cases"]["Moderate"]["pumping_m3"],severe_m3=m["monthly_cases"]["Severe"]["pumping_m3"],case=title,baseline_draft_m3=current.gw_draft_m3,planned_draft_m3=out.gw_draft_m3,
                         baseline_first_year=m["baseline_first_year"],**{k:m[k] for k in ("first_year_cash","annual_cash","baseline_stressed","stressed_cash","minimum_balance","emi","npv","feasible")}))
    pd.DataFrame(rows).to_csv(root/"decision_stress.csv",index=False)
    print(pd.DataFrame(rows)[["case","emi","minimum_balance","feasible"]].to_string(index=False))
if __name__=="__main__":main()

