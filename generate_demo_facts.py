"""Regenerate the numbers used in the RISE script from the app's decision logic."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import json

from src.action_plan import Terms, VERSION, alternatives, scenario_id
from src.farm_twin import baseline, evaluate


def main():
    current = baseline("Sangrur", 2.0)
    terms = Terms()
    options, total, feasible = alternatives(current, terms)
    plan, result, finance, _ = options["Balanced Sustainability"]
    before = evaluate(current)
    facts = dict(version=VERSION, generated=datetime.now(timezone.utc).isoformat(),
                 case="Illustrative Sangrur 2 ha cash-only demo",
                 scenario_id=scenario_id(current, plan, terms), baseline=asdict(current),
                 proposed=asdict(plan), terms=asdict(terms), searched=total, feasible=feasible,
                 before=dict(pumping_m3=before.gw_draft_m3, annual_income_inr=before.income_inr,
                             emissions_t_co2e=before.co2e_t),
                 after=dict(pumping_m3=result.gw_draft_m3, annual_income_inr=result.income_inr,
                            emissions_t_co2e=result.co2e_t), finance=finance)
    import pandas as pd
    from src.finals_decisions import benchmark,break_even,paired_sensitivity
    pd.DataFrame(paired_sensitivity(current,plan,terms)).to_csv("reports/paired_sensitivity.csv",index=False)
    rows=[];thresholds=[]
    for title,(farm,out,money,_) in {"Retain current rotation":benchmark(current,terms),**options}.items():
        key=scenario_id(current,farm,terms)
        rows.append(dict(priority=title,id=key,feasible=money["feasible"],pumping_cap_m3=money["pumping_cap_m3"],moderate_pumping_m3=money["monthly_cases"]["Moderate"]["pumping_m3"],severe_pumping_m3=money["monthly_cases"]["Severe"]["pumping_m3"],rotation=json.dumps(farm.areas_ha(),sort_keys=True),pumping_m3=out.gw_draft_m3,annual_cash=money["annual_cash"],first_year_cash=money["first_year_cash"],npv=money["npv"],year_one_support=money["break_even_year_one_grant"],npv_support=money["break_even_npv_grant"],severe_first_year=money["monthly_cases"]["Severe"]["first_year_cash"],severe_required_opening=money["monthly_cases"]["Severe"]["required_opening_cash"]))
        thresholds.extend(dict(priority=title,id=key,**r) for r in break_even(current,farm,money,terms))
    pd.DataFrame(rows).to_csv("reports/priority_comparison.csv",index=False)
    pd.DataFrame(thresholds).to_csv("reports/price_yield_parity.csv",index=False)
    Path("reports/deck_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
