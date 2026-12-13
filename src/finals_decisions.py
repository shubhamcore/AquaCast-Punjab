from dataclasses import asdict
import pandas as pd
from .field_record import month_index
from .crop_library import CROPS
from .farm_twin import crop_gross,evaluate
from .action_plan import cashflow

def benchmark(base,terms):
    outcome=evaluate(base)
    money=cashflow(base,base,outcome,outcome,terms)
    from .adaptive import issue_forecast
    from .pump_limits import pump_limit
    try:outlook=issue_forecast(base.district)[-1]
    except (OSError,ValueError,KeyError):outlook=None
    limit=pump_limit(outlook,outcome.gw_draft_m3,depth=terms.pump_depth,intake=terms.intake,flow=terms.flow,hours=terms.hours)
    within=limit.cap_m3 is None or outcome.gw_draft_m3<=limit.cap_m3+1e-6
    if terms.flow is not None and terms.hours is not None:within=within and all(v["pumping_m3"]<=terms.flow*terms.hours+1e-6 for v in money["monthly_cases"].values())
    money.update(forecast=outlook,pumping_cap_m3=limit.cap_m3,pumping_reason=limit.reason,feasible=bool(money["feasible"] and within))
    return base,outcome,money,0

def frontier(records):
    frame=pd.DataFrame(records)
    if frame.empty:return frame
    # Two objectives, maximize first-year cash and minimize pumping. Keep all ties.
    ranks=frame.groupby("pumping_m3").first_year.max().sort_index()
    prior=ranks.cummax().shift(fill_value=float("-inf"))
    frame["pareto"]=(frame.first_year==frame.pumping_m3.map(ranks))&(frame.first_year>frame.pumping_m3.map(prior))
    return frame

def break_even(base,plan,finance,terms):
    gap=finance["baseline_first_year"]-finance["first_year_cash"]
    out=evaluate(plan)
    total_gross=sum(crop_gross(plan,c)*a for c,a in out.crop_area_ha.items())
    paddy_adjust=finance["gross"]-total_gross
    result=[]
    for c,a in out.crop_area_ha.items():
        spec=CROPS[c]
        revenue=a*crop_gross(plan,c)+(paddy_adjust if c=="paddy" else 0)
        if a<=0:continue
        unit=crop_gross(plan,c)/spec.yield_t_ha
        if unit<=0:continue
        tonnes=revenue/unit
        sale=next((month_index(plan.field_record,r["date"]) for r in plan.field_record.get("receipts",[]) if r["crop"]==c),
                  {"Kharif":4,"Rabi":10,"Zaid":11}[spec.season])+terms.sale_delay
        if sale<12 and tonnes>0:
            result.append(dict(crop=c,assumed_INR_t=round(unit,2),break_even_INR_t=round(max(0,unit+gap/tonnes),2),
                assumed_t_ha=round(tonnes/a,3),break_even_t_ha=round(max(0,(revenue+gap)/(unit*a)),3)))
    return result

