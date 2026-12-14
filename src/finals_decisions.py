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
    try:outlook=issue_forecast(base.district)
    except (OSError,ValueError,KeyError):outlook=None
    from .pump_limits import farm_limit
    limit, outlook = farm_limit(outlook, outcome.gw_draft_m3, terms)
    from .pump_limits import enforce_water
    enforce_water(money, limit, outlook)
    return base,outcome,money,0

def frontier(records):
    frame=pd.DataFrame(records)
    if frame.empty:return frame
    # Two objectives, maximize first-year cash and minimize pumping. Keep all ties.
    eligible=frame[frame["feasible"].fillna(True).astype(bool)] if "feasible" in frame else frame
    ranks=eligible.groupby("pumping_m3").first_year.max().sort_index()
    prior=ranks.cummax().shift(fill_value=float("-inf"))
    frame["pareto"]=(frame.first_year==frame.pumping_m3.map(ranks))&(frame.first_year>frame.pumping_m3.map(prior))
    frame["pareto"]=frame["pareto"] & frame.index.isin(eligible.index)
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


def paired_sensitivity(base, plan, terms):
    """Both rotations face the same shock. The cost overrun applies on newly switched hectares."""
    from dataclasses import replace
    baseline_out, proposed = evaluate(base), evaluate(plan)
    rows=[]
    trials=[
        ("Normal",terms,"Normal"),
        ("Crop price -5%",replace(terms,yield_shock_pct=0,price_shock_pct=5,input_shock_pct=0),"Moderate"),
        ("Yield -5%",replace(terms,yield_shock_pct=5,price_shock_pct=0,input_shock_pct=0),"Moderate"),
        ("Cultivation cost +10%",replace(terms,yield_shock_pct=0,price_shock_pct=0,input_shock_pct=10),"Moderate"),
        ("Receipts one month later",replace(terms,sale_delay=min(12,terms.sale_delay+1)),"Normal"),
        ("Switching cost +20%",replace(terms,switching_per_ha=terms.switching_per_ha*1.2),"Normal"),
        ("Severe combined downside",terms,"Severe")]
    for label,inputs,which in trials:
        sel=cashflow(base,plan,baseline_out,proposed,inputs)
        ref=cashflow(base,base,baseline_out,baseline_out,inputs)
        a,b=sel["monthly_cases"][which],ref["monthly_cases"][which]
        delta=a["first_year_cash"]-b["first_year_cash"]
        rows.append(dict(case=label,plan_year1_INR=round(a["first_year_cash"],2),retain_year1_INR=round(b["first_year_cash"],2),
                         difference_INR=round(delta,2),parity_support_INR=round(max(0,-delta),2),
                         full_term_opening_INR=round(a["required_opening_cash"],2),new_EMI_INR=round(sel["emi"],2),
                         meets_EMI_limit=sel["emi"]<=inputs.monthly_limit+1e-6))
    return rows
