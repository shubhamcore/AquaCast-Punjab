"""June–May cash flows. Timing and stress assumptions are explicit and shared by all exports."""
from itertools import accumulate
from .crop_library import CROPS
from .farm_twin import crop_gross
from .field_record import cost_ha,month_index

def project(outcome, terms, down, subsidy, emi, maintenance, adjustment, shocks=(0,0,0)):
    yield_loss, price_loss, cost_rise = shocks
    sale_factor = (1-yield_loss/100)*(1-price_loss/100)
    months = 12*terms.years
    flows = [-(emi+(terms.annual_debt+terms.household+maintenance)/12) for _ in range(months)]
    debt=outcome.scenario.field_record.get("debt_payments",[])
    if debt:
        for i in range(months):flows[i]+=terms.annual_debt/12
        for y in range(terms.years):
            for r in debt:flows[12*y+month_index(outcome.scenario.field_record,r["date"])]-=r["inr"]
    annual_debt=sum(r["inr"] for r in debt) if debt else terms.annual_debt
    flows[0] -= down+subsidy
    if terms.subsidy_delay<months:
        flows[terms.subsidy_delay] += subsidy
    crops = outcome.crop_area_ha
    record=outcome.scenario.field_record
    cultivation=sum(cost_ha(outcome.scenario,c)*area for c,area in crops.items())
    # The twin's only crop-specific gross adjustment is the paddy transplant penalty.
    gross_adjustment = outcome.crop_income_inr+cultivation-sum(crop_gross(outcome.scenario,c)*a for c,a in crops.items())
    for c,area in crops.items():
        spec=CROPS[c]
        harvest={"Kharif":4,"Rabi":10,"Zaid":11}[spec.season]
        costs=area*cost_ha(outcome.scenario,c)*(1+cost_rise/100)
        dated_costs=[(month_index(record,r["date"]),r["inr_ha"]*area*(1+cost_rise/100)) for r in record.get("costs",[]) if r["crop"]==c]
        cost_schedule=dated_costs or [(max(0,harvest-4),.6*costs),(harvest-1,.4*costs)]
        sales=next((month_index(record,r["date"]) for r in record.get("receipts",[]) if r["crop"]==c),harvest)+terms.sale_delay
        revenue=(area*crop_gross(outcome.scenario,c)+(gross_adjustment if c=="paddy" else 0))*sale_factor
        for year in range(terms.years):
            start=12*year
            for offset,amount in cost_schedule:
                flows[start+offset] -= amount
            receipt=start+sales
            if receipt<months:
                flows[receipt] += revenue
    for year in range(terms.years):
        receipt=year*12+10+terms.sale_delay
        if receipt<months:
            flows[receipt] += outcome.income_inr-outcome.crop_income_inr+adjustment
    cumulative=list(accumulate(flows))
    trough=min(0,min(cumulative))
    opening=terms.starting_cash
    return dict(first_year_cash=sum(flows[:12]),minimum_balance=None if opening is None else opening+trough,
                required_opening_cash=terms.reserve-trough,seasonal_opening_cash=terms.reserve-min(0,min(cumulative[:12])),
                annual_after_debt=(outcome.crop_income_inr+cultivation)*sale_factor-cultivation*(1+cost_rise/100)+outcome.income_inr-outcome.crop_income_inr+adjustment-maintenance-12*emi-annual_debt,
                yearly_cash=[round(sum(flows[i:i+12]),2) for i in range(0,months,12)],
                monthly_flow=[round(v,2) for v in flows],
                monthly_balance=[] if opening is None else [round(opening+v,2) for v in cumulative],
                liquidity_checked=opening is not None)

def cases(outcome,terms,down,subsidy,emi,maintenance,adjustment):
    moderate=(terms.yield_shock_pct,terms.price_shock_pct,terms.input_shock_pct)
    severe=tuple(min(100, max(floor,2*v)) for v,floor in zip(moderate,(15,15,10)))
    from .farm_twin import stress_pumping
    results={}
    for label,shock,rain in (("Normal",(0,0,0),None),("Moderate",moderate,"-10%"),("Severe",severe,"-40%")):
        pump=outcome.gw_draft_m3 if rain is None else max(outcome.gw_draft_m3,stress_pumping(outcome.scenario,rain))
        extra=(pump-outcome.gw_draft_m3)*terms.extra_pumping_inr_m3
        results[label]=dict(project(outcome,terms,down,subsidy,emi,maintenance+extra,adjustment,shock),
                            shocks=shock,weather=rain or outcome.scenario.rainfall,pumping_m3=pump,weather_cost=extra)
    return results

