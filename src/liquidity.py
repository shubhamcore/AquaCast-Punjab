"""Monthly cash timing for one illustrative June–May rotation, in rupees."""
from .crop_library import CROPS
from .farm_twin import crop_gross

def project(outcome, terms, down, subsidy, emi, maintenance, adjustment):
    months = 12 * terms.years
    flows = [-(emi + (terms.annual_debt + terms.household + maintenance) / 12)
             for _ in range(months)]
    flows[0] -= down + subsidy
    if terms.subsidy_delay < months:
        flows[terms.subsidy_delay] += subsidy
    raw_gross = 0
    for crop, area in outcome.crop_area_ha.items():
        spec = CROPS[crop]
        harvest = {"Kharif": 4, "Rabi": 10, "Zaid": 11}[spec.season]
        costs = area * (spec.gross_inr_ha - spec.net_return_inr_ha)
        revenue = area * crop_gross(outcome.scenario, crop)
        raw_gross += revenue
        for year in range(terms.years):
            start = 12 * year
            flows[start + max(0, harvest-4)] -= costs * .6
            flows[start + harvest-1] -= costs * .4
            payment = start + harvest + terms.sale_delay
            if payment < months:
                flows[payment] += revenue
    # Residue income, transplant penalty and farmer-reported annual adjustment.
    costs = sum((CROPS[k].gross_inr_ha-CROPS[k].net_return_inr_ha)*a for k,a in outcome.crop_area_ha.items())
    for year in range(terms.years):
        payment = year*12 + 10 + terms.sale_delay
        if payment < months:
            flows[payment] += outcome.income_inr + costs - raw_gross + adjustment
    balance = terms.starting_cash or 0
    minimum = balance
    balances = []
    for value in flows:
        balance += value
        minimum = min(minimum,balance)
        balances.append(round(balance,2))
    return dict(first_year_cash=sum(flows[:12]), minimum_balance=minimum if terms.starting_cash is not None else None,
                yearly_cash=[round(sum(flows[i:i+12]),2) for i in range(0,months,12)],
                monthly_balance=balances[:12] if terms.starting_cash is not None else [],
                liquidity_checked=terms.starting_cash is not None)

