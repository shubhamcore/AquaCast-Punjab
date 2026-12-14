"""Cash-flow constraints and versioned action plans for the three pilot districts."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isfinite, expm1, log1p
from pathlib import Path

from .farm_twin import evaluate
from .optimizer import IRRIGATION_CAPEX_INR_PER_HA, RESIDUE_CAPEX_INR_PER_HA, optimize

VERSION = "3.2.0"
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Terms:
    budget: float = 10000
    monthly_limit: float = 0
    annual_debt: float = 0
    income_floor: float = 0
    annual_rate: float = 10
    years: int = 5
    subsidy: float = 0
    maintenance_pct: float = 2
    switching_per_ha: float = 2500
    minimum_yield: float = 0
    minimum_down_pct: float = 10
    current_income: float | None = None
    max_climate_risk: float = 100
    yield_shock_pct: float = 5
    price_shock_pct: float = 5
    drip_quote: float | None = None

    input_shock_pct: float = 0
    extra_pumping_inr_m3: float = 0
    transition_limit_pct: float = 100
    starting_cash: float | None = None
    reserve: float = 0
    household: float = 0
    subsidy_delay: int = 0
    sale_delay: int = 0
    pump_depth: float | None = None
    intake: float | None = None
    flow: float | None = None
    hours: float | None = None

    def __post_init__(self):
        if not 0<=self.transition_limit_pct<=100:
            raise ValueError("Check the seasonal transition limit.")
        optional={"current_income","drip_quote","starting_cash","pump_depth","intake","flow","hours"}
        if any(value is None and key not in optional for key,value in asdict(self).items()):
            raise ValueError("A required financial input is missing.")
        values = [v for v in asdict(self).values() if v is not None]
        if not all(isfinite(v) and v >= 0 for v in values) or not 1 <= self.years <= 30:
            raise ValueError("Use finite non-negative inputs and a term of 1–30 years.")
        if any(type(n) is not int for n in (self.years,self.sale_delay,self.subsidy_delay)) or max(self.sale_delay,self.subsidy_delay)>12:
            raise ValueError("Enter whole months of delay from 0 to 12.")
        if max(self.maintenance_pct, self.minimum_down_pct, self.max_climate_risk,
               self.yield_shock_pct, self.price_shock_pct,self.input_shock_pct) > 100:
            raise ValueError("Percentages and risk must be between 0 and 100.")


def monthly_payment(principal, annual_rate, years):
    n = 12 * years
    rate = annual_rate / 1200
    return principal / n if rate == 0 else principal * rate / (-expm1(-n * log1p(rate)))


def transition_cost(base, plan, terms):
    equipment = (IRRIGATION_CAPEX_INR_PER_HA[plan.irrigation] * base.hectares
                 if plan.irrigation != base.irrigation else 0)
    if plan.irrigation == "drip" and base.irrigation != "drip" and terms.drip_quote is not None:
        equipment = terms.drip_quote
    residue = (RESIDUE_CAPEX_INR_PER_HA[plan.residue] * base.hectares
               if plan.residue != base.residue else 0)
    current_area, proposed_area = base.areas_ha(), plan.areas_ha()
    new_area = sum(max(0, area - current_area.get(crop, 0))
                   for crop, area in proposed_area.items())
    return equipment, residue + new_area * terms.switching_per_ha


def cashflow(base, plan, current, proposed, terms):
    from .crop_library import CROPS

    if base.field_record.get("debt_payments"):
        terms=replace(terms,annual_debt=sum(r["inr"] for r in base.field_record["debt_payments"]))
    equipment, other = transition_cost(base, plan, terms)
    capex = equipment + other
    subsidy = min(equipment, terms.subsidy)
    net_capex = capex - subsidy
    down = min(net_capex, terms.budget)
    principal = net_capex - down
    emi = monthly_payment(principal, terms.annual_rate, terms.years)
    maintenance = equipment * terms.maintenance_pct / 100
    # Late-transplant losses reduce grain yield (and revenue) while cultivation costs stay fixed.
    from .field_record import cost_ha
    cultivation = sum(cost_ha(plan,c) * area
                      for c, area in proposed.crop_area_ha.items())
    gross = proposed.crop_income_inr + cultivation
    observed_income = current.income_inr if terms.current_income is None else terms.current_income
    operating = proposed.gw_draft_m3 * terms.extra_pumping_inr_m3
    base_operating = current.gw_draft_m3 * terms.extra_pumping_inr_m3
    if terms.current_income is None:
        observed_income -= base_operating
    adjusted_income = observed_income + proposed.income_inr-current.income_inr + base_operating-operating
    stressed_gross = gross * (1 - terms.yield_shock_pct / 100) * (1 - terms.price_shock_pct / 100)
    after_debt = adjusted_income - maintenance - 12 * emi - terms.annual_debt
    stress_cash = after_debt - (gross - stressed_gross) - cultivation*terms.input_shock_pct/100
    gain = adjusted_income - observed_income - maintenance
    from .liquidity import cases, project
    monthly_cases = cases(proposed, terms, down, subsidy, emi, maintenance + operating, observed_income-current.income_inr+base_operating)
    ledger = monthly_cases["Normal"]
    base_cases = cases(current,terms,0,0,0,base_operating,observed_income-current.income_inr+base_operating)
    base_ledger=base_cases["Normal"]
    stress_cash=monthly_cases["Moderate"]["annual_after_debt"]
    # Discount annual incremental equity flows, with the immediate contribution at time zero.
    npv = -down + sum((cash-base_cash+(down if i==0 else 0))/(1.08**(i+1))
                      for i,(cash,base_cash) in enumerate(zip(ledger["yearly_cash"],base_ledger["yearly_cash"])))
    base_cost = sum(cost_ha(base,k)*a for k,a in current.crop_area_ha.items())
    loss_fraction = 1 - (1-terms.yield_shock_pct/100)*(1-terms.price_shock_pct/100)
    baseline_stressed = observed_income - terms.annual_debt - (current.crop_income_inr+base_cost)*loss_fraction - base_cost*terms.input_shock_pct/100
    baseline_stressed=base_cases["Moderate"]["annual_after_debt"]
    feasible = (
        all(v["minimum_balance"] is None or v["minimum_balance"] >= terms.reserve-1e-6 for v in monthly_cases.values())
        and (terms.reserve == 0 or ledger["liquidity_checked"])
        and (ledger["liquidity_checked"] or ledger["first_year_cash"] >= terms.income_floor - 1e-6)
        and (terms.income_floor==0 or monthly_cases["Severe"]["annual_after_debt"]>=terms.income_floor-1e-6)
        and after_debt >= observed_income - terms.annual_debt - 1e-6 and
        down + 1e-6 >= net_capex * terms.minimum_down_pct / 100
        and emi <= terms.monthly_limit + 1e-6
        and stress_cash >= max(terms.income_floor, baseline_stressed) - 1e-6
        and proposed.yield_t * (1 - monthly_cases["Severe"]["shocks"][0] / 100) >= terms.minimum_yield
        and proposed.climate_risk <= terms.max_climate_risk
    )
    ledger = dict(ledger, monthly_balance=ledger["monthly_balance"][:12])
    return dict(operating=operating,equipment=equipment,switching_and_residue=other,existing_debt=terms.annual_debt,gross=gross, cultivation=cultivation, capex=capex, subsidy=subsidy, down=down,
                principal=principal, emi=emi, annual_emi=emi * 12,
                lifetime_interest=emi * 12 * terms.years - principal, maintenance=maintenance,
                annual_cash=after_debt, stressed_cash=stress_cash, npv=npv,
                payback=net_capex / gain if gain > 0 else None,
                roi_pct=100 * (gain * terms.years - net_capex) / net_capex if net_capex > 0 else None,
                monthly_cases=monthly_cases, break_even_npv_grant=max(0,-npv),break_even_year_one_grant=max(0,base_ledger["first_year_cash"]-ledger["first_year_cash"]),baseline_stressed=baseline_stressed,baseline_first_year=base_ledger["first_year_cash"], feasible=feasible, **ledger)


def alternatives(base, terms, forecast_override="bundled", include_catalogue=False):
    from .adaptive import issue_forecast
    from .pump_limits import pump_limit, enforce_water
    if forecast_override == "bundled":
        try:
            forecast = issue_forecast(base.district)
        except (OSError, ValueError, KeyError):
            forecast = None
    else:
        forecast = forecast_override
    result = optimize(base, top_n=100_000)
    current = result.baseline_outcome
    from .pump_limits import farm_limit
    limit, forecast = farm_limit(forecast, current.gw_draft_m3, terms)
    criteria = {
        "Maximum Income": lambda r: r[2]["annual_cash"],
        "Maximum Water Saving": lambda r: -r[1].gw_draft_m3,
        "Balanced Sustainability": lambda r: r[3],
        "Low Budget": lambda r: (-r[2]["capex"], r[3]),
        "No New Loan": lambda r: (r[2]["principal"] == 0, r[3]),
        "Financially Safest": lambda r: (-r[2]["monthly_cases"]["Severe"]["required_opening_cash"],r[2]["npv"]),
        "Phased Transition": lambda r: (r[3], -r[2]["capex"]),
        "Lowest Climate Risk": lambda r: (-r[1].climate_risk, r[3]),
    }
    cotton_share = base.allocation.get("cotton",0)
    from datetime import date
    quote_date=base.field_record.get("quote_date")
    quote_recent=quote_date and 0<=(date.today()-date.fromisoformat(quote_date)).days<=30
    cotton_supported = (quote_recent and base.soil!="sandy" and base.field_record.get("review") and base.field_record.get("quote_inr_q",0)>0 and base.market_prices.get("cotton")==10*base.field_record["quote_inr_q"])
    selected = {}
    catalogue = []
    eligible = 0
    for row in result.plans.itertuples(index=False):
        if row.allocation.get("cotton",0)>cotton_share+1e-9 and not cotton_supported:
            continue
        plan = replace(base, name="Action plan", allocation=row.allocation,
                       irrigation=row.irrigation, residue=row.residue)
        from .crop_library import CROPS
        new_share = max(sum(max(0,v-base.allocation.get(k,0)) for k,v in plan.allocation.items() if CROPS[k].season==season) for season in ("Kharif","Rabi","Zaid"))
        local=base.field_record.get("crop_evidence",{})
        if any(plan.allocation.get(c,0)-base.allocation.get(c,0) > (0.25 if state=="Trial only" else 0)+1e-8
               for c,state in local.items() if state in ("Trial only","Unsuitable","No buyer")):
            continue
        if new_share>terms.transition_limit_pct/100+1e-8:
            continue
        # Capital, production and modelled income pre-screen. Final checks use evaluate().
        equipment, rest = transition_cost(base, plan, terms)
        cost = equipment + rest - min(equipment, terms.subsidy)
        down = min(cost, terms.budget)
        if (down + 1e-6 < cost * terms.minimum_down_pct / 100
                or monthly_payment(cost - down, terms.annual_rate, terms.years) > terms.monthly_limit + 1e-6):
            continue
        outcome = evaluate(plan)
        if limit.cap_m3 is not None and outcome.gw_draft_m3 > limit.cap_m3+1e-6:
            continue
        finance = cashflow(base, plan, current, outcome, terms)
        enforce_water(finance, limit, forecast)
        if finance["feasible"]:
            eligible += 1
            # Relative changes against this farm keep the weighted terms dimensionless.
            cash_gain = (finance["annual_cash"] - (current.income_inr if terms.current_income is None else terms.current_income) + terms.annual_debt)/max(abs(current.income_inr),1)
            water_saving = (current.gw_draft_m3-outcome.gw_draft_m3)/max(current.gw_draft_m3,1)
            carbon_saving = (current.co2e_t-outcome.co2e_t)/max(abs(current.co2e_t),1)
            score = .45*cash_gain + .35*water_saving + .20*carbon_saving
            candidate = (plan,outcome,finance,score)
            catalogue.append(dict(severe_pumping_m3=finance["monthly_cases"]["Severe"]["pumping_m3"],pumping_cap_m3=limit.cap_m3,water_feasible=True,rotation=plan.allocation,irrigation=plan.irrigation,residue=plan.residue,pumping_m3=outcome.gw_draft_m3,annual_cash=finance["annual_cash"],first_year=finance["first_year_cash"],npv=finance["npv"],severe_working_capital=finance["monthly_cases"]["Severe"]["required_opening_cash"]))
            for name,key in criteria.items():
                if name=="Phased Transition" and not 0<new_share<=0.30+1e-8:
                    continue
                if name not in selected or key(candidate)>key(selected[name]):
                    selected[name] = candidate
    if selected and selected["No New Loan"][2]["principal"]:
        selected.pop("No New Loan")
    if include_catalogue:
        return selected,result.n_evaluated,eligible,catalogue
    return selected, result.n_evaluated, eligible


def scenario_id(base, plan, terms):
    def farm_key(scenario):
        values = asdict(scenario)
        values.pop("name")
        if not values["market_prices"]:
            values.pop("market_prices")
        values["hectares"] = float(scenario.hectares)
        values["allocation"] = scenario.areas_ha()
        return values

    finance = {key: float(value) if value is not None else None
               for key, value in asdict(terms).items()}
    from .adaptive import evidence
    try:
        dataset = evidence()[base.district]
    except (OSError,ValueError,KeyError):
        dataset = {"dataset_sha256":"unavailable","checkpoint_sha256":"unavailable"}
    data = json.dumps([VERSION,dataset["dataset_sha256"],dataset["checkpoint_sha256"],farm_key(base),farm_key(plan),finance],sort_keys=True)
    return sha256(data.encode()).hexdigest()[:12]


def matching_plan(store, district, hectares):
    if store and (store["district"], store["hectares"]) == (district, hectares):
        return store
    return None
