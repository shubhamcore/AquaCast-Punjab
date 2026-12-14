"""The farmer-facing decision workflow and its report."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape
import json

import pandas as pd
import streamlit as st

from .action_plan import Terms, alternatives, scenario_id, VERSION
from .carbon import IRRIGATION_LABELS, RESIDUE_PATHS
from .crop_library import CROPS
from .farm_twin import evaluate
from .finals_ui import inputs as case_inputs, comparison, monthly as monthly_chart
from .finals_decisions import benchmark, break_even, paired_sensitivity
from .field_record import clean
from pathlib import Path


@st.cache_data(show_spinner="Checking crop plans against your cash-flow limits…", max_entries=24)
def cached_alternatives(base, terms, calculation_schema, as_of):
    return alternatives(base, terms, include_catalogue=True)


def report_pdf(data):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    output = BytesIO()
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#0b6e4f")
    story = [Paragraph("AquaCast Farm Action Plan", styles["Title"]),
             Paragraph(escape(f"{data['id']} | {data['profile']} | {data['generated']}"), styles["Normal"])]
    for heading, lines in data["sections"].items():
        story.append(Paragraph(escape(heading), styles["Heading2"]))
        story.extend(Paragraph(escape(line), styles["BodyText"]) for line in lines)
        story.append(Spacer(1, 6))
    SimpleDocTemplate(output, title="AquaCast Farm Action Plan").build(story)
    return output.getvalue()


def _layout(plan):
    return ", ".join(f"{CROPS[c].label} {area:.2f} ha" for c, area in plan.areas_ha().items())


def render_action_plan(default):
    """Return the current profile and any applied plan for this exact profile."""
    st.subheader("AquaCast Smart Action Plan")
    st.caption("District-level model · Illustrative costs and crop returns. Start with the cash you can actually commit.")
    st.caption("Groundwater uses a 2 October 2026 historical district replay. Public well telemetry and refreshed weather are separate sources. Intake checks also stress local headroom against observed district well changes.")
    from .scenario_io import restore
    scope = (default.district, default.hectares)
    uploaded = st.file_uploader("Reopen a saved AquaCast scenario",type=["json"])
    if uploaded and st.button("Recalculate saved inputs"):
        try:
            loaded, limits, objective, notes = restore(uploaded.getvalue())
            if (loaded.district,loaded.hectares) != scope:
                raise ValueError(f"Select {loaded.district} and {loaded.hectares:g} ha in the sidebar, then reopen.")
            st.session_state["action_request"] = (scope,loaded,limits,objective,notes,datetime.now(timezone.utc).isoformat(timespec="seconds"))
            st.session_state.pop("applied_action_plan",None)
            st.session_state.pop("previous_action_plan",None)
        except ValueError as exc:
            st.error(str(exc))
    with st.expander("Compare two saved farm scenarios"):
        files = st.file_uploader("Choose two local AquaCast JSON exports",type=["json"],accept_multiple_files=True)
        if files and st.button("Recalculate both scenarios"):
            try:
                if len(files)!=2:
                    raise ValueError("Choose exactly two files.")
                records=[]
                for uploaded_case in files:
                    farm, limits, objective, _ = restore(uploaded_case.getvalue())
                    cases, _, _, _ = cached_alternatives(farm,limits,VERSION,datetime.now().date().isoformat())
                    cases["Retain current rotation"]=benchmark(farm,limits)
                    if objective not in cases:
                        records.append({"File":uploaded_case.name,"Result":"No feasible matching option"})
                        continue
                    candidate,outcome,money,_=cases[objective]
                    records.append({"File":uploaded_case.name,"District":farm.district,"Area (ha)":farm.hectares,
                                    "Model checks":"Pass" if money["feasible"] else "Fails limits","Plan":scenario_id(farm,candidate,limits),"Pumping (m³)":round(outcome.gw_draft_m3),
                                    "Year one (INR)":round(money["first_year_cash"])})
                st.dataframe(pd.DataFrame(records),hide_index=True)
            except ValueError as exc:
                st.error(str(exc))
    if st.session_state.get("action_request") and st.button("Clear this session's farm plan"):
        for key in ("action_request","applied_action_plan","previous_action_plan","selected_farm_plan"):
            st.session_state.pop(key,None)
        st.rerun()
    if st.button("Load demo for this farm"):
        st.session_state["action_request"] = (scope,default,Terms(),"Balanced Sustainability","Illustrative reference case",datetime.now(timezone.utc).isoformat(timespec="seconds"))
        st.session_state.pop("applied_action_plan",None)
        st.session_state.pop("previous_action_plan",None)
    with st.expander("Farm profile and affordability", expanded="action_request" not in st.session_state):
        from .market import read_quotes,farm_gate_prices
        history_file=st.file_uploader("Optional local market history (CSV, INR/quintal)",type=["csv"])
        local_prices={}
        market_note=""
        historical=st.checkbox('Explore archived December 2025 Punjab seed-cotton mandi prices',value=False)
        if historical:st.caption('Historical secondary source, INR/quintal. Published cotton market circulars, 16 and 19 December 2025. See reports/MARKET.md for documents and grades.')
        if history_file or historical:
            try:
                quotes=read_quotes(history_file.getvalue() if history_file else (Path(__file__).resolve().parents[1]/'data/punjab_historical_kapas.csv').read_bytes())
                market=st.selectbox("Market in price file",sorted(quotes.market.unique()))
                deduction=st.number_input("Total transport, fees and handling (INR/quintal)",0.0,100000.0)
                local_prices=farm_gate_prices(quotes,market,deduction)
                latest=quotes.loc[quotes.market==market].drop_duplicates("crop",keep="last")
                market_note=f"{market}; user-supplied modal quotes less INR {deduction:g}/quintal; "+", ".join(f"{r.crop} {r.date.date()}" for r in latest.itertuples())
                if not history_file:market_note=market_note.replace("user-supplied","archived December 2025")
                st.dataframe(quotes.loc[quotes.market==market],hide_index=True)
                st.caption(market_note+". Price history does not establish procurement.")
            except (ValueError,TypeError,AttributeError,UnicodeError) as exc:
                st.error(f"Price history could not be used. {exc}")
                return default,None,None
        st.caption("Price CSV columns: crop, market, date, min_inr_q, modal_inr_q, max_inr_q. Use paddy, maize, cotton, wheat, pulses or oilseeds. Latest quote for each crop in the selected market is used when you analyze.")
        with st.form("action_profile"):
            left, right = st.columns(2)
            with left:
                village = st.text_input("Village (optional, included in your report)", max_chars=80)
                paddy = st.slider("Current Kharif area under paddy (%)", 0, 100, 100, 10)
                wheat = st.slider("Current Rabi area under wheat (%)", 0, 100, 100, 10)
                irrigation = st.selectbox("Current irrigation", list(IRRIGATION_LABELS), format_func=IRRIGATION_LABELS.get)
                residue = st.selectbox("Current residue handling", list(RESIDUE_PATHS),
                                       format_func=lambda key: RESIDUE_PATHS[key]["label"])
                canal = st.selectbox("Canal supply", ["normal", "low", "high"])
                rain = st.selectbox("Rainfall scenario", ["normal", "-10%", "-20%", "-40%", "delayed", "+10%"])
                soil = st.selectbox("Soil",["loam","sandy","clay"])
                price = st.number_input("Local maize offer (INR/tonne, optional)",min_value=0,max_value=100000,value=None)
                source = st.text_input("Buyer or mandi and quote date (if using a local offer)",max_chars=95)
                weather = st.checkbox("Apply the current five-day district forecast to this season")
                typical = st.number_input("Usual rain for that five-day window (mm)",0.0,150.0,10.0)
                priority = st.selectbox("Priority", ["Balanced Sustainability", "Maximum Income",
                                                      "Maximum Water Saving", "Low Budget",
                                                      "No New Loan", "Lowest Climate Risk","Financially Safest","Phased Transition","Retain current rotation"])
            with right:
                budget = st.number_input("Available cash for transition (INR)", 0, 10_000_000, 10000, 1000)
                income = st.number_input("Reported annual farm income (INR, optional)", min_value=0, value=None)
                debt = st.number_input("Existing annual debt repayments (INR)", 0, 10_000_000)
                monthly = st.number_input("Maximum new monthly repayment (INR)", 0, 1_000_000)
                minimum = st.number_input("Minimum cash after debt per year (INR)", 0, 10_000_000)
                rate = st.number_input("Annual interest (%)", 0.0, 50.0, 10.0)
                years = st.slider("Loan and comparison term (years)", 1, 15, 5)
                subsidy = st.number_input("Independently verified equipment subsidy (INR)", 0, 1_000_000)
                quote = st.number_input("Installed drip quote for this farm (INR, optional)",
                                        min_value=0, value=None)
            with st.expander("Production and downside limits"):
                switching = st.number_input("One-time crop switching cost per new hectare (INR, illustrative default)", 0, 1_000_000,2500)
                maintenance = st.number_input("Annual equipment maintenance (% of cost)", 0.0, 50.0, 2.0)
                production = st.number_input("Minimum harvested tonnes per year", 0.0, 1000.0)
                risk = st.slider("Maximum modelled climate risk score", 0, 100, 100)
                yield_shock = st.slider("Yield downside (%)", 0, 50, 5)
                price_shock = st.slider("Selling price downside (%)", 0, 50, 5)
                cost_shock = st.slider("Cultivation input-cost downside (%)",0,100,0)
                energy_cost = st.number_input("Additional pumping cost above crop-library allowance (INR/m³)",0.0,100.0,0.0)
                opening = st.number_input("Opening bank and farm cash (INR, optional)",min_value=0,value=None)
                reserve = st.number_input("Minimum cash reserve (INR)",0,10000000)
                household = st.number_input("Annual household withdrawals (INR)",0,10000000)
                subsidy_delay = st.slider("Equipment subsidy delay (months)",0,12,0)
                sale_delay = st.slider("Harvest payment delay (months)",0,12,0)
                depth = st.number_input("Measured depth to groundwater (m below ground)",min_value=0.0,value=None)
                intake = st.number_input("Depth of pump intake (m below ground)",min_value=0.0,value=None)
                flow = st.number_input("Measured pump discharge (m³/hour)",min_value=0.0,value=None)
                hours = st.number_input("Available pumping hours per year",min_value=0.0,max_value=8760.0,value=None)
            transition=st.slider("Maximum new crop area in any season (%)",0,100,100,10)
            actual_mix=st.text_input('Optional full current crop mix (JSON shares by crop)',placeholder='{"paddy":0.7,"maize":0.3,"wheat":1.0}')
            raw_case=case_inputs()
            analyze = st.form_submit_button("Analyze farm", type="primary")
    scope = (default.district, default.hectares)
    if analyze:
        if price is not None and not source.strip():
            st.error("Enter the source and date for the local maize price.")
            return default, None, None
        try:
            field=clean(raw_case)
            allocation=json.loads(actual_mix) if actual_mix.strip() else {"paddy":paddy/100,"maize":1-paddy/100,"wheat":wheat/100,"oilseeds":1-wheat/100}
            from .field_record import verify_shares
            verify_shares(allocation)
        except (ValueError,TypeError) as exc:
            st.error(str(exc));return default,None,None
        if field.get("quote_inr_q"):local_prices["cotton"]=10*field["quote_inr_q"]
        delta = 0.0
        weather_season = "Kharif"
        context = [village, "Local maize quote: "+source if price is not None else "Crop-library prices for crops without a quote"]
        if market_note:
            context.append(market_note)
        if weather:
            try:
                from .data_quality import get_weather
                frame, fetched = get_weather(default.district)
                tomorrow = pd.Timestamp.now(tz="Asia/Kolkata").date()
                dates = pd.to_datetime(frame.time).dt.date
                five = frame.loc[(dates>=tomorrow)&(dates<tomorrow+pd.Timedelta(days=5)), "precipitation_sum"]
                if len(five)!=5 or five.isna().any():
                    raise ValueError("Missing forecast days")
                weather_season = "Kharif" if 6<=tomorrow.month<=10 else "Zaid" if tomorrow.month==5 else "Rabi"
                delta = max(-100.0,min(100.0,float(five.sum())-typical))
                context.append(f"Open-Meteo fetched {fetched}, {tomorrow} to {dates[dates>=tomorrow].iloc[4]}, {weather_season} departure {delta:+.1f} mm")
            except (ValueError,OSError,KeyError,TypeError):
                st.warning("Weather unavailable. Using the selected seasonal scenario only.")
                context.append("Weather unavailable: seasonal assumptions")
        village = " | ".join(filter(None,context))
        base = replace(default, allocation=allocation,field_record=field,
                       irrigation=irrigation, residue=residue, canal=canal, rainfall=rain, soil=soil, maize_price_inr_t=price, weather_delta_mm=delta,weather_season=weather_season,market_prices=local_prices)
        if field.get("debt_payments"):debt=sum(r["inr"] for r in field["debt_payments"])
        terms = Terms(transition_limit_pct=transition,budget=budget, monthly_limit=monthly, annual_debt=debt,
                      input_shock_pct=cost_shock,extra_pumping_inr_m3=energy_cost,starting_cash=opening,reserve=reserve,household=household,subsidy_delay=subsidy_delay,sale_delay=sale_delay,
                      pump_depth=depth,intake=intake,flow=flow,hours=hours,
                      income_floor=minimum, annual_rate=rate, years=years, subsidy=subsidy,
                      maintenance_pct=maintenance, switching_per_ha=switching, minimum_yield=production,
                      current_income=income, max_climate_risk=risk,
                      yield_shock_pct=yield_shock, price_shock_pct=price_shock, drip_quote=quote)
        st.session_state["action_request"] = (scope, base, terms, priority, village, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        st.session_state.pop("applied_action_plan", None)
        st.session_state.pop("previous_action_plan", None)
    request = st.session_state.get("action_request")
    if not request or request[0] != scope:
        st.session_state.pop("applied_action_plan", None)
        return default, None, None
    _, base, terms, priority, village, generated = request
    with st.expander("Update field follow-up or correct a saved case"):
        record_text=st.text_area("Anonymous field record (JSON)",json.dumps(base.field_record,indent=2,ensure_ascii=False),key="edit_"+generated)
        if st.button("Save field update and recalculate"):
            try:
                record=clean(json.loads(record_text));prices=dict(base.market_prices)
                if base.field_record.get("quote_inr_q"):prices.pop("cotton",None)
                if record.get("quote_inr_q"):prices["cotton"]=10*record["quote_inr_q"]
                updated=replace(base,field_record=record,market_prices=prices)
                st.session_state["action_request"]=(scope,updated,terms,priority,village,datetime.now(timezone.utc).isoformat(timespec="microseconds"))
                st.session_state.pop("applied_action_plan",None);st.session_state.pop("previous_action_plan",None);st.rerun()
            except (TypeError,ValueError) as exc:st.error(str(exc))
    options,count,eligible,records=cached_alternatives(base,terms,VERSION,datetime.now().date().isoformat())
    options=dict(options)
    retain=comparison(options,base,terms,records)
    st.caption(f"{eligible:,} pass the model limits out of {count:,} candidate configurations. Options may select the same crop plan.")
    if not options:
        st.caption(retain[2]["pumping_reason"])
        st.warning("No candidate met the limits. The current rotation remains available as a reference. Check the displayed water and reserve shortfalls before acting.")
    options["Retain current rotation"]=retain
    if priority not in options:
        st.info(f"No {priority} option met the limits. Choose another option or revise the inputs.")
    st.dataframe(pd.DataFrame([
        {"Plan": label, "Groundwater (m³/yr)": round(out.gw_draft_m3),
         "Cash after debt (INR/yr)": round(fin["annual_cash"]), "New EMI (INR/mo)": round(fin["emi"]),
         "Capex (INR)": round(fin["capex"])}
        for label, (_, out, fin, _) in options.items()]), hide_index=True)
    label = st.selectbox("Compare an alternative", list(options),
                         index=list(options).index(priority) if priority in options else 0,
                         key=f"action_choice_{generated}")
    plan, outcome, finance, _ = options[label]
    if not finance["liquidity_checked"]:
        st.warning("Opening cash unknown. In-season affordability is unverified.")
    st.write(f"First-year net cash after transition and household costs: INR {finance['first_year_cash']:,.0f}")
    st.caption(finance["pumping_reason"])
    st.write(f"Keeping the current rotation gives INR {finance['baseline_first_year']:,.0f} in year one. Difference with this option: INR {finance['first_year_cash']-finance['baseline_first_year']:+,.0f}.")
    if finance["forecast"]:
        fc = finance["forecast"]
        st.caption(f"Historical district reference {fc['reference']} · {fc['model']} +{fc['horizon']} days · held-out interval coverage {fc['coverage']:.1f}%")
    st.caption(f"Matched downside: baseline INR {finance['baseline_stressed']:,.0f}/yr, option INR {finance['stressed_cash']:,.0f}/yr. Change price, yield, input costs or payment delay to test what reverses this decision.")
    if not finance["feasible"]:st.warning("This reference breaches one or more constraints. Review the figures or export the case to document deferral.")
    summaries=monthly_chart(finance,terms)
    thresholds=break_even(base,plan,finance,terms)
    with st.expander("What price, yield or transition support would close the gap?"):
        st.write(f"Additional up-front incentive needed for year-one cash parity: INR {finance['break_even_year_one_grant']:,.0f}. For discounted NPV parity: INR {finance['break_even_npv_grant']:,.0f}.")
        st.caption("Each row varies one crop on the proposed farm, holding the reference farm and all other prices, costs and yields fixed. A payment after year one cannot close that year's gap.")
        st.dataframe(pd.DataFrame(thresholds),hide_index=True)
    sensitivity=paired_sensitivity(base,plan,terms)
    with st.expander("Would a small change reverse the cash advantage?"):
        st.caption("Both rotations face the same shock. Price, yield and input rows also use moderate dry weather. The payment-delay and switching-cost rows use normal weather. Opening cash includes the reserve across the selected term.")
        st.dataframe(pd.DataFrame(sensitivity),hide_index=True)
    current = evaluate(base)
    plan_id = scenario_id(base, plan, terms)
    st.write(f"**{label} · {plan_id}** · {_layout(plan)} · {IRRIGATION_LABELS[plan.irrigation]}")
    st.write(f"Groundwater **{current.gw_draft_m3:,.0f} → {outcome.gw_draft_m3:,.0f} m³/year** · "
             f"Cash after debt **INR {finance['annual_cash']:,.0f}/year** · "
             f"Cash under downside **INR {finance['stressed_cash']:,.0f}/year**")
    st.caption("Balanced ranks feasible plans on relative changes from this farm: 45% cash, 35% groundwater and 20% emissions.")
    st.caption("Before committing, confirm local prices, buyers, equipment compatibility and the installed quote. Check crop dates with your adviser.")
    pending=[c for c,share in plan.allocation.items() if share>base.allocation.get(c,0)+1e-8 and base.field_record.get("crop_evidence",{}).get(c)!="Reviewed and market checked"]
    if pending:
        st.warning("Before committing acreage, verify the plot and buyer for " + ", ".join(pending) + ". These crop changes are conditional.")
    saved = st.session_state.get("applied_action_plan")
    if st.button("Apply Recommended Plan", type="primary",disabled=not finance["feasible"]):
        st.session_state["previous_action_plan"] = saved
        saved = {"id": plan_id, "base": asdict(base), "plan": asdict(plan), "finance": finance,
                 "terms": asdict(terms), "label": label, "context":village, "version":VERSION,"generated":generated}
        st.session_state["applied_action_plan"] = saved
    if saved:
        st.success(f"Active plan {saved['id']} · {saved['label']}")
        if st.session_state.get("previous_action_plan") and st.button("Undo last application"):
            st.session_state["applied_action_plan"] = st.session_state.pop("previous_action_plan")
            st.rerun()
        if st.button("Restore current farm plan"):
            st.session_state.pop("applied_action_plan")
            saved = None
            st.rerun()
    profile = f"{base.district} / {base.hectares:g} ha" + (f" / {village}" if village else "")
    label_map = {"pumping_cap_m3":"Pumping ceiling (m3/year)", "baseline_first_year":"Current rotation first-year net (INR)", "first_year_cash":"Option first-year net (INR)", "gross": "Gross crop revenue (INR/yr)", "cultivation": "Cultivation costs (INR/yr)",
                 "emi": "Monthly EMI (INR)", "annual_emi": "Annual EMI (INR)", "annual_cash": "Cash after debt (INR/yr)",
                 "stressed_cash": "Cash after downside and debt (INR/yr)", "npv": "Incremental equity NPV at 8% (INR)",
                 "payback": "Unlevered payback (years)", "roi_pct": "Unlevered ROI over comparison term (%)"}
    st.caption("Exports use the applied plan when one is active. Otherwise they use the displayed comparison.")
    data = dict(priority=label, context=village, id=plan_id, version=VERSION, profile=profile, generated=generated, baseline=asdict(base),
                plan=asdict(plan), terms=asdict(terms), finance=finance,
                sections={
                    "Plan comparison": [f"Current: {_layout(base)}", f"Proposed: {_layout(plan)}",
                                        f"{IRRIGATION_LABELS[plan.irrigation]} / {RESIDUE_PATHS[plan.residue]['label']}",
                                        f"Annual groundwater: {current.gw_draft_m3:,.0f} to {outcome.gw_draft_m3:,.0f} m3",
                                        f"Annual modelled farm income: INR {current.income_inr:,.0f} to {outcome.income_inr:,.0f}",
                                        f"Rotation calendar: confirm Kharif before monsoon planting; Rabi after autumn harvest; summer pulses only where the rotation fits.",
                                        f"Modelled annual emissions: {current.co2e_t:.2f} to {outcome.co2e_t:.2f} t CO2e"],
                    "Cash flow": [f"{label_map.get(key, key.replace('_', ' ').capitalize() + ' (INR)')}: {value:,.2f}"
                                  for key, value in finance.items() if type(value) in (int,float)],
                    "Alternatives at the same limits": [f"{title}: {result.gw_draft_m3:,.0f} m3/year, year-one cash INR {money['first_year_cash']:,.0f}, EMI INR {money['emi']:,.0f}" for title,(_,result,money,_) in options.items()],
                    "Liquidity and pumping": [f"Yearly net cash (INR): {finance['yearly_cash']}", "Opening cash checked: "+str(finance["liquidity_checked"]),
                        finance["pumping_reason"], f"Engine {VERSION}. Market and weather provenance: {village}", f"Forecast reference: {finance['forecast']['reference'] if finance['forecast'] else 'unavailable'}",village],
                    "Field steps and limitations": ["Before Kharif: confirm crop buyers and request an installed quote.",
                        "Before Rabi: review the winter crop mix and actual pumping with an adviser.",
                        f"Downside case: {terms.yield_shock_pct:g}% lower yields and {terms.price_shock_pct:g}% lower prices.",
                        "Sources: AquaCast crop library and district priors. See Forecast Lab for the district-level historical replay.",
                        "These are illustrative annual cash flows and modelled estimates. The report contains no verified emissions credits or loan approval."]})
    data["sections"]["Field case and evidence"]=[f"{k}: {v}" for k,v in base.field_record.items()] or ["Illustrative reference. No field case entered."]
    data["sections"]["Downside and working capital"]=[f"{name}: year-one INR {v['first_year_cash']:,.0f}; opening cash needed INR {v['seasonal_opening_cash']:,.0f} for the first season and INR {v['required_opening_cash']:,.0f} for the full term. Pumping {v['pumping_m3']:,.0f} m3; over cap {v['excess_m3']:,.0f} m3; water check {v['water_feasible']}." for name,v in finance["monthly_cases"].items()]
    data["sections"]["First-year price and yield parity"]=[f"{r['crop']}: INR {r['break_even_INR_t']:,.2f}/tonne or {r['break_even_t_ha']:.3f} tonnes/hectare with other inputs held fixed." for r in thresholds]
    data["paired_sensitivity"]=sensitivity
    data["sections"]["Sensitivity against keeping current crops"]=[f"{r['case']} | year-one advantage INR {r['difference_INR']:,.0f} | required capital INR {r['full_term_opening_INR']:,.0f}" for r in sensitivity]
    data["sections"]["Decision limits"]=["Reported field inputs are user-supplied. Unentered items use model assumptions. A field quote or assessment needs independent verification. District replay is not a live well forecast."]
    if saved and saved["id"]==plan_id:
        saved["export"]=data
    if saved and saved.get("export"):
        data=saved["export"];plan_id=data["id"];finance=data["finance"]
    case_ref=data["baseline"].get("field_record",{}).get("case_id") or "Illustrative or undocumented"
    st.caption(f"Export case {case_ref} · {plan_id} · engine {VERSION}")
    from .case_report import case_html
    st.download_button("Case study · print or save (Hindi / Punjabi supported)",case_html(data),f"aquacast-{plan_id}-case.html","text/html",on_click="ignore")
    ledger_rows=[dict(id=plan_id,version=VERSION,scenario=case,annual_pumping_m3=row["pumping_m3"],annual_cap_m3=row["pumping_cap_m3"],annual_excess_m3=row["excess_m3"],water_feasible=row["water_feasible"],month=idx+1,net_INR=flow,closing_INR=(row["monthly_balance"][idx] if row["monthly_balance"] else None)) for case,row in finance["monthly_cases"].items() for idx,flow in enumerate(row["monthly_flow"])]
    st.download_button("Monthly stress ledger CSV",pd.DataFrame(ledger_rows).to_csv(index=False),f"aquacast-{plan_id}-monthly.csv","text/csv",on_click="ignore")
    pdf, js, csv = st.columns(3)
    try:
        artifact = report_pdf(data)
    except ImportError:
        pdf.warning("PDF export requires ReportLab. CSV and JSON are available.")
    else:
        pdf.download_button("Download Complete Farm Action Plan", artifact, f"aquacast-{plan_id}.pdf", "application/pdf",on_click="ignore")
    js.download_button("Scenario JSON", json.dumps(data, ensure_ascii=False, indent=2), f"aquacast-{plan_id}.json", "application/json",on_click="ignore")
    csv.download_button("Cash flow CSV", pd.DataFrame([dict(id=plan_id,version=VERSION, **{k:v for k,v in finance.items() if not isinstance(v,(list,dict))})]).to_csv(index=False),
                        f"aquacast-{plan_id}.csv", "text/csv",on_click="ignore")
    return base, saved, options
