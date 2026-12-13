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


@st.cache_data(show_spinner="Checking crop plans against your cash-flow limits…", max_entries=24)
def cached_alternatives(base, terms, calculation_schema):
    return alternatives(base, terms)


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
    from .scenario_io import restore
    scope = (default.district, default.hectares)
    uploaded = st.file_uploader("Reopen a saved AquaCast 3.0 scenario",type=["json"])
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
        files = st.file_uploader("Choose two local 3.0 JSON exports",type=["json"],accept_multiple_files=True)
        if files and st.button("Recalculate both scenarios"):
            try:
                if len(files)!=2:
                    raise ValueError("Choose exactly two files.")
                records=[]
                for uploaded_case in files:
                    farm, limits, objective, _ = restore(uploaded_case.getvalue())
                    cases, _, _ = cached_alternatives(farm,limits,"3.0-market-history")
                    if objective not in cases:
                        records.append({"File":uploaded_case.name,"Result":"No feasible matching option"})
                        continue
                    candidate,outcome,money,_=cases[objective]
                    records.append({"File":uploaded_case.name,"District":farm.district,"Area (ha)":farm.hectares,
                                    "Plan":scenario_id(farm,candidate,limits),"Pumping (m³)":round(outcome.gw_draft_m3),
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
        if history_file:
            try:
                quotes=read_quotes(history_file.getvalue())
                market=st.selectbox("Market in price file",sorted(quotes.market.unique()))
                deduction=st.number_input("Total transport, fees and handling (INR/quintal)",0.0,100000.0)
                local_prices=farm_gate_prices(quotes,market,deduction)
                latest=quotes.loc[quotes.market==market].drop_duplicates("crop",keep="last")
                market_note=f"{market}; user-supplied modal quotes less INR {deduction:g}/quintal; "+", ".join(f"{r.crop} {r.date.date()}" for r in latest.itertuples())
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
                                                      "No New Loan", "Lowest Climate Risk"])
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
            analyze = st.form_submit_button("Analyze farm", type="primary")
    scope = (default.district, default.hectares)
    if analyze:
        if price is not None and not source.strip():
            st.error("Enter the source and date for the local maize price.")
            return default, None, None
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
        base = replace(default, allocation={"paddy": paddy / 100, "maize": 1 - paddy / 100,
                                            "wheat": wheat / 100, "oilseeds": 1 - wheat / 100},
                       irrigation=irrigation, residue=residue, canal=canal, rainfall=rain, soil=soil, maize_price_inr_t=price, weather_delta_mm=delta,weather_season=weather_season,market_prices=local_prices)
        terms = Terms(budget=budget, monthly_limit=monthly, annual_debt=debt,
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
    options, count, eligible = cached_alternatives(base, terms,"3.0-market-history")
    st.caption(f"{eligible:,} feasible of {count:,} agronomically screened candidates. Options may select the same crop plan.")
    if not options:
        from .adaptive import issue_forecast
        from .pump_limits import pump_limit
        try:
            outlook=issue_forecast(base.district)[-1]
        except (OSError,KeyError,ValueError):
            outlook=None
        limit=pump_limit(outlook,evaluate(base).gw_draft_m3,depth=terms.pump_depth,intake=terms.intake,flow=terms.flow,hours=terms.hours)
        st.caption(limit.reason)
        if limit.cap_m3 is not None:
            st.write(f"Annual pumping limit used: {limit.cap_m3:,.0f} m³.")
        st.warning("No candidate protects current cash flow and meets these limits. Continue with the current plan while checking a buyer, local equipment quote or lower-cost trial with an adviser.")
        return base, None, None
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
    if finance["monthly_balance"]:
        st.line_chart(pd.Series(finance["monthly_balance"],index=range(1,13),name="June to May closing cash (INR)"))
    current = evaluate(base)
    plan_id = scenario_id(base, plan, terms)
    st.write(f"**{label} · {plan_id}** · {_layout(plan)} · {IRRIGATION_LABELS[plan.irrigation]}")
    st.write(f"Groundwater **{current.gw_draft_m3:,.0f} → {outcome.gw_draft_m3:,.0f} m³/year** · "
             f"Cash after debt **INR {finance['annual_cash']:,.0f}/year** · "
             f"Cash under downside **INR {finance['stressed_cash']:,.0f}/year**")
    st.caption("Balanced ranks feasible plans on relative changes from this farm: 45% cash, 35% groundwater and 20% emissions.")
    st.caption("Before committing, confirm local prices, buyers, equipment compatibility and the installed quote. Check crop dates with your adviser.")
    saved = st.session_state.get("applied_action_plan")
    if st.button("Apply Recommended Plan", type="primary"):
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
    st.caption(f"Exports below use the displayed comparison {plan_id}.")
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
    pdf, js, csv = st.columns(3)
    try:
        artifact = report_pdf(data)
    except ImportError:
        pdf.warning("PDF export requires ReportLab. CSV and JSON are available.")
    else:
        pdf.download_button("Download Complete Farm Action Plan", artifact, f"aquacast-{plan_id}.pdf", "application/pdf")
    js.download_button("Scenario JSON", json.dumps(data, ensure_ascii=False, indent=2), f"aquacast-{plan_id}.json", "application/json")
    csv.download_button("Cash flow CSV", pd.DataFrame([dict(id=plan_id, **finance)]).to_csv(index=False),
                        f"aquacast-{plan_id}.csv", "text/csv")
    return base, saved, options
