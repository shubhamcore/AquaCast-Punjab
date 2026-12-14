from datetime import date
import json
import pandas as pd
import streamlit as st
from .field_record import clean

def inputs():
    with st.expander("Field case · actual costs, buyer and adviser evidence"):
        st.caption("Leave unknown inputs blank. Store a local anonymised reference and obtain consent for sharing. Cotton expansion needs adviser sign-off and a dated local buyer quote within the last 30 days (planning rule).")
        case_id=st.text_input("Anonymous case reference",max_chars=80)
        source=st.text_input("Source of entered cash, debt, area and pump readings (record/date)",max_chars=200)
        confirmed=st.multiselect("Inputs personally checked against this source",["farm area","current crops","opening cash","household withdrawals","existing debt","pump reading and intake","transition budget","cultivation expenses","sale dates"])
        start=st.number_input("June–May cycle starting year",2000,2100,date.today().year)
        intended=st.text_area("Decision intended before the demo",max_chars=800)
        feedback=st.text_area("Actual decision and follow-up feedback",max_chars=800)
        st.caption("Enter the full cultivation cost schedule for each crop you override, in INR per planted hectare. Each dated amount replaces part of the library allowance. Schedules repeat annually.")
        expenses=st.data_editor(pd.DataFrame(columns=["crop","date","inr_ha"]),key="field_expense_rows",num_rows="dynamic",
                                column_config={"inr_ha":st.column_config.NumberColumn("INR/ha",min_value=0.0)})
        receipts=st.data_editor(pd.DataFrame(columns=["crop","date"]),key="field_sale_rows",num_rows="dynamic")
        st.caption("Receipts take one YYYY-MM-DD date per crop. Enter crop keys paddy, maize, cotton, wheat, pulses or oilseeds.")
        st.caption("PAU cotton guidance: check drainage and salinity, sowing by mid-May, whitefly and pink bollworm monitoring, autumn picking labour, machinery and the following crop. Expansion is excluded for sandy soil. See the PAU Kharif guide in reports/MARKET.md.")
        debt=st.data_editor(pd.DataFrame(columns=["date","inr"]),key="field_debt_dates",num_rows="dynamic",column_config={"inr":st.column_config.NumberColumn("Debt payment INR",min_value=0.01)})
        st.caption("Optional recurring annual debt schedule. Dated amounts replace the annual debt box and repeat each June–May cycle.")
        assessment=st.text_area("Adviser assessment of soil/drainage, variety, sowing window, pests, labour, equipment and rotation",max_chars=800)
        adate=st.date_input("Assessment date",value=None,max_value=date.today())
        reviewed=st.checkbox("Adviser has confirmed suitability for expanding seed cotton on this plot")
        buyer=st.text_input("Buyer reference, crop grade and delivery terms",max_chars=160)
        local=st.data_editor(pd.DataFrame(columns=["crop","status"]),key="crop_limits",num_rows="dynamic",column_config={
            "crop":st.column_config.SelectboxColumn("Crop",options=["paddy","maize","cotton","wheat","oilseeds","pulses"],required=True),
            "status":st.column_config.SelectboxColumn("Local assessment",options=["Unsuitable","No buyer","Trial only","Reviewed and market checked"],required=True)})
        st.caption("Unsuitable or no buyer blocks new acreage. Trial only limits expansion to 25% of the farm per crop. Confirm variety, planting and harvest dates, labour, water and sale terms on this plot.")
        qdate=st.date_input("Buyer quote date",value=None,max_value=date.today())
        price=st.number_input("Dated seed cotton farm-gate quote, after transport (INR/quintal)",min_value=0.01,max_value=100000.0,value=None)
    limits=local.dropna(how="all").to_dict("records")
    record=dict(crop_evidence=limits,confirmed_inputs=confirmed,debt_payments=debt.dropna(how="all").to_dict("records"),case_id=case_id,input_source=source,intended=intended,feedback=feedback,adviser=assessment,
            buyer=buyer,review=reviewed,adviser_date=str(adate) if adate else None,quote_date=str(qdate) if qdate else None,
            quote_inr_q=price,costs=expenses.dropna(how="all").to_dict("records"),receipts=receipts.dropna(how="all").to_dict("records"))
    if not any(record.values()):return {}
    return dict(record,cycle_start=f"{start}-06-01")

def monthly(fin,terms):
    cases=fin["monthly_cases"]
    st.caption("June–May, across the full term. Moderate applies the entered price, yield and input shocks with at least a 10% rainfall deficit. Severe doubles shocks with floors of 15% yield, 15% price and 10% input costs, plus a 40% rainfall deficit. Dry weather changes irrigation and any entered incremental pumping cost.")
    summary=[{"Scenario":name,"Pumping (m³)":round(v["pumping_m3"]),"Cap (m³)":v["pumping_cap_m3"],"Over cap (m³)":round(v["excess_m3"]),"Water check":"Pass" if v["water_feasible"] else "Over limit","Year one net (INR)":round(v["first_year_cash"]),"Season 1 opening incl. reserve (INR)":round(v["seasonal_opening_cash"]),"Full term opening incl. reserve (INR)":round(v["required_opening_cash"]),
              "Lowest cash balance (INR)":round(v["minimum_balance"]) if v["minimum_balance"] is not None else None,
              "Annual cash after debt (INR)":round(v["annual_after_debt"])} for name,v in cases.items()]
    st.dataframe(pd.DataFrame(summary),hide_index=True)
    if fin.get("breached_scenarios"):
        st.error("Annual pumping cap exceeded in " + ", ".join(fin["breached_scenarios"]) + ". This rotation cannot be applied under these limits.")
    if cases["Severe"]["first_year_cash"]<0:st.warning("The severe case loses cash in year one. Review the full-term reserve and consider a smaller transition or deferral.")
    actual=terms.starting_cash is not None
    chart=pd.DataFrame({n:(c["monthly_balance"] if actual else pd.Series(c["monthly_flow"]).cumsum()) for n,c in cases.items()})
    chart.index=range(1,len(chart)+1)
    if actual:chart["Emergency reserve"]=terms.reserve
    st.line_chart(chart,x_label="Month from June (1 = June)",y_label="Closing cash (INR)" if actual else "Cumulative cash change from zero (INR)")
    return summary

def comparison(options,base,terms,records):
    from .finals_decisions import benchmark,frontier
    retain=benchmark(base,terms)
    table=[]
    for label in ("Retain current rotation","Maximum Income","Maximum Water Saving","Financially Safest","Balanced Sustainability","Phased Transition"):
        entry=retain if label=="Retain current rotation" else options.get(label)
        if entry:
            _,o,f,_=entry
            table.append({"Priority / choice":label,"Model checks":"Pass" if f["feasible"] else "Fails limits","Draft m³/yr":round(o.gw_draft_m3),"Annual cash INR":round(f["annual_cash"]),"Year one INR":round(f["first_year_cash"]),"Incremental NPV INR":round(f["npv"]),"Severe opening cash needed INR":round(f["monthly_cases"]["Severe"]["required_opening_cash"])})
    st.markdown("#### What the farm can gain or give up")
    st.dataframe(pd.DataFrame(table),hide_index=True)
    st.caption("Retain is the financial reference. Maximum Income ranks annual after-debt cash. Maximum Water Saving ranks pumping. Financially Safest minimizes severe working capital among candidates that pass all three drought caps and the other model limits. Phased changes at most 30% of any season. Balanced weighs cash, pumping and emissions.")
    with st.expander("Every feasible candidate and the cash–water Pareto frontier"):
        _,bo,bf,_=retain
        frame=frontier(records+[dict(rotation=base.allocation,irrigation=base.irrigation,residue=base.residue,pumping_m3=bo.gw_draft_m3,annual_cash=bf["annual_cash"],first_year=bf["first_year_cash"],npv=0,feasible=bf["feasible"],severe_pumping_m3=bf["monthly_cases"]["Severe"]["pumping_m3"],pumping_cap_m3=bf["pumping_cap_m3"],water_feasible=bf["water_feasible"],severe_working_capital=bf["monthly_cases"]["Severe"]["required_opening_cash"],reference=True)])
        st.caption("A Pareto point has no alternative with at least as much first-year cash and at most as much pumping, with a strict improvement in one. The current rotation is included for comparison and excluded from the frontier whenever it fails a limit.")
        st.dataframe(frame.loc[frame.pareto].drop(columns="reference"),hide_index=True)
        st.download_button("All candidate comparisons (CSV)",frame.to_csv(index=False),"aquacast-candidates.csv","text/csv",on_click="ignore")
    return retain

