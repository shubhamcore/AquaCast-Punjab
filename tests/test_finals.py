"""Regression cases for decisions that can reverse an investment."""
import json
import unittest
from dataclasses import asdict,replace
from datetime import date
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.action_plan import Terms,alternatives,cashflow,scenario_id
from src.field_record import clean,verify_shares
from src.farm_twin import baseline,evaluate
from src.pump_limits import pump_limit
from src.forecast_status import clock_status,validation,intervals
from src.finals_decisions import benchmark,break_even,frontier
from src.scenario_io import restore
from src.market import read_quotes,farm_gate_prices
ROOT=Path(__file__).resolve().parents[1]

class Finals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=baseline("Sangrur",2.0)
        cls.t=Terms()
        cls.options,_,_,cls.grid=alternatives(cls.b,cls.t,include_catalogue=True)
        cls.p,cls.o,cls.f,_=cls.options["Balanced Sustainability"]

    def test_reduced_coverage_never_reopens_intake(self):
        for coverage in (100,90,80,79,10,0):
            fc=dict(current=30,point=33,radius=.4,coverage=coverage)
            self.assertEqual(pump_limit(fc,18000,depth=30,intake=33).cap_m3,0)
        fc.update(point=30,field_stress_m=3.5,field_coverage=16)
        self.assertEqual(pump_limit(fc,18000,depth=30,intake=33).cap_m3,0)
    def test_missing_and_corrupt_forecast(self):
        for fc in (None,{},dict(point=float("nan"),current=20,radius=.1,coverage=95)):
            self.assertEqual(pump_limit(fc,18000,depth=30,intake=31).cap_m3,0)
            self.assertEqual(pump_limit(fc,18000,flow=4,hours=500).cap_m3,2000)
    def test_historical_calendar(self):
        for h,target,elapsed in ((30,"2026-11-01",True),(60,"2026-12-01",True),(90,"2026-12-31",False)):
            r=clock_status("2026-10-02",h,date(2026,12,13))
            self.assertEqual((r["age_days"],r["target"],r["elapsed"]),(72,target,elapsed))
    def test_archived_attribution_matches_checkpoint_and_data(self):
        from src.replay_diagnostics import REPORT,fingerprint,read
        for d,record in json.loads(REPORT.read_text()).items():
            self.assertEqual(fingerprint(d),record["fingerprints"])
            with patch("src.replay_diagnostics.compute",side_effect=AssertionError("Unexpected recomputation")):
                importance,saliency=read(d,None,None)
            self.assertEqual(len(importance),8);self.assertEqual(len(saliency),180)
            self.assertTrue(importance.rmse_delta_m.notna().all())
    def test_external_pairs_and_interval_widths(self):
        p=pd.read_csv(ROOT/"reports/external_pairs.csv")
        self.assertEqual((len(p),p[["district","station"]].drop_duplicates().shape[0]),(160,88))
        for c in validation()["cells"]:
            if c["n"]:
                g=p[(p.district==c["district"])&(p.horizon==c["horizon"])]
                err=g.conditional_measured_change_m-g.predicted_depth_change_m
                self.assertAlmostEqual((err**2).mean()**.5,c["rmse_m"])
                self.assertAlmostEqual(100*(err.abs()<=c["radius_m"]).mean(),c["coverage_pct"])
        cells=intervals()
        self.assertEqual(len(cells),18)
        self.assertTrue(all(c["seasonal"]["width_m"]>0 for c in cells))
    def test_monthly_yearly_reserve_reconciliation(self):
        t=replace(self.t,starting_cash=175000,reserve=10000,annual_debt=12000,household=24000,extra_pumping_inr_m3=1.0,sale_delay=2)
        m=cashflow(self.b,self.p,evaluate(self.b),self.o,t)
        for c in m["monthly_cases"].values():
            self.assertAlmostEqual(c["first_year_cash"],sum(c["monthly_flow"][:12]),delta=.08)
            self.assertAlmostEqual(c["minimum_balance"],min([t.starting_cash]+c["monthly_balance"]),places=2)
            self.assertAlmostEqual(c["required_opening_cash"],t.reserve+t.starting_cash-c["minimum_balance"])
            for i,year in enumerate(c["yearly_cash"]):
                self.assertAlmostEqual(year,sum(c["monthly_flow"][12*i:12*i+12]),delta=.08)
        self.assertLess(m["monthly_cases"]["Severe"]["minimum_balance"],m["monthly_cases"]["Normal"]["minimum_balance"])
        self.assertGreater(m["monthly_cases"]["Severe"]["weather_cost"],0)
        self.assertFalse(m["feasible"])
    def test_cotton_gate_and_phased_limits(self):
        self.assertTrue(all(row["rotation"].get("cotton",0)==0 for row in self.grid))
        p=self.options["Phased Transition"][0]
        from src.crop_library import CROPS
        increments=[sum(max(0,v-self.b.allocation.get(k,0)) for k,v in p.allocation.items() if CROPS[k].season==season) for season in ("Kharif","Rabi","Zaid")]
        self.assertTrue(0<max(increments)<=.300001)
        today=date.today().isoformat()
        signed=replace(self.b,market_prices={"cotton":90000},field_record={"review":True,"adviser":"QA synthetic","adviser_date":today,"buyer":"QA synthetic","quote_inr_q":9000,"quote_date":today})
        _,_,_,rows=alternatives(signed,self.t,include_catalogue=True)
        self.assertTrue(any(r["rotation"].get("cotton",0)>0 for r in rows))
        _,_,_,sand=alternatives(replace(signed,soil="sandy"),self.t,include_catalogue=True)
        self.assertFalse(any(r["rotation"].get("cotton",0)>0 for r in sand))
    def test_first_year_break_even_and_pareto(self):
        crop=next(row for row in break_even(self.b,self.p,self.f,self.t) if row["crop"]=="maize")
        alt=replace(self.p,maize_price_inr_t=crop["break_even_INR_t"])
        changed=cashflow(self.b,alt,evaluate(self.b),evaluate(alt),self.t)
        self.assertAlmostEqual(changed["first_year_cash"],self.f["baseline_first_year"],delta=.2)
        g=frontier([dict(first_year=y,pumping_m3=x) for x,y in [(2,8),(1,9),(3,11),(1,9)]])
        self.assertEqual(g.pareto.tolist(),[False,True,True,True])
    def test_field_round_trip_and_actual_expense_timing(self):
        r=clean(dict(case_id="QA illustrative",cycle_start="2026-06-01",intended="Compare costs",costs=[dict(crop="paddy",date="2026-08-05",inr_ha=1234)],receipts=[dict(crop="paddy",date="2027-05-15")]))
        b=replace(self.b,field_record=r)
        t=replace(self.t,starting_cash=500000)
        doc=dict(version="3.1.0",baseline=asdict(b),terms=asdict(t),priority="Retain current rotation",finance={"first_year_cash":-99})
        restored,limits,_,_=restore(json.dumps(doc).encode())
        f=benchmark(restored,limits)[2]
        self.assertEqual(f["monthly_flow"][2],-2468)
        self.assertGreater(f["monthly_flow"][11],10000)
        self.assertEqual(scenario_id(b,b,t),scenario_id(restored,restored,limits))
        self.assertNotEqual(f["first_year_cash"],-99)
    def test_unknown_invalid_and_expired_inputs(self):
        self.assertIsNone(self.f["minimum_balance"])
        self.assertGreater(self.f["monthly_cases"]["Severe"]["required_opening_cash"],0)
        for r in (dict(quote_inr_q=7300),dict(review=True),dict(adviser_date="2099-01-01"),dict(costs=[dict(crop="paddy",date="2026-07-01",inr_ha=-1)])):
            with self.assertRaises(ValueError):clean(r)
        for a in ({"paddy":.5},{"alien":1},{"paddy":float("nan")}):
            with self.assertRaises(ValueError):verify_shares(a)
    def test_existing_debt_actual_due_month(self):
        debt=[dict(date="2026-07-01",inr=12000)]
        actual=replace(self.b,field_record={"cycle_start":"2026-06-01","debt_payments":debt})
        f=benchmark(actual,self.t)[2];b=benchmark(self.b,self.t)[2]
        self.assertAlmostEqual(b["monthly_flow"][1]-f["monthly_flow"][1],12000)
        self.assertAlmostEqual(b["annual_cash"]-f["annual_cash"],12000)
    def test_blocked_retain_remains_comparison(self):
        f=benchmark(self.b,replace(self.t,pump_depth=33,intake=32))[2]
        self.assertEqual(f["pumping_cap_m3"],0);self.assertFalse(f["feasible"])
    def test_unicode_case_feedback_roundtrip(self):
        from src.case_report import case_html
        data=dict(id="QA",profile="illustrative",priority="Retain current rotation",version="3.1.0",generated="QA",baseline=dict(hectares=2,field_record={"feedback":"किसान < QA"}),finance=self.f,terms={},sections={"QA":["ਪੰਜਾਬ"]})
        html=case_html(data)
        self.assertIn("किसान &lt; QA",html);self.assertIn("ਪੰਜਾਬ",html)
    def test_historical_quote_units(self):
        data=read_quotes((ROOT/"data/punjab_historical_kapas.csv").read_bytes())
        self.assertEqual(farm_gate_prices(data,"Gidderbaha",32)["cotton"],76000)
    def test_offline_dependency_failure(self):
        from src.data_quality import get_weather
        with patch("src.data_quality.urlopen",side_effect=OSError("QA offline")):
            with self.assertRaises(OSError):get_weather.__wrapped__("Sangrur")
            self.assertGreater(benchmark(self.b,self.t)[2]["first_year_cash"],0)

