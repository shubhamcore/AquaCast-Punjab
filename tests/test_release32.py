from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
import unittest

from src.action_plan import Terms, alternatives, monthly_payment
from src.farm_twin import baseline
from src.finals_decisions import benchmark, paired_sensitivity, frontier
from src.field_record import clean
from src.pump_limits import PumpDecision, enforce_water, farm_limit
from src.station_outlook import outlook, observations, evaluation

class Release32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=baseline("Sangrur",2.0)
        cls.terms=Terms()
        cls.selected,_,_,cls.grid=alternatives(cls.base,cls.terms,include_catalogue=True)

    def test_audited_drought_cap(self):
        f=benchmark(self.base,self.terms)[2]
        self.assertFalse(f["feasible"])
        self.assertEqual(f["pumping_cap_m3"],18000)
        self.assertEqual(f["breached_scenarios"],["Moderate","Severe"])
        self.assertEqual([round(v["pumping_m3"]) for v in f["monthly_cases"].values()],[18000,18529,20116])
        self.assertEqual([round(v["excess_m3"]) for v in f["monthly_cases"].values()],[0,529,2116])
        self.assertTrue(all(row["severe_pumping_m3"]<=row["pumping_cap_m3"]+1e-6 for row in self.grid))

    def test_cap_equality_zero_none_below_and_missing_finance(self):
        for cap,demand,prior,result in [(0,0,True,True),(None,300,True,True),(100,100,True,True),(100,101,True,False),(100,50,False,False)]:
            f={"feasible":prior,"monthly_cases":{"Normal":{"pumping_m3":demand}}}
            self.assertEqual(enforce_water(f,PumpDecision(cap,"test"),None)["feasible"],result)

    def test_middle_horizon_can_bind(self):
        first=dict(current=25,point=25,radius=.1,coverage=90)
        middle=dict(first,point=31)
        limit,source=farm_limit([first,middle,first],18000,Terms(intake=30,pump_depth=25))
        self.assertEqual(limit.cap_m3,0)
        self.assertIs(source,middle)

    def test_infeasible_retain_never_dominates(self):
        frame=frontier([dict(pumping_m3=1,first_year=100,feasible=False),dict(pumping_m3=2,first_year=50,feasible=True)])
        self.assertEqual(frame.pareto.tolist(),[False,True])

    def test_paired_timing_and_capital_overrun(self):
        rows={r["case"]:r for r in paired_sensitivity(self.base,self.selected["Balanced Sustainability"][0],self.terms)}
        self.assertAlmostEqual(rows["Normal"]["difference_INR"],136.07)
        self.assertLess(rows["Receipts one month later"]["difference_INR"],-76000)
        self.assertFalse(rows["Switching cost +20%"]["meets_EMI_limit"])
        self.assertGreater(rows["Severe combined downside"]["difference_INR"],0)
        self.assertLess(rows["Severe combined downside"]["plan_year1_INR"],0)
        self.assertAlmostEqual(monthly_payment(1200,1e-14,1),100,places=8)

    def test_crop_constraints_and_provenance(self):
        with self.assertRaises(ValueError):clean({"crop_evidence":{"maize":"No buyer"}})
        with self.assertRaises(ValueError):clean({"crop_evidence":[{"crop":"maize","status":"Trial only"}]*2})
        field=clean(dict(adviser="QA assessment",adviser_date="2026-01-01",crop_evidence={"maize":"No buyer","oilseeds":"Trial only"}))
        base=replace(self.base,field_record=field)
        _,_,_,grid=alternatives(base,self.terms,include_catalogue=True)
        for row in grid:
            self.assertEqual(row["rotation"].get("maize",0),0)
            self.assertLessEqual(row["rotation"].get("oilseeds",0),.25+1e-8)
        with self.assertRaises(ValueError):clean(dict(crop_evidence={"wheat":"Reviewed and market checked"},adviser="QA",adviser_date="2026-01-01"))

    def test_holdout_and_band_clock(self):
        doc=evaluation()
        for c in doc["cells"]:
            self.assertLess(c["last_cal_target"],c["first_test_origin"])
            self.assertEqual(c["width_m"],2*c["radius_m"])
        df=observations()
        for district,h,good in [("Sangrur",30,True),("Ludhiana",30,False),("Sangrur",90,False)]:
            latest=df[df.district==district].sort_values("date").iloc[-1]
            when=date.fromisoformat(latest.date)
            result=outlook(district,latest.station,h,when)
            self.assertEqual(result["level"],latest["median"])
            self.assertEqual(result["low"] is not None,good)
            self.assertIsNone(outlook(district,latest.station,h,when+timedelta(days=8))["low"])
            self.assertIsNone(outlook(district,latest.station,h,date(2000,1,1)))

    def test_public_archive_reproduces_metrics(self):
        from evaluate_station import evaluate
        self.assertEqual(evaluate(observations()),evaluation()["cells"])

