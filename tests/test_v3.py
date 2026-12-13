import json
import unittest
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from src.action_plan import Terms, VERSION, alternatives, cashflow, transition_cost
from src.adaptive import DISTRICTS,HORIZONS,ROOT,evidence,history,issue_forecast
from src.farm_twin import baseline,evaluate
from src.scenario_io import restore
from src.pump_limits import pump_limit

class Release3(unittest.TestCase):
    def setUp(self):
        self.base=baseline("Sangrur",2.)
        self.plan=replace(self.base,allocation={"maize":1,"wheat":1},irrigation="drip")
    def finance(self, terms, plan=None):
        p=plan or self.plan
        return cashflow(self.base,p,evaluate(self.base),evaluate(p),terms)
    def test_all_temporal_cells(self):
        for district in DISTRICTS:
            self.assertTrue(history(district).date.is_monotonic_increasing)
            for h in HORIZONS:
                for f in evidence()[district][str(h)]:
                    with self.subTest(district=district,h=h):
                        candidates=f["candidates"]
                        self.assertEqual(f["selected"],min(candidates,key=lambda k:candidates[k]["validation_rmse_m"]))
                        self.assertEqual(len({m["n"] for m in candidates.values()}),1)
                        self.assertLess(f["periods"][1],f["first_issue"])
                        self.assertLessEqual(f["last_target"],f["periods"][3])
                        self.assertGreater(f["calibration_n"],10)
                        for m in candidates.values():
                            self.assertTrue(0<=m["coverage_pct"]<=100)
                            self.assertAlmostEqual(m["width_m"],2*m["radius_m"])
    def test_real_providers(self):
        for d in DISTRICTS:
            modes={m:issue_forecast(d,m) for m in ("Adaptive","Research LSTM","Seasonal baseline")}
            self.assertEqual([v["model"] for v in modes["Research LSTM"]],["Research LSTM"]*3)
            for i,p in enumerate(modes["Adaptive"]):
                self.assertEqual(p["model"],evidence()[d][str(p["horizon"])][-1]["selected"])
                self.assertTrue(np.isfinite(p["point"]))
                self.assertNotEqual(modes["Research LSTM"][i]["point"],modes["Seasonal baseline"][i]["point"])
    def test_rainfall_water_balance(self):
        depths=[evaluate(replace(self.base,rainfall=r)) for r in ("+10%","normal","-10%","-20%","-40%")]
        self.assertEqual(sorted(o.gw_draft_m3 for o in depths),[o.gw_draft_m3 for o in depths])
        self.assertGreater(depths[-1].depletion_m,depths[0].depletion_m)
        self.assertGreater(evaluate(replace(self.base,rainfall="delayed")).gw_draft_m3,depths[1].gw_draft_m3)
        self.assertAlmostEqual(depths[1].gw_draft_m3+depths[1].canal_supply_m3,depths[1].water_demand_m3)
    def test_weather_soil_and_price(self):
        wet=evaluate(replace(self.plan,weather_delta_mm=20))
        self.assertLess(wet.gw_draft_m3,evaluate(self.plan).gw_draft_m3)
        self.assertLess(evaluate(replace(self.plan,weather_delta_mm=20,soil="clay")).gw_draft_m3,wet.gw_draft_m3)
        cheap=evaluate(replace(self.plan,maize_price_inr_t=10000))
        dear=evaluate(replace(self.plan,maize_price_inr_t=11000))
        self.assertGreater(dear.income_inr,cheap.income_inr)
        self.assertAlmostEqual(dear.income_inr-cheap.income_inr,dear.per_crop["Net ₹"].sum()-cheap.per_crop["Net ₹"].sum(),delta=1)
    def test_area_normalization(self):
        p=replace(self.base,allocation={"paddy":3,"maize":1,"wheat":2,"pulses":1})
        self.assertEqual(p.areas_ha(),replace(p).areas_ha())
        self.assertLessEqual(p.areas_ha().get("pulses",0),1)
        self.assertAlmostEqual(sum(p.areas_ha().values()),sum(p.seasonal_frame()["Area (ha)"]))
    def test_financing_and_seasonal_deficit(self):
        terms=Terms(budget=200000,starting_cash=200000,household=12000)
        f=self.finance(terms)
        self.assertEqual(f["emi"],0)
        self.assertAlmostEqual(f["first_year_cash"],f["annual_cash"]-f["down"]-12000)
        self.assertAlmostEqual(f["monthly_balance"][-1],200000+f["first_year_cash"],places=2)
        self.assertLess(f["minimum_balance"],0)
        self.assertFalse(f["feasible"])
    def test_delayed_subsidy_and_sales(self):
        t=Terms(budget=25000,subsidy=40000,starting_cash=100000)
        fast=self.finance(t)
        slow=self.finance(replace(t,subsidy_delay=6))
        self.assertEqual(fast["principal"],slow["principal"])
        self.assertAlmostEqual(fast["monthly_balance"][0]-slow["monthly_balance"][0],40000)
        self.assertLess(self.finance(replace(t,sale_delay=3))["first_year_cash"],fast["first_year_cash"])
    def test_shock_and_transition(self):
        terms=Terms()
        f=self.finance(terms)
        self.assertEqual(transition_cost(self.base,self.plan,terms)[1],5000)
        for key in ("baseline_stressed","stressed_cash"):
            self.assertLess(f[key],self.finance(replace(terms,yield_shock_pct=0,price_shock_pct=0))[key])
    def test_forecast_changes_feasible_set(self):
        t=Terms(pump_depth=32,intake=35)
        good=dict(current=32,point=32,radius=.3,coverage=90,reference=date.today().isoformat())
        original,n,k=alternatives(self.base,t,good)
        blocked,n2,k2=alternatives(self.base,t,dict(good,point=36))
        self.assertEqual(n,n2)
        self.assertGreater(k,0)
        self.assertTrue(original)
        self.assertEqual((blocked,k2),({},0))
        self.assertEqual(pump_limit(None,500,flow=10,hours=24).cap_m3,240)
    def test_scenario_restore_ignores_results(self):
        import pickle
        del self.base.market_prices
        self.base=pickle.loads(pickle.dumps(self.base))
        self.assertEqual(self.base.market_prices,{})
        d=dict(version=VERSION,baseline=asdict(self.base),terms=asdict(Terms()),finance={"emi":-1})
        farm,t,priority,_=restore(json.dumps(d).encode())
        self.assertEqual(farm.areas_ha(),self.base.areas_ha())
        self.assertEqual(t,Terms())
        for bad in (b"[]",b"{}",b"x"*65000,json.dumps(dict(d,version="7")).encode(),json.dumps(dict(d,terms={"budget":float("nan")})).encode()):
            with self.assertRaises(ValueError): restore(bad)
    def test_incremental_pumping_cost_and_inputs(self):
        t=Terms()
        f=self.finance(t)
        costly=self.finance(replace(t,extra_pumping_inr_m3=1.5,input_shock_pct=10))
        self.assertAlmostEqual(f["annual_cash"]-costly["annual_cash"],1.5*evaluate(self.plan).gw_draft_m3)
        self.assertAlmostEqual(f["first_year_cash"]-costly["first_year_cash"],costly["operating"])
        self.assertLess(costly["stressed_cash"],f["stressed_cash"])
    def test_measured_intake_and_canal(self):
        self.assertEqual(pump_limit(None,18000,depth=35,intake=30).cap_m3,0)
        outcomes=[evaluate(replace(self.base,canal=c)).gw_draft_m3 for c in ("high","normal","low")]
        self.assertEqual(outcomes,sorted(outcomes))
        self.assertLess(evaluate(replace(self.base,irrigation="controlled")).gw_draft_m3,outcomes[1])
    def test_weather_stage_and_season(self):
        from src.crop_cycle_model import PADDY
        values=PADDY.kc(np.array([PADDY.sow_doy-1,PADDY.sow_doy,PADDY.sow_doy+60]))
        self.assertEqual(values[0],0)
        self.assertGreater(values[2],values[1])
        wheat=replace(self.base,allocation={"wheat":1})
        self.assertEqual(evaluate(wheat).gw_draft_m3,evaluate(replace(wheat,weather_delta_mm=10)).gw_draft_m3)
        self.assertLess(evaluate(replace(wheat,weather_delta_mm=10,weather_season="Rabi")).gw_draft_m3,evaluate(wheat).gw_draft_m3)
    def test_market_quote_unit_history_and_cost(self):
        from src.market import read_quotes,farm_gate_prices
        raw=b"crop,market,date,min_inr_q,modal_inr_q,max_inr_q\ncotton,A,2025-01-02,3000,3500,4000\ncotton,A,2025-01-03,4000,4500,5000"
        prices=farm_gate_prices(read_quotes(raw),"A",100)
        self.assertEqual(prices,{"cotton":44000})
        p=replace(self.base,allocation={"cotton":1,"wheat":1},market_prices=prices)
        self.assertGreater(evaluate(replace(p,market_prices={"cotton":50000})).income_inr,evaluate(p).income_inr)
        with self.assertRaises(ValueError):read_quotes(raw.replace(b",4500,",b",9000,"))
    def test_no_unsupported_real_well_claim(self):
        holdings=json.loads((ROOT/"reports/measured_wells.json").read_text())
        self.assertEqual(sum(v["n"] for v in holdings),31)
        self.assertTrue(all(not any(v["outer_exact_pairs"].values()) for v in holdings))

if __name__=="__main__": unittest.main()

