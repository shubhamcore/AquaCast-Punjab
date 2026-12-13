import math
import unittest
from dataclasses import replace

from src.action_plan import Terms, alternatives, cashflow, monthly_payment, scenario_id
from src.data_quality import parse_field_csv
from src.farm_twin import baseline, evaluate


class ReleaseTest(unittest.TestCase):
    def test_emi_and_total_interest(self):
        self.assertEqual(monthly_payment(12000, 0, 1), 1000)
        self.assertAlmostEqual(monthly_payment(140400, 8, 5), 2846.90, delta=1)
        self.assertGreater(monthly_payment(140400, 12, 5), monthly_payment(140400, 8, 5))

    def test_no_unfunded_drip(self):
        base = baseline("Sangrur", 2)
        plan = replace(base, irrigation="drip", allocation={"maize": 1, "wheat": 1})
        result = cashflow(base, plan, evaluate(base), evaluate(plan), Terms(budget=15600,switching_per_ha=0))
        self.assertEqual(result["principal"], 140400)
        self.assertFalse(result["feasible"])
        self.assertAlmostEqual(result["annual_emi"], 12 * result["emi"])
        self.assertNotEqual(scenario_id(base, plan, Terms()), scenario_id(base, plan, Terms(budget=100)))

    def test_cash_only_alternatives(self):
        base = baseline("Sangrur", 2)
        options, count, eligible = alternatives(base, Terms())
        self.assertGreater(count, eligible)
        self.assertTrue(options)
        for plan, outcome, finance, _ in options.values():
            self.assertEqual(finance["principal"], 0)
            self.assertLessEqual(finance["down"], Terms().budget)
            self.assertEqual(outcome.gw_draft_m3, evaluate(plan).gw_draft_m3)
            self.assertGreaterEqual(finance["annual_cash"], evaluate(base).income_inr)
            edited = replace(base, allocation={**base.allocation, "maize": 0.0})
            self.assertEqual(scenario_id(base, plan, Terms()),
                             scenario_id(edited, plan, Terms(annual_rate=10.0, minimum_yield=0.0)))

    def test_field_data_and_malformed_input(self):
        self.assertEqual(len(parse_field_csv(b"date,depth_m_bgl\n2025-01-01,31.6")), 1)
        for bad in (b"date,value\n2025-01-01,3", b"date,depth_m_bgl\n2025-01-01,-1",
                    b"date,depth_m_bgl\n2025-01-01,31\n2025-01-01,32", b"\0"):
            with self.assertRaises(ValueError):
                parse_field_csv(bad)
        with self.assertRaises(ValueError):
            Terms(budget=math.nan)


if __name__ == "__main__":
    unittest.main()
