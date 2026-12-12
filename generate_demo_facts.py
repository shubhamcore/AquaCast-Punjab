"""Regenerate the numbers used in the RISE script from the app's decision logic."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import json

from src.action_plan import Terms, VERSION, alternatives, scenario_id
from src.farm_twin import baseline, evaluate


def main():
    current = baseline("Sangrur", 2.0)
    terms = Terms()
    options, total, feasible = alternatives(current, terms)
    plan, result, finance, _ = options["Balanced Sustainability"]
    before = evaluate(current)
    facts = dict(version=VERSION, generated=datetime.now(timezone.utc).isoformat(),
                 case="Illustrative Sangrur 2 ha cash-only demo",
                 scenario_id=scenario_id(current, plan, terms), baseline=asdict(current),
                 proposed=asdict(plan), terms=asdict(terms), searched=total, feasible=feasible,
                 before=dict(pumping_m3=before.gw_draft_m3, annual_income_inr=before.income_inr,
                             emissions_t_co2e=before.co2e_t),
                 after=dict(pumping_m3=result.gw_draft_m3, annual_income_inr=result.income_inr,
                            emissions_t_co2e=result.co2e_t), finance=finance)
    Path("reports/deck_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
