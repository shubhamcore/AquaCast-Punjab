"""Restore only validated inputs. Every outcome is recomputed locally."""
import json
from dataclasses import fields
from datetime import date
from math import isfinite
from .action_plan import Terms, VERSION
from .config import DISTRICTS
from .carbon import IRRIGATION_LABELS
from .farm_twin import FarmScenario, RAINFALL_SCENARIOS, RESIDUE_SCENARIOS, CANAL_SCENARIOS
from .crop_library import CROPS

PRIORITIES = ("Balanced Sustainability","Maximum Income","Maximum Water Saving","Low Budget","No New Loan","Lowest Climate Risk","Financially Safest","Phased Transition","Retain current rotation")

def restore(payload):
    if len(payload)>2_000_000:
        raise ValueError("Maximum scenario size is 2 MB.")
    try:
        doc=json.loads(payload)
        if doc["version"] not in (VERSION,"3.1.0","3.0.0"):
            raise ValueError("Choose an AquaCast 3.0, 3.1 or 3.2 scenario export.")
        farm=doc["baseline"]
        if set(farm)-{f.name for f in fields(FarmScenario)} or not isinstance(farm["allocation"],dict):
            raise ValueError("Unrecognized farm inputs.")
        a=farm["allocation"]
        if not a or not set(a)<=set(CROPS) or not all(type(v) in (int,float) and isfinite(v) and 0<=v<=1 for v in a.values()):
            raise ValueError("Invalid crop shares.")
        for name, allowed in (("district",DISTRICTS),("weather_season",("Kharif","Rabi","Zaid")),("soil",("sandy","loam","clay")),("rainfall",RAINFALL_SCENARIOS),
                              ("residue",RESIDUE_SCENARIOS),("irrigation",IRRIGATION_LABELS),("canal",CANAL_SCENARIOS)):
            if farm[name] not in allowed:
                raise ValueError("Invalid "+name)
        if not .5<=farm["hectares"]<=10 or not 0<=farm["transplant_shift_days"]<=60:
            raise ValueError("Farm scope is outside the supported range.")
        if not isfinite(farm["weather_delta_mm"]) or abs(farm["weather_delta_mm"])>100 or (farm["maize_price_inr_t"] is not None and not 0<=farm["maize_price_inr_t"]<=100000):
            raise ValueError("Invalid price or weather.")
        if not any(a.values()):
            raise ValueError("At least one planted crop is required.")
        from .field_record import verify_shares
        verify_shares(a)
        farm=dict(farm,name="Restored farm")
        terms=doc["terms"]
        if any(v is not None and (type(v) not in (int,float) or not isfinite(v) or not 0<=v<=100000000) for v in terms.values()):
            raise ValueError("Invalid financial inputs.")
        priority=doc.get("priority",PRIORITIES[0])
        if priority not in PRIORITIES:
            raise ValueError("Unknown objective.")
        notes=str(doc.get("context",""))[:360]
        return FarmScenario(**farm), Terms(**terms), priority, notes
    except (KeyError, TypeError, OverflowError, AttributeError, RecursionError) as exc:
        raise ValueError("Invalid scenario file.") from exc

