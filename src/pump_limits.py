"""Planning guardrails. Flow times available pumping hours supplies the volumetric limit."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PumpDecision:
    cap_m3: float | None
    reason: str

def pump_limit(forecast, baseline_draft, *, depth=None, intake=None, flow=None, hours=None, margin=2.0):
    cap = flow * hours if flow is not None and hours is not None else None
    def bounded(limit, reason):
        return PumpDecision(min(cap,limit) if cap is not None else limit,reason)
    if depth is not None and intake is not None and intake <= depth:
        return bounded(0, "Measured water is at or below the intake. Verify access before committing.")
    from math import isfinite
    complete=forecast and all(type(forecast.get(k)) in (int,float) and isfinite(forecast[k]) for k in ("point","current","radius")) and forecast["radius"]>=0
    if not complete:
        if depth is not None and intake is not None and intake-depth <= margin:
            return bounded(0,"Unverified intake margin. Pause pumping plans until a dated field check.")

        return bounded(baseline_draft, "Limited forecast evidence: avoid increasing annual pumping.")
    change = forecast["point"] - forecast["current"]
    upper_change = max(0,change + max(forecast["radius"],forecast.get("pooled_radius",0)),forecast.get("field_stress_m",0))
    coverage=forecast.get("coverage")
    low_quality = type(coverage) not in (int,float) or not isfinite(coverage) or not 0<=coverage<=100 or min(coverage,forecast.get("field_coverage",100)) < 80
    if depth is not None and intake is not None:
        remaining = intake - depth - upper_change
        if remaining <= 0:
            return bounded(0, "Stress scenario reaches the intake. Verify water access before committing.")
        if low_quality and remaining <= margin:
            return bounded(0,"Low historical coverage and limited plausible intake margin. Verify onsite before pumping.")
        if remaining < margin:
            return bounded(baseline_draft, "Limited intake margin: keep pumping at or below the current farm.")
    if low_quality:
        return bounded(baseline_draft,"Low historical coverage. Check local headroom and avoid expanding annual pumping.")
    if change > forecast["radius"]:
        return bounded(baseline_draft, "Decline exceeds the interval radius: avoid increasing pumping.")
    from datetime import date
    if forecast.get("reference") and (date.today()-date.fromisoformat(forecast["reference"])).days>30:
        return bounded(baseline_draft, "Historical district reference exceeds 30 days: avoid expanding pumping until a recent reading is checked.")
    return PumpDecision(cap, "Pump flow and available hours constrain volume when both are supplied.")



def enforce_water(finance, limit, forecast):
    """Compare annual demand in every modeled weather scenario with the binding cap."""
    breaches = []
    for name, case in finance["monthly_cases"].items():
        excess = max(0.0, case["pumping_m3"] - limit.cap_m3) if limit.cap_m3 is not None else 0.0
        case.update(pumping_cap_m3=limit.cap_m3, excess_m3=excess, water_feasible=excess <= 1e-6)
        if not case["water_feasible"]:
            breaches.append(name)
    finance.update(pumping_cap_m3=limit.cap_m3, pumping_reason=limit.reason, forecast=forecast,
                   water_feasible=not breaches, breached_scenarios=breaches,
                   feasible=finance["feasible"] and not breaches)
    return finance

def farm_limit(forecasts, baseline, terms):
    if not isinstance(forecasts,(tuple,list)):
        forecasts=[forecasts]
    decisions=[(pump_limit(row,baseline,depth=terms.pump_depth,intake=terms.intake,flow=terms.flow,hours=terms.hours),row)
               for row in forecasts or [None]]
    # When limits tie, prefer the longest horizon to retain the existing summary.
    return min(reversed(decisions),key=lambda pair: float("inf") if pair[0].cap_m3 is None else pair[0].cap_m3)
