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

