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
    if not forecast or forecast["coverage"] < 80:
        return bounded(baseline_draft, "Limited forecast evidence: avoid increasing annual pumping.")
    change = forecast["point"] - forecast["current"]
    upper_change = change + forecast["radius"]
    if depth is not None and intake is not None:
        remaining = intake - depth - upper_change
        if remaining <= 0:
            return bounded(0, "Stress scenario reaches the intake. Verify water access before committing.")
        if remaining < margin:
            return bounded(baseline_draft, "Limited intake margin: keep pumping at or below the current farm.")
    if change > forecast["radius"]:
        return bounded(baseline_draft, "Decline exceeds the interval radius: avoid increasing pumping.")
    from datetime import date
    if forecast.get("reference") and (date.today()-date.fromisoformat(forecast["reference"])).days>30:
        return bounded(baseline_draft, "Historical district reference exceeds 30 days: avoid expanding pumping until a recent reading is checked.")
    return PumpDecision(cap, "Pump flow and available hours constrain volume when both are supplied.")

