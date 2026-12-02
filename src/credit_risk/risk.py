"""Map a predicted credit score to a Low / Medium / High risk tier."""

from __future__ import annotations

from dataclasses import dataclass

from .config import LOW_RISK_MIN_SCORE, MEDIUM_RISK_MIN_SCORE

LOW_RISK = "Low Risk"
MEDIUM_RISK = "Medium Risk"
HIGH_RISK = "High Risk"


@dataclass(frozen=True)
class RiskAssessment:
    """Risk tier and suggested lending decision for one score."""

    score: float
    risk: str
    decision: str


def classify_risk(
    score: float,
    low_min: float = LOW_RISK_MIN_SCORE,
    medium_min: float = MEDIUM_RISK_MIN_SCORE,
) -> RiskAssessment:
    """Classify a credit score.

    * ``score >= low_min`` (750)      -> Low Risk, likely approval
    * ``medium_min <= score < low_min`` -> Medium Risk, approval with caution
    * ``score < medium_min`` (650)    -> High Risk, likely rejection
    """
    if low_min < medium_min:
        raise ValueError("low_min must be >= medium_min")
    score = round(float(score), 2)
    if score >= low_min:
        return RiskAssessment(score, LOW_RISK, "Likely Loan Approval")
    if score >= medium_min:
        return RiskAssessment(score, MEDIUM_RISK, "Possible Approval with Caution")
    return RiskAssessment(score, HIGH_RISK, "Loan Likely Rejected. Try Budget Tracking.")
