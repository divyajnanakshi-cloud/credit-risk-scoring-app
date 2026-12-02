"""Turn per-feature SHAP contributions into a short, actionable explanation."""

from __future__ import annotations

from typing import Any, Sequence

from .risk import LOW_RISK, MEDIUM_RISK

# Contributions smaller than this (in score points) are not treated as a "drag".
NEGATIVE_IMPACT_THRESHOLD = -0.1


def format_value(value: Any) -> str:
    """Quote text values and thousand-separate numbers for display."""
    if isinstance(value, str):
        return f"'{value}'"
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value)


def _reason_and_advice(name: str, raw_value: Any) -> tuple[str, str]:
    """Feature-specific explanation for the factor pulling the score down most."""
    shown = format_value(raw_value)
    if name == "INCOME":
        return (f"low income (currently {shown})",
                "The model sees this as a primary risk. **Increasing your income** would "
                "significantly improve your score.")
    if name == "INTEREST_RATE":
        return (f"high interest rate (currently {raw_value}%)",
                "This rate is high and is seen as risky. **Refinancing at a lower rate** "
                "would be very beneficial.")
    if name == "LOAN_AMOUNT":
        return (f"high loan amount (currently {shown})",
                "This large loan amount is the biggest risk factor. **Reducing this amount** "
                "or showing a larger income would help.")
    if name == "NUM_OF_DEPENDENTS":
        return (f"high number of dependents ({shown})",
                "Having many dependents can strain finances. This is a significant risk "
                "factor for the model.")
    if name == "EMPLOYMENT_STATUS":
        return (f"employment status ({shown})",
                "The model likely views this status as less stable than 'Employed'. "
                "**Securing full-time employment** could improve your score.")
    if name == "LOAN_TERM":
        return (f"long loan term ({shown} months)",
                "Longer loan terms can be seen as higher risk. **Opting for a shorter term** "
                "might improve your score.")
    return (f"{name.replace('_', ' ')} (currently {shown})",
            "This factor is negatively impacting your score. Please review the detailed "
            "plot for more information.")


def generate_personalized_advice(
    feature_names: Sequence[str],
    shap_values: Sequence[float],
    original_values: Sequence[Any],
    risk_level: str,
) -> str:
    """Build a one-paragraph summary from SHAP contributions.

    Args:
        feature_names: model feature names, in model order.
        shap_values: SHAP contribution of each feature to the predicted score.
        original_values: the applicant's raw (unencoded, unscaled) feature values.
        risk_level: one of the tiers from :mod:`credit_risk.risk`.

    Low-risk applicants get positive reinforcement naming their strongest factor;
    medium/high-risk applicants get the factor pulling the score down most, with
    advice and its approximate impact in score points.
    """
    impacts = list(zip(feature_names, (float(v) for v in shap_values), original_values))

    if risk_level == LOW_RISK:
        positives = sorted((f for f in impacts if f[1] > 0), key=lambda f: f[1], reverse=True)
        if not positives:
            return "Your stats look great! Your profile is strong and well-balanced."
        name, _, value = positives[0]
        return (f"Your stats look great! Your profile is strong, primarily because your "
                f"**{name.replace('_', ' ')}** (at {format_value(value)}) is excellent.")

    negatives = sorted((f for f in impacts if f[1] < NEGATIVE_IMPACT_THRESHOLD), key=lambda f: f[1])
    if not negatives:
        return ("Your profile is complex. Please review the detailed plot below to see all "
                "contributing factors.")

    name, impact, value = negatives[0]
    reason, advice = _reason_and_advice(name, value)
    summary = (f"The main factor pulling your score down is your **{reason}**. {advice} "
               f"Addressing this could potentially improve your score by around "
               f"**{abs(round(impact, 2))} points**.")
    if risk_level == MEDIUM_RISK:
        summary = "You're on the right track. " + summary
    return summary
