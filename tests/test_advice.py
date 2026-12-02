from credit_risk.advice import format_value, generate_personalized_advice
from credit_risk.risk import HIGH_RISK, LOW_RISK, MEDIUM_RISK

NAMES = ["INCOME", "INTEREST_RATE", "AGE"]
VALUES = [42000, 18.5, 30]


def test_format_value():
    assert format_value("Employed") == "'Employed'"
    assert format_value(1234567) == "1,234,567"


def test_low_risk_names_strongest_positive_factor():
    text = generate_personalized_advice(NAMES, [5.0, 12.0, -1.0], VALUES, LOW_RISK)
    assert "INTEREST RATE" in text and text.startswith("Your stats look great")


def test_high_risk_names_biggest_negative_factor_and_gain():
    text = generate_personalized_advice(NAMES, [-20.456, -3.0, 1.0], VALUES, HIGH_RISK)
    assert "low income (currently 42,000)" in text
    assert "20.46 points" in text
    assert not text.startswith("You're on the right track")


def test_medium_risk_prefix_and_no_negative_fallback():
    text = generate_personalized_advice(NAMES, [1.0, -9.0, 0.0], VALUES, MEDIUM_RISK)
    assert text.startswith("You're on the right track") and "18.5%" in text
    fallback = generate_personalized_advice(NAMES, [0.5, -0.05, 0.0], VALUES, HIGH_RISK)
    assert "complex" in fallback
