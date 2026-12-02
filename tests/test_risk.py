import pytest

from credit_risk.risk import HIGH_RISK, LOW_RISK, MEDIUM_RISK, classify_risk


@pytest.mark.parametrize("score,tier", [
    (820, LOW_RISK), (750, LOW_RISK), (749.99, MEDIUM_RISK),
    (650, MEDIUM_RISK), (649.99, HIGH_RISK), (300, HIGH_RISK),
])
def test_tier_boundaries(score, tier):
    assert classify_risk(score).risk == tier


def test_score_rounded_and_decision_text():
    a = classify_risk(749.996)  # rounds to 750.0 -> Low Risk, like the original app
    assert a.score == 750.0 and a.risk == LOW_RISK
    assert "Rejected" in classify_risk(500).decision


def test_custom_thresholds_and_validation():
    assert classify_risk(700, low_min=700, medium_min=600).risk == LOW_RISK
    with pytest.raises(ValueError):
        classify_risk(700, low_min=600, medium_min=700)
