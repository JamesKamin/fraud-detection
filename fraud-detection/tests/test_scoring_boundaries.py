"""Exact thresholds and point values for the risk rules, plus a golden check on the sample data."""
import pytest

from analyze_fraud import load_inputs, score_transactions
from risk_rules import label_risk, score_transaction


def base_tx(**overrides):
    tx = {
        "device_risk_score": 0,
        "is_international": 0,
        "amount_usd": 0,
        "velocity_24h": 0,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# (field, value, expected points). Every threshold is tested on both sides.
RULE_POINTS = [
    ("device_risk_score", 39, 0), ("device_risk_score", 40, 10),
    ("device_risk_score", 69, 10), ("device_risk_score", 70, 30),
    ("is_international", 0, 0), ("is_international", 1, 15),
    ("amount_usd", 499.99, 0), ("amount_usd", 500, 10),
    ("amount_usd", 999.99, 10), ("amount_usd", 1000, 25),
    ("velocity_24h", 2, 0), ("velocity_24h", 3, 5),
    ("velocity_24h", 5, 5), ("velocity_24h", 6, 20),
    ("failed_logins_24h", 1, 0), ("failed_logins_24h", 2, 10),
    ("failed_logins_24h", 4, 10), ("failed_logins_24h", 5, 20),
    ("prior_chargebacks", 0, 0), ("prior_chargebacks", 1, 5),
    ("prior_chargebacks", 2, 20), ("prior_chargebacks", 3, 20),
]


@pytest.mark.parametrize("field, value, points", RULE_POINTS)
def test_rule_threshold_points(field, value, points):
    assert score_transaction(base_tx(**{field: value})) == points


def test_rules_add_together():
    tx = base_tx(device_risk_score=45, is_international=1, amount_usd=600)
    assert score_transaction(tx) == 10 + 15 + 10


def test_score_is_capped_at_100_not_wrapped():
    # Uncapped this would be 30+15+25+20+20+20 = 130.
    tx = base_tx(device_risk_score=90, is_international=1, amount_usd=2000,
                 velocity_24h=9, failed_logins_24h=9, prior_chargebacks=4)
    assert score_transaction(tx) == 100


@pytest.mark.parametrize("score, label", [
    (0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high"),
])
def test_label_boundaries(score, label):
    assert label_risk(score) == label


# Golden scores for the 20 sample transactions, worked out by hand from the rules.
EXPECTED_SCORES = {
    50001: 0, 50002: 25, 50003: 100, 50004: 20, 50005: 35,
    50006: 100, 50007: 5, 50008: 50, 50009: 20, 50010: 25,
    50011: 100, 50012: 0, 50013: 85, 50014: 100, 50015: 85,
    50016: 5, 50017: 30, 50018: 35, 50019: 90, 50020: 0,
}


def test_sample_data_scores_match_hand_calculation():
    accounts, transactions, _ = load_inputs()
    scored = score_transactions(transactions, accounts).set_index("transaction_id")
    assert scored["risk_score"].to_dict() == EXPECTED_SCORES
