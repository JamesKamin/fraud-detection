import pandas as pd
import pytest

from analyze_fraud import (
    headline_metrics,
    load_inputs,
    score_transactions,
    summarize_results,
    validate_summary,
)
from features import build_model_frame
from risk_rules import label_risk, score_transaction


def base_tx(**overrides):
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"
    assert label_risk(29) == "low"
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"
    assert label_risk(60) == "high"


def test_large_amount_adds_risk():
    assert score_transaction(base_tx(amount_usd=1200)) >= 25


def test_baseline_transaction_scores_zero():
    assert score_transaction(base_tx()) == 0


@pytest.mark.parametrize(
    "safe, risky",
    [
        ({"device_risk_score": 10}, {"device_risk_score": 80}),
        ({"is_international": 0}, {"is_international": 1}),
        ({"velocity_24h": 1}, {"velocity_24h": 8}),
        ({"prior_chargebacks": 0}, {"prior_chargebacks": 3}),
        ({"failed_logins_24h": 0}, {"failed_logins_24h": 6}),
        ({"amount_usd": 50}, {"amount_usd": 1500}),
    ],
)
def test_each_risk_signal_raises_score(safe, risky):
    assert score_transaction(base_tx(**risky)) > score_transaction(base_tx(**safe))


def test_score_is_bounded_0_to_100():
    worst = base_tx(
        device_risk_score=99, is_international=1, amount_usd=5000,
        velocity_24h=20, failed_logins_24h=20, prior_chargebacks=5,
    )
    assert score_transaction(worst) == 100
    assert score_transaction(base_tx()) >= 0


def test_obvious_fraud_pattern_is_high():
    fraud = base_tx(device_risk_score=85, is_international=1, velocity_24h=8, failed_logins_24h=6)
    assert label_risk(score_transaction(fraud)) == "high"


def test_missing_account_is_rejected():
    accounts, transactions, _ = load_inputs()
    with pytest.raises(ValueError, match="no matching account"):
        build_model_frame(transactions, accounts[accounts["account_id"] != 1001])


# --- Metric validation against the real data -------------------------------

@pytest.fixture(scope="module")
def results():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return scored, chargebacks, summarize_results(scored, chargebacks)


def test_summary_reconciles_to_source_data(results):
    scored, chargebacks, summary = results
    assert summary["transactions"].sum() == len(scored)
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    validate_summary(summary, scored, chargebacks)  # must not raise


def test_summary_is_in_severity_order(results):
    _, _, summary = results
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]


def test_fraud_is_not_labelled_low(results):
    """Regression test: the original backwards rules put every fraud case in 'low'."""
    scored, chargebacks, _ = results
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert not (fraud["risk_label"] == "low").any()


def test_headline_metrics(results):
    _, _, summary = results
    metrics = headline_metrics(summary)
    assert metrics["fraud_loss_caught_pct"] == pytest.approx(1.0)
    assert metrics["chargebacks_caught_pct"] == pytest.approx(1.0)
    assert 0 <= metrics["false_positive_share_of_flags"] <= 1


def test_repeated_chargeback_is_not_double_counted():
    scored = pd.DataFrame({
        "transaction_id": [1, 2], "amount_usd": [100.0, 50.0], "risk_label": ["high", "low"],
    })
    chargebacks = pd.DataFrame({"transaction_id": [1, 1], "loss_amount_usd": [60.0, 40.0]})
    summary = summarize_results(scored, chargebacks)
    assert summary["transactions"].sum() == 2
    assert summary["chargebacks"].sum() == 1
    assert summary["fraud_loss_usd"].sum() == pytest.approx(100.0)


def test_validation_catches_unknown_and_mismatched_data():
    scored = pd.DataFrame({"transaction_id": [1], "amount_usd": [10.0], "risk_label": ["low"]})
    chargebacks = pd.DataFrame({"transaction_id": [99], "loss_amount_usd": [10.0]})
    summary = summarize_results(scored, chargebacks)
    with pytest.raises(ValueError, match="unknown transactions"):
        validate_summary(summary, scored, chargebacks)
