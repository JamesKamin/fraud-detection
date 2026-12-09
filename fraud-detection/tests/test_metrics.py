"""Metric validation: every way the report can fail to reconcile, plus data-integrity checks."""
import pandas as pd
import pytest

from analyze_fraud import (
    headline_metrics, load_inputs, score_transactions, summarize_results, validate_summary,
)


@pytest.fixture(scope="module")
def data():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return accounts, transactions, chargebacks, scored, summarize_results(scored, chargebacks)


# --- Exact numbers on the sample data ---------------------------------------

def test_summary_exact_values(data):
    *_, summary = data
    rows = summary.set_index("risk_label")
    assert rows["transactions"].to_dict() == {"high": 7, "medium": 4, "low": 9}
    assert rows["chargebacks"].to_dict() == {"high": 7, "medium": 1, "low": 0}
    assert rows["fraud_loss_usd"].to_dict() == pytest.approx({"high": 4234.98, "medium": 620.0, "low": 0.0})
    assert rows["chargeback_rate"].to_dict() == pytest.approx({"high": 1.0, "medium": 0.25, "low": 0.0})


def test_headline_exact_values(data):
    *_, summary = data
    m = headline_metrics(summary)
    assert m["fraud_loss_caught_pct"] == pytest.approx(1.0)
    assert m["false_positive_share_of_flags"] == pytest.approx(3 / 11)


def test_headline_metrics_with_no_fraud_does_not_divide_by_zero():
    scored = pd.DataFrame({"transaction_id": [1, 2], "amount_usd": [10.0, 20.0], "risk_label": ["high", "low"]})
    no_chargebacks = pd.DataFrame({"transaction_id": [], "loss_amount_usd": []})
    m = headline_metrics(summarize_results(scored, no_chargebacks))
    assert m["fraud_loss_caught_pct"] == 0.0
    assert m["chargebacks_caught_pct"] == 0.0
    assert m["false_positive_share_of_flags"] == 1.0  # the one flag was a false alarm


def test_label_with_no_transactions_is_simply_absent():
    scored = pd.DataFrame({"transaction_id": [1], "amount_usd": [10.0], "risk_label": ["low"]})
    summary = summarize_results(scored, pd.DataFrame({"transaction_id": [], "loss_amount_usd": []}))
    assert summary["risk_label"].tolist() == ["low"]
    validate_summary(summary, scored, pd.DataFrame({"transaction_id": [], "loss_amount_usd": []}))


# --- validate_summary must catch each kind of mismatch ----------------------

def tamper(summary, column, value):
    bad = summary.copy()
    bad.loc[0, column] = value
    return bad


@pytest.mark.parametrize("column, value, message", [
    ("transactions", 999, "transaction counts"),
    ("chargebacks", 999, "chargeback counts"),
    ("fraud_loss_usd", 1.0, "fraud loss dollars"),
    ("total_amount_usd", 1.0, "dollar totals"),
    ("chargeback_rate", 1.5, "chargeback_rate"),
])
def test_validate_summary_catches_tampered_column(data, column, value, message):
    _, _, chargebacks, scored, summary = data
    with pytest.raises(ValueError, match=message):
        validate_summary(tamper(summary, column, value), scored, chargebacks)


def test_validate_summary_catches_duplicate_transaction_ids(data):
    _, _, chargebacks, scored, summary = data
    duplicated = pd.concat([scored, scored.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate transaction_id"):
        validate_summary(summary, duplicated, chargebacks)


def test_validate_summary_reports_every_problem_at_once(data):
    _, _, chargebacks, scored, summary = data
    bad = tamper(tamper(summary, "transactions", 999), "fraud_loss_usd", 1.0)
    with pytest.raises(ValueError) as err:
        validate_summary(bad, scored, chargebacks)
    assert "transaction counts" in str(err.value) and "fraud loss dollars" in str(err.value)


# --- Source-data integrity --------------------------------------------------

def test_transaction_flag_matches_chargebacks_file(data):
    _, transactions, chargebacks, *_ = data
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_ids_are_unique_and_linked(data):
    accounts, transactions, chargebacks, *_ = data
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique
    assert set(transactions["account_id"]) <= set(accounts["account_id"])
    assert set(chargebacks["transaction_id"]) <= set(transactions["transaction_id"])


def test_chargeback_losses_never_exceed_the_transaction_amount(data):
    _, transactions, chargebacks, *_ = data
    joined = chargebacks.merge(transactions[["transaction_id", "amount_usd"]], on="transaction_id")
    assert (joined["loss_amount_usd"] <= joined["amount_usd"] + 1e-9).all()


def test_flag_columns_are_binary_and_values_non_negative(data):
    _, transactions, *_ = data
    assert set(transactions["is_international"]) <= {0, 1}
    for col in ["amount_usd", "device_risk_score", "velocity_24h", "failed_logins_24h"]:
        assert (transactions[col] >= 0).all(), col
