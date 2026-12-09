import pandas as pd
import pytest

from features import build_model_frame


def accounts():
    return pd.DataFrame({"account_id": [1, 2], "customer_name": ["A", "B"], "prior_chargebacks": [0, 2]})


def txs(**cols):
    data = {"transaction_id": [10], "account_id": [1], "amount_usd": [100.0], "failed_logins_24h": [0]}
    data.update(cols)
    return pd.DataFrame(data)


def test_merge_keeps_one_row_per_transaction_and_adds_account_fields():
    t = txs(transaction_id=[10, 11], account_id=[1, 2], amount_usd=[1.0, 2.0], failed_logins_24h=[0, 0])
    df = build_model_frame(t, accounts())
    assert len(df) == 2
    assert df.set_index("transaction_id")["prior_chargebacks"].to_dict() == {10: 0, 11: 2}


@pytest.mark.parametrize("amount, expected", [(999.99, 0), (1000.0, 1), (1000.01, 1)])
def test_is_large_amount_boundary(amount, expected):
    df = build_model_frame(txs(amount_usd=[amount]), accounts())
    assert df["is_large_amount"].iloc[0] == expected


@pytest.mark.parametrize("logins, expected", [(0, "none"), (1, "low"), (2, "low"), (3, "high"), (50, "high")])
def test_login_pressure_buckets(logins, expected):
    df = build_model_frame(txs(failed_logins_24h=[logins]), accounts())
    assert df["login_pressure"].iloc[0] == expected


def test_unknown_account_is_rejected_and_named():
    with pytest.raises(ValueError, match="99"):
        build_model_frame(txs(transaction_id=[99], account_id=[404]), accounts())
