from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_ORDER = ["high", "medium", "low"]


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Per risk label: volume, dollars, chargebacks, fraud loss and chargeback rate."""
    # One row per transaction, so a repeated chargeback cannot duplicate a transaction.
    losses = chargebacks.groupby("transaction_id", as_index=False)["loss_amount_usd"].sum()
    flagged = scored.merge(losses, on="transaction_id", how="left")
    flagged["is_chargeback"] = flagged["loss_amount_usd"].notna().astype(int)
    flagged["loss_amount_usd"] = flagged["loss_amount_usd"].fillna(0.0)

    summary = flagged.groupby("risk_label", as_index=False).agg(
        transactions=("transaction_id", "count"),
        total_amount_usd=("amount_usd", "sum"),
        avg_amount_usd=("amount_usd", "mean"),
        chargebacks=("is_chargeback", "sum"),
        fraud_loss_usd=("loss_amount_usd", "sum"),
    )
    summary["chargeback_rate"] = summary["chargebacks"] / summary["transactions"]

    # Show high, medium, low (severity order) rather than alphabetical order.
    summary["risk_label"] = pd.Categorical(summary["risk_label"], RISK_ORDER, ordered=True)
    summary = summary.sort_values("risk_label").reset_index(drop=True)
    summary["risk_label"] = summary["risk_label"].astype(str)
    return summary


def headline_metrics(summary: pd.DataFrame) -> dict:
    """Business metrics: how much fraud is flagged and how many flags are false alarms."""
    flagged = summary[summary["risk_label"].isin(["high", "medium"])]
    total_loss = summary["fraud_loss_usd"].sum()
    total_chargebacks = summary["chargebacks"].sum()
    flagged_tx = flagged["transactions"].sum()
    return {
        "fraud_loss_caught_pct": flagged["fraud_loss_usd"].sum() / total_loss if total_loss else 0.0,
        "chargebacks_caught_pct": flagged["chargebacks"].sum() / total_chargebacks if total_chargebacks else 0.0,
        "false_positive_share_of_flags": (
            (flagged_tx - flagged["chargebacks"].sum()) / flagged_tx if flagged_tx else 0.0
        ),
    }


def validate_summary(summary: pd.DataFrame, scored: pd.DataFrame, chargebacks: pd.DataFrame) -> None:
    """Fail loudly if the report does not reconcile to the source data."""
    problems = []
    if summary["transactions"].sum() != len(scored):
        problems.append("transaction counts do not add up to the number of scored transactions")
    if scored["transaction_id"].duplicated().any():
        problems.append("duplicate transaction_id in scored data")
    unknown = set(chargebacks["transaction_id"]) - set(scored["transaction_id"])
    if unknown:
        problems.append(f"chargebacks reference unknown transactions: {sorted(unknown)}")
    elif summary["chargebacks"].sum() != chargebacks["transaction_id"].nunique():
        problems.append("chargeback counts do not match chargebacks.csv")
    if abs(summary["fraud_loss_usd"].sum() - chargebacks["loss_amount_usd"].sum()) > 0.005:
        problems.append("fraud loss dollars do not match chargebacks.csv")
    if abs(summary["total_amount_usd"].sum() - scored["amount_usd"].sum()) > 0.005:
        problems.append("dollar totals do not match transactions")
    if not summary["chargeback_rate"].between(0, 1).all():
        problems.append("chargeback_rate outside 0-1")
    if problems:
        raise ValueError("Metric validation failed: " + "; ".join(problems))


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    summary = summarize_results(scored, chargebacks)
    validate_summary(summary, scored, chargebacks)

    print("\nRisk summary\n")
    print(summary.to_string(index=False))

    print("\nHeadline metrics (metrics reconciled to source data)\n")
    for name, value in headline_metrics(summary).items():
        print(f"{name}: {value:.1%}")


if __name__ == "__main__":
    main()
