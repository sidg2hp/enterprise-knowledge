"""Batch transaction validation and an explainable account-level baseline."""

import csv
import io
import re
from collections import defaultdict, deque
from datetime import datetime, timezone
from decimal import Decimal
from statistics import median
from typing import NamedTuple

MAX_ROWS = 5000
MIN_HISTORY = 5
WINDOW = 30
REQUIRED_FIELDS = {"transaction_id", "account_id", "timestamp", "amount", "currency"}
AMOUNT = re.compile(r"[0-9]{1,10}(?:\.[0-9]{1,3})?")
CURRENCY = re.compile(r"[A-Z]{3}")
DEMO_CSV = """transaction_id,account_id,timestamp,amount,currency
t1,demo-a,2026-01-01T09:00:00Z,105,INR
t2,demo-a,2026-01-02T09:00:00Z,100,INR
t3,demo-a,2026-01-03T09:00:00Z,115,INR
t4,demo-a,2026-01-04T09:00:00Z,95,INR
t5,demo-a,2026-01-05T09:00:00Z,110,INR
t6,demo-a,2026-01-06T09:00:00Z,1280,INR
t7,demo-a,2026-01-07T09:00:00Z,108,INR
t7,demo-a,2026-01-07T09:00:00Z,108,INR
t8,demo-b,2026-01-07T09:00:00Z,invalid,USD
t9,demo-b,2026-01-07T09:01:00Z,30,USD
"""


class Transaction(NamedTuple):
    row: int
    account_id: str
    timestamp: datetime
    amount: Decimal
    currency: str


def validate(values: dict[str, str], row: int) -> Transaction:
    if not values["transaction_id"] or not values["account_id"]:
        raise ValueError("Transaction and account IDs are required.")
    try:
        timestamp = datetime.fromisoformat(values["timestamp"].replace("Z", "+00:00"))
        if timestamp.utcoffset() is None:
            raise ValueError
        timestamp = timestamp.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("Timestamp must be ISO 8601 with a UTC offset.") from None
    amount = values["amount"]
    if not AMOUNT.fullmatch(amount) or Decimal(amount) <= 0:
        raise ValueError("Amount must be a positive decimal with up to three decimal places.")
    if not CURRENCY.fullmatch(values["currency"]):
        raise ValueError("Currency must be a three-letter uppercase code.")
    return Transaction(row, values["account_id"], timestamp, Decimal(amount), values["currency"])


def analyze_transactions(content: str) -> dict:
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    header = [name.strip() for name in next(reader, [])]
    if not REQUIRED_FIELDS.issubset(header) or len(set(header)) != len(header):
        raise ValueError("CSV requires unique columns: " + ", ".join(sorted(REQUIRED_FIELDS)) + ".")

    transactions = []
    rejected = []
    seen_ids = set()
    for index, fields in enumerate(reader):
        if index >= MAX_ROWS:
            raise ValueError(f"Batches may contain up to {MAX_ROWS} records.")
        if not fields:
            continue
        row = reader.line_num
        if len(fields) != len(header):
            rejected.append({"row": row, "reason": "Column count does not match the header."})
            continue
        values = dict(zip(header, (value.strip() for value in fields)))
        try:
            transaction = validate(values, row)
            if values["transaction_id"] in seen_ids:
                raise ValueError("Duplicate transaction ID.")
        except ValueError as exc:
            rejected.append({"row": row, "reason": str(exc)})
            continue
        seen_ids.add(values["transaction_id"])
        transactions.append(transaction)
    if not transactions and not rejected:
        raise ValueError("Add at least one transaction.")

    # Each transaction uses only earlier records in the same account and currency.
    histories = defaultdict(lambda: deque(maxlen=WINDOW))
    flagged = []
    unscored = 0
    for transaction in sorted(transactions, key=lambda item: (item.timestamp, item.row)):
        history = histories[transaction.account_id, transaction.currency]
        if len(history) < MIN_HISTORY:
            unscored += 1
        else:
            baseline = median(history)
            deviation = median([abs(amount - baseline) for amount in history])
            threshold = max(3 * baseline, baseline + 6 * deviation)
            if transaction.amount > threshold:
                flagged.append({
                    "row": transaction.row,
                    "currency": transaction.currency,
                    "amount": str(transaction.amount),
                    "baseline": str(baseline),
                    "threshold": str(threshold),
                    "prior_count": len(history),
                })
        history.append(transaction.amount)

    return {
        "accepted": len(transactions),
        "unscored": unscored,
        "flagged": flagged,
        "rejected": rejected,
    }
