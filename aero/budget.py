"""Durable reservations shared by the API, benchmark and offline judge."""

import os
import sqlite3
from contextlib import closing, contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path


class BudgetError(RuntimeError):
    """Stop sending requests until the operator reconciles the ledger."""


def price(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise BudgetError("Configure numeric USD prices and a spending cap.") from None
    if not amount.is_finite() or amount < 0:
        raise BudgetError("Prices and cap must be finite and nonnegative.")
    return amount


@contextmanager
def _ledger():
    path = Path(os.getenv("AERO_LEDGER", ".aero/spend.sqlite3"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                provider TEXT, model TEXT, purpose TEXT, status TEXT, held TEXT,
                estimated TEXT, actual TEXT, input INTEGER, output INTEGER
            )""")
            yield db
    except (OSError, sqlite3.Error):
        raise BudgetError("The spending ledger is unavailable.") from None


def reserve(provider: str, model: str, purpose: str, ceiling: Decimal) -> int:
    cap = price(os.getenv("AERO_BUDGET_USD", "5"))
    with _ledger() as db:
        recent = db.execute(
            "SELECT status FROM calls WHERE provider=? AND status != 'pending' "
            "ORDER BY id DESC LIMIT 2",
            (provider,),
        ).fetchall()
        if recent == [("429",), ("429",)]:
            raise BudgetError("Repeated rate limits. Stop and reconcile the spending ledger.")
        held = sum(Decimal(row[0]) for row in db.execute("SELECT held FROM calls"))
        if held + ceiling > cap:
            raise BudgetError("Spending cap reached or too low for this request.")
        return db.execute(
            "INSERT INTO calls (provider,model,purpose,status,held) VALUES (?,?,?,'pending',?)",
            (provider, model, purpose, str(ceiling)),
        ).lastrowid


def settle(
    ticket: int,
    status: str,
    estimated: Decimal | None = None,
    actual: Decimal | None = None,
    tokens: dict[str, int] | None = None,
):
    # On a timeout, missing usage or interrupted stream the full reservation remains held.
    charge = actual if actual is not None else estimated
    tokens = tokens or {}
    with _ledger() as db:
        db.execute(
            """UPDATE calls SET status=?, held=COALESCE(?, held),
               estimated=?, actual=?, input=?, output=? WHERE id=? AND status='pending'""",
            (
                status,
                str(charge) if charge is not None else None,
                str(estimated) if estimated is not None else None,
                str(actual) if actual is not None else None,
                tokens.get("input"),
                tokens.get("output"),
                ticket,
            ),
        )
