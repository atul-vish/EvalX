import logging
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from data import users_data
from objects import PurchaseItem

log = logging.getLogger(__name__)

REFUND_DAYS = 30
NO_USER = {"status": "there was no username found"}

# Tickets of practice runs (evaluation, playground): kept per conversation, then forgotten.
PRACTICE = set()


def ledger() -> sqlite3.Connection:
    """The lasting record of refunded purchases, so that none is paid twice."""
    # shortcut: a file on one computer, use a shared database when there are several servers
    path = os.getenv("REFUND_LEDGER") or Path(__file__).resolve().parents[1] / "refunds.db"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS refunds "
        "(user TEXT, item TEXT, bought TEXT, PRIMARY KEY (user, item, bought))"
    )
    return db


def practice_run(config: RunnableConfig | None) -> str | None:
    """The conversation of a practice run, or None when the refund is real."""
    settings = (config or {}).get("configurable", {})
    return settings.get("thread_id", "") if settings.get("practice") else None


def refunded(user: str, config: RunnableConfig | None) -> set:
    """(item, purchase date) of everything already refunded to this user."""
    conversation = practice_run(config)
    if conversation is not None:
        return {(item, bought) for c, u, item, bought in PRACTICE if (c, u) == (conversation, user)}
    with closing(ledger()) as db:
        return set(db.execute("SELECT item, bought FROM refunds WHERE user = ?", (user,)))


def record(user: str, names: list[str], config: RunnableConfig | None) -> bool:
    """Write down all of these refunds, or none of them if one is already there."""
    rows = [(user, name, users_data[user][name]["date"]) for name in names]
    conversation = practice_run(config)
    if conversation is not None:
        PRACTICE.update((conversation, *row) for row in rows)
        return True
    try:
        # `with db` commits, or rolls back every row when the primary key refuses one.
        with closing(ledger()) as db, db:
            db.executemany("INSERT INTO refunds VALUES (?, ?, ?)", rows)
    except sqlite3.IntegrityError:
        return False
    return True


def today() -> date:
    """The real date, unless REFUND_TODAY fixes it so that a test can be repeated."""
    fixed = os.getenv("REFUND_TODAY")
    return date.fromisoformat(fixed) if fixed else date.today()


def check_refund(user: str, items: list[PurchaseItem], done: set = frozenset()) -> dict:
    """Apply the refund rules in code, so that they hold whatever the model decides."""
    refund_amount = 0
    not_refundable = {}

    # An item named twice is refunded once.
    for name in dict.fromkeys(item.name for item in items):
        purchase = users_data[user].get(name)
        if purchase is None:
            not_refundable[name] = "this user did not purchase it"
            continue

        age = (today() - date.fromisoformat(purchase["date"])).days
        if (name, purchase["date"]) in done:
            not_refundable[name] = "it was already refunded"
        elif age < 0:
            not_refundable[name] = "its purchase date is after the current date"
        elif age > REFUND_DAYS:
            not_refundable[name] = f"purchased {age} days ago, the limit is {REFUND_DAYS}"
        else:
            refund_amount += purchase["price"]

    return {"refund_amount": refund_amount, "not_refundable": not_refundable}


@tool
def get_user_purchase_history(user: str) -> dict:
    """this tool takes the user username and return a dict of the user purchase history if
    the user exists"""
    log.info("using get_user_purchase_history tool on user: %s", user)
    return users_data.get(user) or NO_USER


@tool
def calculate_right_refund(user: str, items: list[PurchaseItem], config: RunnableConfig) -> dict:
    """this tool takes a list of the items to be returned and the username and
    will return how much the refund is worth, and which items can not be refunded and why"""
    log.info("using calculate_right_refund tool to get user's: %s refund", user)
    if user not in users_data:
        return NO_USER
    refund = check_refund(user, items, refunded(user, config))
    if refund["not_refundable"] and not refund["refund_amount"]:
        refund["next_step"] = "nothing can be refunded: do not call issue_refund_ticket, explain why"
    return refund


@tool
def issue_refund_ticket(user: str, items: list[PurchaseItem], config: RunnableConfig) -> str:
    """this tool will send a ticket to the right team to return the refund of these items.
    It works out the amount itself, and refuses if any of the items can not be refunded"""
    log.info("using issue_refund_ticket for user: %s", user)
    if user not in users_data:
        return "no ticket was issued: there was no username found"
    if not items:
        return "no ticket was issued: no items were given"

    refund = check_refund(user, items, refunded(user, config))
    if refund["not_refundable"]:
        return f"no ticket was issued: {refund['not_refundable']}"

    if not record(user, list(dict.fromkeys(item.name for item in items)), config):
        return "no ticket was issued: a ticket for this was already issued"
    return f"a refund ticket has been issued successfully with the amount of {refund['refund_amount']}"


@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format
    This tool takes no arguments
    only use if a user exist and an item is present for refund"""
    log.info("using the date tool")
    return today().isoformat()
