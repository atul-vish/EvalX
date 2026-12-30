import logging
import os
from datetime import date

from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from data import users_data
from objects import PurchaseItem

log = logging.getLogger(__name__)

REFUND_DAYS = 30
NO_USER = {"status": "there was no username found"}

# (conversation, user, item) of every ticket issued.
# shortcut: kept in memory and per conversation, a real system needs a database
ISSUED = set()


def today() -> date:
    """The real date, unless REFUND_TODAY fixes it so that a test can be repeated."""
    fixed = os.getenv("REFUND_TODAY")
    return date.fromisoformat(fixed) if fixed else date.today()


def check_refund(user: str, items: list[PurchaseItem]) -> dict:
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
        if age < 0:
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
def calculate_right_refund(user: str, items: list[PurchaseItem]) -> dict:
    """this tool takes a list of the items to be returned and the username and
    will return how much the refund is worth, and which items can not be refunded and why"""
    log.info("using calculate_right_refund tool to get user's: %s refund", user)
    if user not in users_data:
        return NO_USER
    refund = check_refund(user, items)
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

    refund = check_refund(user, items)
    if refund["not_refundable"]:
        return f"no ticket was issued: {refund['not_refundable']}"

    conversation = config.get("configurable", {}).get("thread_id")
    if conversation:
        wanted = {(conversation, user, item.name) for item in items}
        if wanted & ISSUED:
            return "no ticket was issued: a ticket for this was already issued"
        ISSUED.update(wanted)
    return f"a refund ticket has been issued successfully with the amount of {refund['refund_amount']}"


@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format
    This tool takes no arguments
    only use if a user exist and an item is present for refund"""
    log.info("using the date tool")
    return today().isoformat()
