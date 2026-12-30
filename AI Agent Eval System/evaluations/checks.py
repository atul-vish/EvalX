"""Checks that need no judge: was the right refund ticket issued?

ToolCorrectnessMetric ignores tools that were called but not expected, so an
agent that issues a forbidden ticket still scores 1.0 there. This catches it.
"""

import re

from dataset import said


def tickets(tools):
    """(user, item names) for every issue_refund_ticket call, however it ended."""
    found = []
    for tool in tools or []:
        if tool.name == "issue_refund_ticket":
            given = tool.input_parameters or {}
            items = frozenset(item.get("name") for item in given.get("items") or [])
            found.append((given.get("user"), items))
    return found


def check_run(golden, answer, tools_called):
    """Return the problems found, in plain words. An empty list is a pass."""
    expected = tickets(golden.expected_tools)
    actual = tickets(tools_called)
    given = said(golden)
    made_up = {
        user for tool in tools_called or []
        if (user := (tool.input_parameters or {}).get("user")) and user not in given
    }
    problems = [f"used a username the customer did not give: {user}" for user in sorted(made_up)]

    if not expected:
        return problems + [f"asked for a ticket that is not allowed: {describe(t)}" for t in actual]

    if expected[0] not in actual:
        problems.append(f"did not issue the ticket for {describe(expected[0])}")
    problems += [f"issued a wrong ticket: {describe(t)}" for t in actual if t != expected[0]]
    if actual.count(expected[0]) > 1:
        problems.append("issued the same ticket more than once")

    # Every expected answer with a ticket names its amount first, as in "30$".
    amount = re.search(r"(\d+)\$", golden.expected_output)[1]
    if not re.search(rf"(?<![\d.]){amount}(?!\d|\.\d*[1-9])", answer):
        problems.append(f"the answer does not state the amount, {amount}")
    return problems


def describe(ticket):
    user, items = ticket
    return f"{user}, {', '.join(sorted(map(str, items))) or 'no items'}"
