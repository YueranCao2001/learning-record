"""Validate a full joint response without inferring or repairing answers."""
import json
import re

from format_chart_output import unique_object

ORDERS = {"reads_first": ("high", "low", "answer", "unit"),
          "answer_first": ("answer", "high", "low", "unit")}


def reject_constant(token):
    raise ValueError(f"invalid JSON number: {token}")


def parse_joint(raw: str, order: str, unit: str) -> dict:
    """Check field order and types before testing the unit. Never recalculate the difference."""
    if order not in ORDERS:
        raise ValueError(f"unknown order: {order}")

    def invalid(reason):
        return dict(raw_valid=False, format_valid=False, unit_correct=False, valid=False,
                    error=reason, high=None, low=None, answer=None, unit=None)

    if not isinstance(raw, str):
        return invalid("type")
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=unique_object,
                         parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return invalid("json")
    if type(obj) is not dict or set(obj) != set(ORDERS[order]):
        return invalid("schema")
    if tuple(obj) != ORDERS[order]:
        return invalid("order")
    if type(obj["unit"]) is not str:
        return invalid("type")
    try:
        obj["unit"].encode("utf-8")
    except UnicodeEncodeError:
        return invalid("type")

    raw_valid = fence is None
    for key in ("high", "low", "answer"):
        value = obj[key]
        if type(value) is str and re.fullmatch(r"-?[0-9]{1,64}", value):
            raw_valid = False
            obj[key] = int(value)
        elif type(value) is not int:
            return invalid("type")
    match = obj["unit"] == unit
    return dict(raw_valid=raw_valid, format_valid=True, unit_correct=match, valid=match,
                error=None if match else "unit", **obj)
