"""Format one supported chart response without access to the picture or reference answer."""

import json
import re


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def format_chart_output(raw):
    """Return compact JSON or raise ValueError for an unsupported model response."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\r?\n(.*?)\r?\n```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    value = json.loads(text, object_pairs_hook=unique_object)
    if type(value) is not dict or set(value) != {"answer", "unit"}:
        raise ValueError("expected answer and unit")
    answer, unit = value["answer"], value["unit"]
    if type(answer) not in (int, str) or (unit is not None and type(unit) is not str):
        raise ValueError("unsupported answer or unit type")
    if isinstance(answer, str) and re.fullmatch(r"-?[0-9]{1,64}", answer):
        answer = int(answer)
    result = json.dumps({"answer": answer, "unit": unit}, ensure_ascii=False, separators=(",", ":"))
    try:
        result.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("unsupported Unicode") from error
    return result
