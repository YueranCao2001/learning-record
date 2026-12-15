"""Paired direct-answer diagnostics for the original charts and two operand prompts."""

from collections import Counter


def _groups(cases):
    for group, labelled in (("all", None), ("axis", False), ("labelled", True)):
        yield group, [k for k, c in cases.items() if labelled is None or c["value_labels"] is labelled]


def _errors(rows, cases):
    """Only formatted integers with the reference unit have a comparable error."""
    if not cases or list(rows) != list(cases):
        raise ValueError("missing, extra or reordered difference cases")
    errors = {}
    for k, case in cases.items():
        row = rows[k]
        high, low = case["operands"]
        if (case.get("case_id", k) != k or row.get("case_id", k) != k
                or type(case["value_labels"]) is not bool
                or any(type(v) is not int for v in (high, low, case["expected"]))
                or high <= low or high - low != case["expected"]):
            raise ValueError(f"inconsistent case: {k}")
        answer, status = row["answer"], row["strict"]
        if status.startswith("invalid_"):
            if answer is not None or row["unit"] is not None:
                raise ValueError(f"unexpected fields on invalid answer: {k}")
            continue
        if type(answer) is not int:
            raise ValueError(f"expected integer answer: {k}")
        if row["unit"] != case["unit"]:
            if status != "wrong_unit":
                raise ValueError(f"inconsistent unit status: {k}")
            continue
        error = abs(answer - case["expected"])
        if status != ("wrong_numeric" if error else "correct"):
            raise ValueError(f"inconsistent numeric status: {k}")
        errors[k] = error
    return errors


def _scenes(keys, cases):
    return sorted({cases[k]["scene_id"] for k in keys})


def summarize(rows, cases):
    """A numeric match to an operand is only flagged on wrong differences."""
    errors = _errors(rows, cases)
    result = {}
    for group, keys in _groups(cases):
        statuses = Counter(rows[k]["strict"] for k in keys)
        wrong = [k for k in keys if rows[k]["strict"] == "wrong_numeric"]
        values = [errors[k] for k in keys if k in errors]
        result[group] = {
            "total": len(keys), "scenes": _scenes(keys, cases),
            "strict_correct": statuses["correct"], "wrong_numeric": len(wrong),
            "raw_invalid": sum(rows[k]["raw"].startswith("invalid_") for k in keys),
            "invalid": sum(n for code, n in statuses.items() if code.startswith("invalid_")),
            "wrong_unit": statuses["wrong_unit"], "valid": len(values), "abs_sum": sum(values),
            "mae": sum(values) / len(values) if values else None,
            "wrong_equal_high": [k for k in wrong if rows[k]["answer"] == cases[k]["operands"][0]],
            "wrong_equal_low": [k for k in wrong if rows[k]["answer"] == cases[k]["operands"][1]],
        }
    return result


def compare(before, after, cases):
    """Count strict flips on all rows, then compare errors on the same valid subset."""
    old, new = _errors(before, cases), _errors(after, cases)
    result = {}
    for group, keys in _groups(cases):
        common = [k for k in keys if k in old and k in new]
        a, b = (sum(d[k] for k in common) for d in (old, new))
        gains = [k for k in keys if old.get(k) != 0 and new.get(k) == 0]
        losses = [k for k in keys if old.get(k) == 0 and new.get(k) != 0]
        changed = [k for k in common if old[k] and new[k] and before[k]["answer"] != after[k]["answer"]]
        result[group] = {
            "gains": gains, "losses": losses, "changed_wrong": changed,
            "gain_scenes": _scenes(gains, cases), "loss_scenes": _scenes(losses, cases),
            "changed_wrong_scenes": _scenes(changed, cases),
            "common_valid": len(common), "before_abs_sum": a, "after_abs_sum": b,
            "before_mae": a / len(common) if common else None, "after_mae": b / len(common) if common else None,
            "improved": sum(new[k] < old[k] for k in common),
            "worsened": sum(new[k] > old[k] for k in common),
            "unchanged": sum(new[k] == old[k] for k in common),
            "became_valid": [k for k in keys if k not in old and k in new],
            "became_invalid": [k for k in keys if k in old and k not in new],
            "both_invalid": [k for k in keys if k not in old and k not in new],
        }
    return result
