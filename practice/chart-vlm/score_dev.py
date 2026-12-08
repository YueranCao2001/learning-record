"""Score chart answers without an LLM judge or repair of model output."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ANSWER_TYPES = {"integer": int, "label": str}
PAIR_KINDS = ("value_change", "palette_change")
CHART_TYPES = ("bar", "line")


class DuplicateKeyError(ValueError):
    pass


def unique_object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise DuplicateKeyError(key)
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"non-JSON constant: {value}")


def read_cases(path):
    cases = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line, object_pairs_hook=unique_object, parse_constant=reject_constant)
            case_id = record.get("case_id") if isinstance(record, dict) else None
            if not isinstance(case_id, str) or not case_id or case_id in cases:
                raise ValueError("expected a unique non-empty case_id")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        cases[case_id] = record
    if not cases:
        raise ValueError(f"{path}: no cases")
    return cases


def score_answer(output, case):
    """Compare declared JSON types and exact values. Pair validity is separate."""
    try:
        decoded = json.loads(output, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except DuplicateKeyError:
        return "invalid_schema", None, None
    except (ValueError, RecursionError):
        return "invalid_json", None, None
    if not isinstance(decoded, dict) or decoded.keys() != {"answer", "unit"}:
        return "invalid_schema", None, None
    answer = decoded["answer"]
    unit = decoded["unit"]
    if type(answer) is not ANSWER_TYPES[case["answer_type"]] or (unit is not None and type(unit) is not str):
        return "invalid_type", None, None
    try:
        for value in (answer, unit):
            if isinstance(value, str):
                value.encode("utf-8")
    except UnicodeEncodeError:
        return "invalid_type", None, None
    if unit != case["unit"]:
        return "wrong_unit", answer, unit
    if answer != case["expected"]:
        status = "wrong_numeric" if case["answer_type"] == "integer" else "wrong_label"
        return status, answer, unit
    return "correct", answer, unit


def evaluate(manifest, predictions):
    missing = sorted(manifest.keys() - predictions.keys())
    unexpected = sorted(predictions.keys() - manifest.keys())
    if missing or unexpected:
        raise ValueError(f"prediction IDs differ: missing={missing}, unexpected={unexpected}")

    groups = defaultdict(list)
    scores = []
    for case_id, case in manifest.items():
        answer_type = case.get("answer_type")
        pair_id = case.get("pair_id")
        if (
            not isinstance(answer_type, str)
            or answer_type not in ANSWER_TYPES
            or type(case.get("expected")) is not ANSWER_TYPES[answer_type]
            or "unit" not in case
            or (case["unit"] is not None and type(case["unit"]) is not str)
            or not isinstance(pair_id, str)
            or not pair_id
            or case.get("pair_kind") not in PAIR_KINDS
            or case.get("chart_type") not in CHART_TYPES
            or not isinstance(case.get("question"), str)
            or not case["question"]
        ):
            raise ValueError(f"invalid manifest case {case_id}")
        output = predictions[case_id].get("output")
        if not isinstance(output, str):
            raise ValueError(f"prediction {case_id} is missing string output")

        status, answer, unit = score_answer(output, case)
        result = {
            "case_id": case_id,
            "pair_id": pair_id,
            "pair_kind": case["pair_kind"],
            "chart_type": case["chart_type"],
            "answer_type": answer_type,
            "expected": case["expected"],
            "expected_unit": case["unit"],
            "answer": answer,
            "unit": unit,
            "status": status,
            "correct": status == "correct",
        }
        scores.append(result)
        groups[pair_id].append((case, result))

    pairs = []
    stable_fields = ("pair_kind", "chart_type", "question", "answer_type", "unit")
    for pair_id, members in groups.items():
        if len(members) != 2:
            raise ValueError(f"pair {pair_id} must have two cases")
        (first_case, first_score), (second_case, second_score) = members
        if any(first_case[key] != second_case[key] for key in stable_fields):
            raise ValueError(f"pair {pair_id} changes fixed manifest fields")
        kind = first_case["pair_kind"]
        expect_change = kind == "value_change"
        if (first_case["expected"] != second_case["expected"]) != expect_change:
            raise ValueError(f"pair {pair_id} has inconsistent expected answers")

        valid = first_score["answer"] is not None and second_score["answer"] is not None
        changed = first_score["answer"] != second_score["answer"] if valid else None
        pairs.append({
            "pair_id": pair_id,
            "kind": kind,
            "case_ids": [first_score["case_id"], second_score["case_id"]],
            "valid": valid,
            "answers_changed": changed,
            "expected_relation": changed == expect_change if valid else None,
            "both_correct": first_score["correct"] and second_score["correct"],
        })

    summary = {
        "cases": {
            **case_totals(scores),
            "by_status": dict(sorted(Counter(row["status"] for row in scores).items())),
            "by_chart_type": {
                kind: case_totals([row for row in scores if row["chart_type"] == kind])
                for kind in CHART_TYPES
            },
            "by_pair_kind": {
                kind: case_totals([row for row in scores if row["pair_kind"] == kind])
                for kind in PAIR_KINDS
            },
        },
        "pairs": {
            **pair_totals(pairs),
            "by_kind": {
                kind: pair_totals([row for row in pairs if row["kind"] == kind])
                for kind in PAIR_KINDS
            },
            "details": pairs,
        },
    }
    return scores, summary


def case_totals(rows):
    return {"total": len(rows), "correct": sum(row["correct"] for row in rows)}


def pair_totals(rows):
    valid = sum(row["valid"] for row in rows)
    return {
        "total": len(rows),
        "valid": valid,
        "invalid": len(rows) - valid,
        "both_correct": sum(row["both_correct"] for row in rows),
        "expected_relation": sum(row["expected_relation"] is True for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    args = parser.parse_args()
    paths = (args.manifest, args.predictions, args.output, args.summary)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("manifest, predictions, scores and summary must be distinct paths")

    try:
        scores, summary = evaluate(read_cases(args.manifest), read_cases(args.predictions))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scores),
        encoding="utf-8",
        newline="\n",
    )
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
