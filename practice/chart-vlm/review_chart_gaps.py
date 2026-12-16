"""Flag inconsistent chart answers without a reference answer or any replacement prediction."""
import argparse
import json
from pathlib import Path


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def parse(raw):
    if type(raw) is not str:
        raise ValueError("not a text answer")
    val = json.loads(raw, object_pairs_hook=unique)
    if (type(val) is not dict or set(val) != {"answer", "unit"} or type(val["answer"]) is not int
            or type(val["unit"]) is not str or not val["unit"].strip()):
        raise ValueError("invalid quantity")
    return val


def review(direct, high, low):
    """The caller supplies three independent replies for X minus Y, X and Y, respectively."""
    try:
        d, x, y = map(parse, (direct, high, low))
    except (ValueError, RecursionError):
        return "invalid_response"
    if not x["unit"] == y["unit"] == d["unit"]:
        return "unit_conflict"
    if x["answer"] < y["answer"]:
        return "order_conflict"
    return "consistent" if d["answer"] == x["answer"] - y["answer"] else "value_conflict"


def flags(predictions, count):
    """Discover paired probe keys only. The expected count also catches missing probe pairs."""
    rows = {}
    for item in predictions:
        key = item["case_id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("invalid or duplicate case ID")
        rows[key] = item["output"]
    ids = sorted({k.rsplit("-", 1)[0] for k in rows if k.endswith(("-high", "-low"))})
    if count <= 0 or len(ids) != count:
        raise ValueError("incomplete difference panel")
    result = []
    for key in ids:
        keys = [key, key+"-high", key+"-low"]
        if not all(k in rows for k in keys):
            raise ValueError("missing member: "+key)
        reason = review(*(rows[k] for k in keys))
        result.append(dict(case_id=key, needs_review=reason != "consistent", reason=reason))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    decisions = flags([json.loads(line, object_pairs_hook=unique)
                       for line in args.predictions.read_bytes().splitlines()], args.count)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        for record in decisions:
            out.write(json.dumps(record, ensure_ascii=False)+"\n")
    print("review", sum(r["needs_review"] for r in decisions), "of", len(decisions))
