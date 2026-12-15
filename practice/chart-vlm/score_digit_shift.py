"""Check the two independent traces, then rebuild the paired digit summaries offline."""
import argparse
import json
import math
from pathlib import Path

from audit_unit_pixels import pairs
from build_unit_shift import ROOT, lines
from digit_shift_metrics import evaluate, suffixes, summarize
from run_digit_shift import ARMS, PIN, check, check_hash, load_json, read_rows, sha256, sources

HERE = Path(__file__).resolve().parent


def validate_digits(digits, answer, header, original):
    truth = str(answer)
    check(len(digits) == len(truth), "digit length")
    for i, row in enumerate(digits):
        v, top, peak = row["logits"], row["top"], row["peak"]
        check(len(v) == 10 and all(type(x) is float and math.isfinite(x) for x in [*v, peak]),
              "digit scores")
        check(type(top) is int and top >= 0 and type(row["ties"]) is int and row["ties"] >= 1,
              "token fields")
        check(max(v) <= peak and row["ties"] >= v.count(peak) + int(not 15 <= top < 25), "peak")
        if 15 <= top < 25:
            check(v[top - 15] == peak and v.index(peak) == top - 15, "wrong argmax")
        start = header + truth[:i]
        # A following quote can merge with the preceding space. For this frozen
        # panel only literal header + digit matches the natural token history.
        token = original[len(start):len(start) + 1]
        natural = original.startswith(start) and token.isascii() and token.isdigit()
        check(row["on_path"] is natural, "history")
        if natural:
            check(top == 15 + int(token), "natural token mismatch")


def verify_edge(edge, cases):
    a, b = edge["case_ids"]
    role = cases[a]["target_role"]
    check(role == edge["target_role"] and cases[a]["value_labels"] == edge["value_labels"], "metadata")
    for i, suffix in enumerate(suffixes(role)):
        left, right = (cases[key + suffix] for key in (a, b))
        check(left["question"] == right["question"], "matched prompt")
        check([left["expected"], right["expected"]] == [row[i] for row in edge["truth"]], "truth")
        for key in (a, b):
            first, second = (cases[key[:-1] + s + suffix] for s in "01")
            check(first["expected"] == second["expected"] and
                  first["question"] == second["question"] == left["question"], "unmatched control")


def results(root, replay):
    plan, cases, refs, free = sources()
    data = {k: v for k, v in cases.items() if v["task"] == "difference"}
    edges = list(pairs(data))
    check(len(data) == plan["charts"] and len(edges) == plan["target_pairs"] + plan["distractor_pairs"],
          "design")
    receipts = [load_json(root / run / "receipt.json") for run in ("run", "recheck")]
    first, second = receipts
    check(first["reverse"] is False and second["reverse"] is True and
          second == dict(first, reverse=True), "reverse trace mismatch")
    check(first["runner"] == sha256(HERE / "run_digit_shift.py") and first["protocol"] == PIN and
          first["gpu"] == refs["base"]["gpu"] and first["software"] == refs["base"]["software"],
          "trace source")
    out, verdict = {}, {}
    for arm in ARMS:
        filename = arm + ".jsonl"
        path = root / "run" / filename
        check_hash(path, first["files"][filename])
        other = root / "recheck" / filename
        if not replay or other.exists():
            check_hash(other, first["files"][filename])
        trace = read_rows(path)
        check([r["case_id"] for r in trace] == list(cases), "order")
        scores = {row["case_id"]: row["digits"] for row in trace}
        for key, case in cases.items():
            validate_digits(scores[key], case["expected"], plan["prefix"], free[arm][key]["output"])
        prior = read_rows(ROOT / "scores" / (arm + "-pairs.jsonl"))
        rows = []
        for edge, (kind, a, b) in zip(prior, edges, strict=True):
            check(edge["case_ids"] == [a, b] and edge["kind"] == kind, "pair order")
            verify_edge(edge, cases)
            rows.append(evaluate(edge, scores))
        summary = summarize(rows)
        summary["digit_positions"] = sum(map(len, scores.values()))
        summary["on_path_positions"] = sum(d["on_path"] for seq in scores.values() for d in seq)
        verdict[arm] = summary["eligible"]
        out[arm + "-pairs.jsonl"] = lines(rows)
        out[arm + ".json"] = (json.dumps(summary, separators=(",", ":")) + "\n").encode()
    meta = dict(protocol=PIN, scorer=sha256(Path(__file__)), metrics=sha256(HERE / "digit_shift_metrics.py"),
                trace_hashes=first["files"], eligible=verdict)
    out["summary.json"] = (json.dumps(meta, indent=1) + "\n").encode()
    return out


def score(root, replay):
    files = results(root, replay)
    dest = root / "scores"
    if not replay:
        dest.mkdir(exist_ok=False)
    for name, blob in files.items():
        path = dest / name
        if not replay:
            path.write_bytes(blob)
        check(path.read_bytes() == blob, "changed score: " + name)
    return json.loads(files["summary.json"])["eligible"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print("Arms eligible for a paired-training study:", score(args.root, args.replay))
