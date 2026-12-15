"""Reconcile the prompt-only development intervention against original charts and readings."""

import argparse
import hashlib
import json
from pathlib import Path

from format_chart_output import format_chart_output
from operand_inputs import BASELINE, MODES, MODELS, NEW_MODES, PROTOCOL, requested, verify_protocol
from operand_metrics import compare, summarize
from run_operand_dev import request_hash
from run_prefix_dev import PLAN, PROJECT, check, check_hash, load_json, read_cases, sha256
from score_dev import score_answer


PLAN_HASH = "92f6a7154e28b99ec97aa8ce13f76e707c227a516619fc0b46a01d6955854582"


def scored(row, case):
    if row is None:
        return dict(answer=None, unit=None, strict="invalid_upstream", raw="not_run")
    try:
        output = format_chart_output(row["output"])
    except (ValueError, RecursionError):
        output = ""
    status, answer, unit = score_answer(output, case)
    return dict(answer=answer, unit=unit, strict=status, raw=score_answer(row["output"], case)[0])


def verify(folder, model, mode, repeat, prompts, old, weights):
    questions = requested(prompts, model, mode, repeat)
    previous = load_json(BASELINE / "run" / model / "original" / "run-receipt.json")
    expected = {k: previous[k] for k in ("model_id", "revision", "generation", "model_config", "software",
                                         "weight_sha256")}
    path = folder / "predictions.jsonl"
    expected.update(model=model, mode=mode, recheck=repeat, cases=len(questions),
                    questions_sha256=request_hash(questions), peft=load_json(PLAN)["peft"],
                    adapter_sha256=weights.get(model), exact_loaded_tensors=0 if model == "base" else 224,
                    protocol_sha256=PLAN_HASH, runner_sha256=sha256(PROJECT / "run_operand_dev.py"),
                    predictions_sha256=sha256(path))
    check(load_json(folder / "run-receipt.json") == expected, f"changed run: {folder}")
    rows = read_cases(path)
    check(list(rows) == list(questions), "missing or reordered predictions")
    for k, r in rows.items():
        check(r["image_grid_thw"] == old[k]["image_grid_thw"] and r["output"].startswith(r["first_token"])
              and 0 < r["generated_tokens"] <= previous["generation"]["max_new_tokens"]
              and type(r["ends_with_eos"]) is bool, "unexpected response: " + k)
        if mode == "original":
            check(r == old[k], "original failed to replay: " + k)
        else:
            check(r["input_tokens"] > old[k]["input_tokens"], "no additional context: " + k)
    return rows


def paired(model, cases, prompts, scores):
    for k, c in cases.items():
        reads = prompts[k]["readings"][model]
        derived = None if reads is None else reads[0] - reads[1]
        own = scores["self_read"][k]
        valid = own["strict"] in ("correct", "wrong_numeric")
        yield dict(case_id=k, scene=c["scene_id"], labelled=c["value_labels"], unit=c["unit"],
                   operands=c["operands"], expected=c["expected"], predictions={m: scores[m][k] for m in MODES},
                   readings=reads, derived=derived, reads_match_truth=reads == c["operands"],
                   matches_derivation=own["answer"] == derived if valid and reads is not None else None,
                   cancellation=derived == c["expected"] and reads != c["operands"])


def read_path(rows):
    """Count only observed behavior. A match to a computed number does not reveal how it was produced."""
    available = [r for r in rows if r["readings"] is not None]
    usable = [r for r in available if r["matches_derivation"] is not None]
    wrong_inputs = [r for r in available if not r["reads_match_truth"]]
    disagree = [r for r in usable if r["derived"] != r["expected"]]
    return dict(total=len(rows), available=len(available), valid_replies=len(usable),
                blocked=[r["case_id"] for r in rows if r["readings"] is None],
                both_readings_correct=sum(r["reads_match_truth"] for r in available),
                derived_correct=sum(r["derived"] == r["expected"] for r in available),
                cancelled_errors=[r["case_id"] for r in wrong_inputs if r["cancellation"]],
                matches_derived=sum(r["matches_derivation"] for r in usable),
                different_targets=len(disagree), matches_wrong_delta=sum(r["matches_derivation"] for r in disagree),
                recovers_truth=[r["case_id"] for r in disagree if r["predictions"]["self_read"]["strict"] == "correct"])


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def score(root):
    check_hash(PROTOCOL, PLAN_HASH)
    cases, weights, original, prompts = verify_protocol(root / "prompts.jsonl")
    spec = load_json(PROTOCOL)
    out = {}
    report = dict(scope="Diagnostic only. No assisted scores count toward selection. Upstream failures are misses.",
                  protocol_sha256=PLAN_HASH, scorer_sha256=sha256(Path(__file__)), runs={})
    for model in MODELS:
        old = original[model]
        records = {"original": {k: old[k] for k in cases}}
        receipts = {}
        for mode in NEW_MODES:
            folder = root / "run" / model / mode
            records[mode] = verify(folder, model, mode, False, prompts, old, weights)
            receipts["run/" + mode] = sha256(folder / "run-receipt.json")
        repeats = {}
        for mode in MODES:
            folder = root / "recheck" / model / mode
            repeated = verify(folder, model, mode, True, prompts, old, weights)
            check(all(r == records[mode][k] for k, r in repeated.items()), f"repeat mismatch: {model}/{mode}")
            repeats[mode] = len(repeated)
            receipts["recheck/" + mode] = sha256(folder / "run-receipt.json")
        identical = [k for k, p in prompts.items() if p["given"] == p["self_read"][model]]
        check(all(records["given"][k] == records["self_read"][k] for k in identical),
              "same exact prompt and same image gave different predictions")
        scores = {m: {k: scored(rs.get(k), c) for k, c in cases.items()} for m, rs in records.items()}
        statistics = {m: summarize(rows, cases) for m, rows in scores.items()}
        changes = {}
        for name in spec["contrasts"]:
            a, b = name.split("_to_")
            changes[name] = compare(scores[a], scores[b], cases)
        table = list(paired(model, cases, prompts, scores))
        report["runs"][model] = dict(
            reused=len(cases), generated=sum(len(records[m]) for m in NEW_MODES), repeated_exact=repeats,
            identical_prompt_checks=len(identical), receipts=receipts,
            missing_eos={m: [k for k, r in rs.items() if not r["ends_with_eos"]] for m, rs in records.items()},
            scores=statistics,
            read_path={g: read_path([r for r in table if r["labelled"] is flag])
                       for g, flag in (("axis", False), ("labelled", True))})
        out[f"{model}-charts.jsonl"] = b"".join(encode(row) for row in table)
        out[f"{model}-changes.json"] = encode(changes)
    report["sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in out.items()}
    out["summary.json"] = (json.dumps(report, indent=2) + "\n").encode()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = score(args.root)
    dest = args.root / "scores"
    if not args.replay:
        dest.mkdir()
    for file, content in data.items():
        path = dest / file
        if args.replay:
            check(path.read_bytes() == content, "changed score: " + file)
        else:
            path.write_bytes(content)
    print("Verified original, named, supplied and self-read differences and exact reversed repeats.")
