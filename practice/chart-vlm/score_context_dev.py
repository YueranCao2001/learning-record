"""Audit the matched image-context controls. Only the prior texts are used, no new labels."""

import argparse
import json
from pathlib import Path

from run_context_dev import (MODELS, PLAN, PREVIOUS, PROTOCOL, TREATMENTS, check, check_hash,
                             context_matches, frozen, load_json, read_cases, request_hash, sha256, subjects)
from score_operand_dev import scored


PLAN_SHA = "5cfdc6c4326ae05119a08e66fc32f82c44f30fff183592438db1e707d73ab4d0"


def validated(root, name, mode, groups, original, weights, repeat):
    questions = subjects(groups, repeat)
    folder = root / ("recheck" if repeat else "run") / name / mode
    prior = load_json(PREVIOUS / "run" / name / "given/run-receipt.json")
    expected = {k: prior[k] for k in ("model_id", "revision", "software", "model_config", "generation", "weight_sha256")}
    expected.update(model=name, mode=mode, recheck=repeat, cases=len(questions), questions_sha256=request_hash(questions),
                    peft=load_json(PLAN)["peft"], adapter_sha256=weights.get(name),
                    exact_loaded_tensors=0 if name == "base" else 224, protocol_sha256=PLAN_SHA,
                    runner_sha256=sha256(PROTOCOL.parent / "run_context_dev.py"),
                    predictions_sha256=sha256(folder / "predictions.jsonl"))
    check(expected == load_json(folder / "run-receipt.json"), f"{folder}: changed run")
    rows = read_cases(folder / "predictions.jsonl")
    check(list(rows) == list(questions), "wrong control order")
    for key, row in rows.items():
        check(all(context_matches(row, original[k]) for k in groups[key][0]), "changed token budget")
        check(0 < row["generated_tokens"] <= expected["generation"]["max_new_tokens"]
              and row["output"].startswith(row["first_token"]) and row["ends_with_eos"] is True,
              "unexpected continuation")
    return rows


def report(root):
    check_hash(PROTOCOL, PLAN_SHA)
    cases, groups, weights, _ = frozen(root / "images.json")
    inputs = root / "inputs.json"
    check_hash(inputs, "d827d8d11042f753aa81fb833a8133f8184e4c6d70d56ac5dcc0c5b94d5302f0")
    audit = load_json(inputs)
    check_hash(PROTOCOL.parent / "verify_context_tokens.py", audit["source_sha256"])
    check(list(audit["rows"]) == list(groups), "missing input audit")
    data = dict(scope="Matched texts with true operands. Each text maps to two original pictures. No selection.",
                inputs_sha256=sha256(inputs), protocol_sha256=PLAN_SHA, scorer_sha256=sha256(Path(__file__)), models={})
    for name in MODELS:
        old = read_cases(PREVIOUS / "run" / name / "given/predictions.jsonl")
        texts = read_cases(PREVIOUS / "text" / name / "text.jsonl")
        for k, (ids, _) in groups.items():
            row = audit["rows"][k]
            check(row["tokens"] == old[k]["input_tokens"] and row["grid"] == old[k]["image_grid_thw"]
                  and set(row["pixels"]) == {*ids, *TREATMENTS} and len(set(row["pixels"].values())) == 4,
                  f"{k}: inconsistent processor inputs")
        results, repeats = {}, {}
        for mode in TREATMENTS:
            raw = validated(root, name, mode, groups, old, weights, False)
            sample = validated(root, name, mode, groups, old, weights, True)
            check(all(row == raw[k] for k, row in sample.items()), "different fresh-load response")
            results[mode] = raw
            repeats[mode] = len(sample)
        comparisons = {"text": texts, **results,
                       "original_0": {k: old[ids[0]] for k, (ids, _) in groups.items()},
                       "original_1": {k: old[ids[1]] for k, (ids, _) in groups.items()}}
        scores, counts = {}, {}
        for mode, rows in comparisons.items():
            values = {k: scored(rows[k], cases[k]) for k in groups}
            scores[mode] = values
            misses = [k for k, row in values.items() if row["strict"] != "correct"]
            counts[mode] = dict(correct=len(values) - len(misses), total=len(values), missed_prompt_ids=misses)
        table = []
        for k, (keys, _) in groups.items():
            table.append(dict(ids=keys, operands=cases[k]["operands"], expected=cases[k]["expected"],
                              text_tokens=texts[k]["input_tokens"], image_input_tokens=old[k]["input_tokens"],
                              image_grid_thw=old[k]["image_grid_thw"],
                              values={mode: r[k]["answer"] for mode, r in scores.items()},
                              statuses={mode: r[k]["strict"] for mode, r in scores.items()}))
        data["models"][name] = dict(counts=counts, repeat_matches=repeats, rows=table)
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    content = report(args.root)
    dest = args.root / "summary.json"
    if args.replay:
        check(dest.read_bytes() == content, "context summary mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(content)
    print("Verified all generated controls, original input lengths and reverse-order repeats.")
