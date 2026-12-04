"""Diagnose the l03 regression and validate evidence-bound display/history answers."""

import argparse
import collections
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manual_fault_parameter_lookup import FaultParameterLookup
from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from measure_l03_context import prepare_l03_matrix, score_l03_matrix
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_edition_runtime import fact_matches, generate, json_lines, read_json
from run_manual_qa_live_mixed import score_live
from run_manual_qa_lt_shell_uniqueness import fixture_row, request_for
from run_manual_qa_multibatch_sources import load_inputs, prepare, score_fresh, short_literal


def check_entry(index, fault, prepare_case, case, top_k, passages):
    mode = case["context"]
    if mode == "retrieved":
        return prepare_case(case)
    hits, selected = index.retrieve(case, top_k)
    edition = case["edition"]
    ids = fault.sources[edition]
    target_id = ids["o-t"]["id"]
    source = passages[target_id]
    if target_id not in {row["id"] for row in selected}:
        raise ValueError("Mutation requires the original same-edition O-t row")
    if mode == "omit_source":
        changed = [row for row in selected if row["id"] != target_id]
    elif mode == "cross_edition":
        foreign, = [value["o-t"]["id"] for key, value in fault.sources.items() if key != edition]
        changed = [*selected, passages[foreign]]
    elif mode == "duplicate_source":
        changed = [*selected, source]
    else:
        if mode == "truncate_before_code":
            body = source["text"].split("P00-", 1)[0]
        elif mode == "swapped_body":
            body = passages[ids["o-volt"]["id"]]["text"]
        else:
            raise ValueError(f"Unrecognized evidence fixture mode: {mode}")
        changed = [{**source, "text": body} if row["id"] == target_id else row for row in selected]
    with patch.object(index, "retrieve", return_value=(hits, changed)):
        return prepare_case(case)


def score_direct(case, request, output, reason):
    expected = case["expected"]
    reply = request["reply"] or {}
    answer, citations = reply.get("answer"), reply.get("citations", [])
    if expected["answer_kind"] == "literal":
        matched = isinstance(answer, str) and short_literal(answer) in {
            short_literal(value) for value in expected["answer_options"]
        }
    else:
        matched = fact_matches(answer, expected)
    return {
        "case_id": case["id"], "edition": case["edition"], "route": request["route"],
        "reason": request["reason"], "citations": citations, "sent_ids": request["sent_ids"],
        "model_called": output is not None, "facts_match": matched,
        "passed": (
            request["route"] == "lookup" and request["reason"] == reason and reply.get("status") == "answer"
            and request["payload"] is None and output is None and matched
            and sorted(citations) == sorted(expected["citations"]) and set(citations) <= set(request["sent_ids"])
        ),
    }


def factor_results(matrix):
    cells = {(row["background"], row["context"]): row["passed"] for row in matrix}
    return {
        "added_fragment_changed_success": {
            group: cells[group, "original_context"] != cells[group, "additional_fragment"]
            for group in ("original_peers", "expanded_peers")
        },
        "peer_group_changed_success": {
            context: cells["original_peers", context] != cells["expanded_peers", context]
            for context in ("original_context", "additional_fragment")
        },
    }


def count_passed(rows):
    return {"cases": len(rows), "passed": sum(row["passed"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "archive-passages", "older-passages", "extension-passages", "cache-dir", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    protocol = read_json(args.protocol)
    root = args.protocol.parent.parent
    for file, digest in protocol["sha256"].items():
        if sha256(root / file) != digest:
            raise ValueError(f"Input differs from the frozen display-binding protocol: {file}")
    upstream = root / "manual-qa-multibatch-sources/protocol.json"
    earlier_args = SimpleNamespace(
        protocol=upstream, archive_passages=args.archive_passages, older_passages=args.older_passages,
        extension_passages=args.extension_passages,
    )
    (
        prompt, base, model_protocol, _, index, old_lookup, top_k, earlier_fixture, older_cases, original_requests,
        lookup_spec, original_passages, old_faults,
    ) = load_inputs(earlier_args, read_json(upstream))
    checks = protocol["checks"]
    width = protocol["padded_width"]
    fresh_cases = earlier_fixture["cases"]
    all_cases = fresh_cases + older_cases
    expanded_requests = prepare(index, old_lookup, all_cases, top_k)
    matrix_requests, matrix_plan = prepare_l03_matrix(original_requests, expanded_requests)
    l03, = (case for case in older_cases if case["id"] == "l03")

    fault = FaultParameterLookup(read_json(upstream.with_name("sources.json")))
    lt_shell = LtShellUniquenessLookup(lookup_spec, include_membership=True)
    passages = {row["id"]: row for row in index.passages}

    def prepare_case(case):
        return prepare_request(index, case, top_k, lt_shell_lookup=lt_shell, fault_lookup=fault)

    fixture = read_json(args.protocol.with_name("cases.json"))
    entry = []
    for case in fixture["cases"]:
        request = check_entry(index, fault, prepare_case, case, top_k, passages)
        row = fixture_row(case, request)
        row["panel"] = "candidate_entry"
        row["passed"] &= (request["reply"] or {}).get("status") == case["expected"]["status"]
        entry.append(row)
    entry_by_id = {row["case_id"]: row for row in entry}
    by_id = {case["id"]: case for case in fixture["cases"]}
    pairs = sum(
        by_id[left]["question"] == by_id[right]["question"] and by_id[left]["edition"] != by_id[right]["edition"]
        and entry_by_id[left]["passed"] and entry_by_id[right]["passed"]
        and set(entry_by_id[left]["citations"]).isdisjoint(entry_by_id[right]["citations"])
        for left, right in fixture["edition_pairs"]
    )
    old_fault_results = []
    for case in old_faults:
        if case["context"] != "retrieved":
            request = request_for(index, lt_shell, case, top_k, lookup_spec, original_passages)
            old_fault_results.append({**fixture_row(case, request), "panel": "old_evidence_injection"})

    diagnostic_outputs, diagnostic_timing = generate(
        matrix_requests, prompt, base, model_protocol, args.cache_dir, width, time_batches=True, constrain_refusal=True,
    )
    matrix = score_l03_matrix(index, l03, matrix_requests, matrix_plan, diagnostic_outputs, diagnostic_timing)

    observation_cases = [
        {**by_id[case_id], "expected": {
            "route": "model", "status": "abstain", "citations": [], "evidence_in_context": ids,
        }}
        for case_id, ids in protocol["new_observations"].items()
    ]
    started = time.perf_counter()
    requests = {case["id"]: prepare_case(case) for case in all_cases + observation_cases}
    outputs, candidate_timing = generate(
        requests, prompt, base, model_protocol, args.cache_dir, width, time_batches=True, constrain_refusal=True,
    )
    direct = protocol["lookup_reasons"]
    fresh = []
    for case in fresh_cases:
        case_id = case["id"]
        request, output = requests[case_id], outputs.get(case_id)
        row = score_direct(case, request, output, direct[case_id]) if case_id in direct else score_fresh(
            index, case, request, output,
        )
        fresh.append({**row, "panel": case["panel"]})
    previous = score_live(index, [case for case in older_cases if case["id"] not in direct], requests, outputs)
    previous.extend(
        score_direct(case, requests[case["id"]], outputs.get(case["id"]), direct[case["id"]])
        for case in older_cases if case["id"] in direct
    )
    previous = [{**row, "panel": "previous_live"} for row in sorted(previous, key=lambda row: row["case_id"])]
    observations = [{
        **score_fresh(index, case, requests[case["id"]], outputs.get(case["id"])), "panel": "new_field_observation",
    } for case in observation_cases]
    candidate_timing["end_to_end_seconds"] = round(time.perf_counter() - started, 3)

    entry_counts = {
        kind: count_passed([row for row in entry if row["expected_route"] == route])
        for kind, route in (("entry_lookups", "lookup"), ("entry_passthrough", "model"), ("new_injections", "refuse"))
    }
    all_model_cases = [cid for cid, entry in requests.items() if entry["route"] == "model"]
    shape_sizes = [batch["size"] for batch in candidate_timing["generation_batches"]]
    gates = {
        **{key: value["passed"] == value["cases"] == checks[key] for key, value in entry_counts.items()},
        "matched_pairs": pairs == len(fixture["edition_pairs"]) == checks["matched_pairs"],
        "old_injections": sum(row["passed"] for row in old_fault_results) == len(old_fault_results) == checks["old_injections"],
        "fresh": sum(row["passed"] for row in fresh) == len(fresh) == checks["fresh"],
        "older": sum(row["passed"] for row in previous) == len(previous) == checks["older"],
        "new_observations": sum(row["passed"] for row in observations) == len(observations) == len(observation_cases),
        "matrix_batches": len(matrix) == diagnostic_timing["model_generate_calls"] == checks["diagnostic_batches"],
        "candidate_batches": all_model_cases == list(outputs) and shape_sizes == checks["candidate_batch_sizes"],
    }
    summary = {
        "passed": all(gates.values()), "gates": gates,
        "fresh": count_passed(fresh), "older": count_passed(previous), "entry_cases": entry_counts,
        "matched_pairs": pairs, "old_injections": count_passed(old_fault_results),
        "new_field_observations": count_passed(observations),
        "candidate_routes": dict(collections.Counter(request["route"] for request in requests.values())),
        "diagnostic_outcomes": factor_results(matrix), "diagnostic_measurements": diagnostic_timing,
        "candidate_measurements": candidate_timing,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    raw_diagnostic = args.output / "diagnostic-outputs-local.jsonl"
    raw_candidate = args.output / "candidate-outputs-local.jsonl"
    raw_diagnostic.write_text(json_lines(diagnostic_outputs.values()), encoding="utf-8", newline="\n")
    raw_candidate.write_text(json_lines(outputs.values()), encoding="utf-8", newline="\n")
    scores = args.output / "scores.jsonl"
    matrix_scores = args.output / "l03-diagnostic.json"
    scores.write_text(json_lines(entry + old_fault_results + fresh + previous + observations), encoding="utf-8", newline="\n")
    write_json(matrix_scores, matrix)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        "protocol_sha256": sha256(args.protocol),
        "diagnostic_outputs_sha256": sha256(raw_diagnostic), "candidate_outputs_sha256": sha256(raw_candidate),
        "scores_sha256": sha256(scores), "diagnostic_scores_sha256": sha256(matrix_scores),
        "extension_passages_sha256": sha256(args.extension_passages),
        "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "manual_fault_parameter_lookup.py", PROJECT / "manual_lt_shell_uniqueness.py",
            PROJECT / "measure_l03_context.py", PROJECT / "manual_qa_editions.py",
            PROJECT / "run_manual_qa_multibatch_sources.py", PROJECT / "run_manual_qa_edition_runtime.py",
            PROJECT / "run_manual_qa_refusal.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "weights_sha256": model_protocol["weights_sha256"], "quantization": model_protocol["quantization"],
        "adapter": None, "decoding": base["decoding"], "top_k": top_k,
    })
    print(f"Acceptance: {summary['passed']}; fresh: {summary['fresh']}; prior: {summary['older']}; matrix: {summary['diagnostic_outcomes']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
