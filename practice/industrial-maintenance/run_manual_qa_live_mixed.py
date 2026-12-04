"""Run fresh mixed manual QA requests and verify their actual model outputs."""

import argparse
import collections
import json
import time
from pathlib import Path
from types import SimpleNamespace

from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_edition_runtime import frozen_setup, generate, json_lines, read_json, score_case
from run_manual_qa_lt_shell_uniqueness import check_sources, fixture_row, request_for
from run_manual_qa_baseline import RAG_PROJECT


def score_live(index, cases, requests, outputs):
    rows = []
    for case in cases:
        case_id = case["id"]
        request, output = requests[case_id], outputs.get(case_id)
        expected = case["expected"]
        row = score_case(index, case, request, output)
        cited_in_context = all(
            index.scopes_by_id.get(citation) == request["scope"] and citation in request["sent_ids"]
            for citation in row["citations"]
        )
        row.update(panel="live", citations_in_context=cited_in_context)
        row["passed"] &= cited_in_context
        if expected["route"] == "lookup":
            reply = request["reply"] or {}
            row["lookup_answer_exact"] = reply.get("answer") == expected["answer"]
            row["passed"] &= row["lookup_answer_exact"] and (
                request["reason"] == expected["reason"] and request["payload"] is None
            )
        elif expected["route"] == "refuse":
            row["passed"] &= request["payload"] is None
        rows.append(row)
    return rows


def acceptance(fixture, rows, faults, outputs, measurements, checks):
    by_id = {row["case_id"]: row for row in rows}
    by_case = {case["id"]: case for case in fixture["cases"]}
    pairs = []
    for left, right in fixture["edition_pairs"]:
        pair_ok = (
            by_case[left]["question"] == by_case[right]["question"]
            and by_case[left]["edition"] != by_case[right]["edition"]
            and by_id[left]["passed"] and by_id[right]["passed"]
            and set(by_id[left]["citations"]).isdisjoint(by_id[right]["citations"])
        )
        pairs.append({"case_ids": [left, right], "passed": pair_ok})
    model = [row for row in rows if row["expected_route"] == "model"]
    counts = dict(collections.Counter(row["prepared_route"] for row in rows))
    gates = {
        "live_routes": len(rows) == checks["live_requests"] and all(
            row["prepared_route"] == row["expected_route"] for row in rows
        ),
        "actual_model_calls": (
            list(outputs) == checks["fresh_model_ids"]
            and measurements["model_generate_calls"] == checks["model_generate_calls"]
            and sum(batch["size"] for batch in measurements["generation_batches"]) == len(outputs)
        ),
        "model_answers_and_citations": sum(row["passed"] for row in model) == len(model) == len(checks["fresh_model_ids"]),
        "direct_lookup": sum(row["passed"] for row in rows if row["expected_route"] == "lookup") == checks["live_lookup"],
        "pre_model_refusals": sum(row["passed"] for row in rows if row["expected_route"] == "refuse") == checks["live_refuse"],
        "edition_pairs": sum(pair["passed"] for pair in pairs) == len(pairs) == checks["edition_pairs"],
        "evidence_faults": sum(row["passed"] for row in faults) == len(faults) == checks["evidence_faults"],
    }
    return {
        "passed": all(gates.values()), "gates": gates, "live_case_count": len(rows),
        "live_passed": sum(row["passed"] for row in rows), "prepared_routes": counts, "edition_pairs": pairs,
        "model_answers": {"cases": len(model), **{key: sum(row[key] for row in model) for key in (
            "reference_sent", "citation_guard_accepted_answer", "correct_facts", "sufficient_citations", "passed",
        )}},
        "evidence_faults": {"cases": len(faults), "passed": sum(row["passed"] for row in faults)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "archive-passages", "older-passages", "cache-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh local output directory")
    protocol = read_json(args.protocol)
    result_root = args.protocol.parent.parent
    for path, digest in protocol["sha256"].items():
        if sha256(result_root / path) != digest:
            raise ValueError(f"Input differs from the frozen live-run protocol: {path}")

    fixed_sources_root = result_root / "manual-qa-lt-shell-uniqueness"
    historical = SimpleNamespace(
        protocol=result_root / "manual-qa-edition-runtime/protocol.json",
        archive_passages=args.archive_passages, older_passages=args.older_passages,
    )
    prompt, _, base, model_protocol, digests, setup = frozen_setup(historical)
    index, _, prior_editions, archive, top_k = setup
    reference_cases = read_json(fixed_sources_root / "cases.json")["cases"]
    fixture = read_json(args.protocol.with_name("cases.json"))
    cases = fixture["cases"]
    previously_seen = {
        case["question"] for case in (
            *prior_editions["cases"], *(case for case, _ in archive),
            *read_json(historical.protocol.with_name("cases.json"))["cases"], *reference_cases,
        )
    }
    if any(case["question"] in previously_seen for case in cases):
        raise ValueError("Fresh model evaluation questions must differ from previous frozen prompts")
    if [case["id"] for case in cases] != [f"l{number:02d}" for number in range(1, 13)]:
        raise ValueError("Live cases must retain their frozen execution order")

    spec = read_json(fixed_sources_root / "sources.json")
    passages = check_sources(index, spec, read_json(result_root / "manual-help-card-editions/edition-index.json"))
    lookup = LtShellUniquenessLookup(spec)

    started = time.perf_counter()
    requests = {case["id"]: prepare_request(index, case, top_k, lt_shell_lookup=lookup) for case in cases}
    routed = time.perf_counter()
    outputs, measurement = generate(
        requests, prompt["system_prompt"], base, model_protocol, args.cache_dir, protocol["padded_width"],
    )
    returned = time.perf_counter()
    rows = score_live(index, cases, requests, outputs)
    finished = time.perf_counter()

    faults = []
    for case in reference_cases:
        if case["context"] == "retrieved":
            continue
        result = request_for(index, lookup, case, top_k, spec, passages)
        row = fixture_row(case, result)
        faults.append({**row, "panel": "evidence_injection"})
    summary = acceptance(fixture, rows, faults, outputs, measurement, protocol["checks"])
    summary["model_request_ids"] = list(outputs)
    summary["measurements"] = {
        **measurement, "end_to_end_seconds": round(finished - started, 3),
        "retrieval_and_routing_seconds": round(routed - started, 6),
        "model_stage_seconds": round(returned - routed, 3),
        "reply_checks_seconds": round(finished - returned, 6),
    }

    args.output.mkdir(parents=True, exist_ok=False)
    raw_path = args.output / "outputs-local.jsonl"
    raw_path.write_text(json_lines(outputs.values()), encoding="utf-8", newline="\n")
    (args.output / "scores.jsonl").write_text(json_lines(rows + faults), encoding="utf-8", newline="\n")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        **digests, "protocol_sha256": sha256(args.protocol),
        "raw_outputs_sha256": sha256(raw_path), "scores_sha256": sha256(args.output / "scores.jsonl"),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "manual_qa_editions.py", PROJECT / "manual_lt_shell_uniqueness.py",
            PROJECT / "run_manual_qa_edition_runtime.py", PROJECT / "run_manual_qa_lt_shell_uniqueness.py",
            PROJECT / "manual_help_card_editions.py", PROJECT / "manual_help_card_lookup.py",
            PROJECT / "run_manual_qa_baseline.py", PROJECT / "review_manual_qa_baseline.py",
            MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py", RAG_PROJECT / "retrieval.py",
        )},
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "weights_sha256": model_protocol["weights_sha256"], "quantization": model_protocol["quantization"],
        "adapter": None, "decoding": base["decoding"], "top_k": top_k,
    })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
