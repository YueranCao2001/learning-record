"""Evaluate a pinned fault-history corpus extension with fresh multi-batch generation."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from manual_qa_editions import prepare_request, review_model_reply
from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from prepare_manual_service_extension import load_service_extension
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_baseline import RAG_PROJECT
from run_manual_qa_edition_runtime import fact_matches, frozen_setup, generate, json_lines, read_json
from run_manual_qa_live_mixed import score_live
from run_manual_qa_lt_shell_uniqueness import ABSTAIN, check_sources, fixture_row, request_for


def prepare(index, lookup, cases, top_k):
    return {
        case["id"]: prepare_request(index, case, top_k, lt_shell_lookup=lookup)
        for case in cases
    }


def load_inputs(args, protocol):
    root = args.protocol.parent.parent
    for file, digest in protocol["sha256"].items():
        if sha256(root / file) != digest:
            raise ValueError(f"A frozen multi-batch input changed: {file}")
    history = SimpleNamespace(
        protocol=root / "manual-qa-edition-runtime/protocol.json",
        archive_passages=args.archive_passages, older_passages=args.older_passages,
    )
    old_prompt, model_fixture, base, model_protocol, digests, setup = frozen_setup(history)
    index, _, historic_editions, archive, top_k = setup
    fixture = read_json(args.protocol.with_name("cases.json"))
    existing = read_json(root / "manual-qa-live-mixed/cases.json")["cases"]
    lookup_root = root / "manual-qa-lt-shell-uniqueness"
    fault_fixture = read_json(lookup_root / "cases.json")["cases"]
    prior_questions = {case["question"] for case in (
        *existing, *historic_editions["cases"], *model_fixture["cases"], *fault_fixture, *(case for case, _ in archive),
    )}
    fresh_cases = fixture["cases"]
    if any(case["question"] in prior_questions for case in fresh_cases):
        raise ValueError("The fault-history panel contains an already-used question")
    if [case["id"] for case in fresh_cases] != [f"n{i:02d}" for i in range(1, 13)]:
        raise ValueError("Expected all twelve fault-history cases in their frozen order")

    edition_meta = read_json(root / "manual-help-card-editions/edition-index.json")
    source_spec = read_json(args.protocol.with_name("sources.json"))
    pdf_sources = {base["source"]["edition"]: base["source"]}
    previous_older = edition_meta["older_extraction"]["source"]
    pdf_sources[previous_older["edition"]] = previous_older
    if set(source_spec["editions"]) != set(pdf_sources):
        raise ValueError("Expected both publisher PDFs from the established collection")
    for edition, source in pdf_sources.items():
        extension = source_spec["editions"][edition]["source"]
        if any(extension[key] != source[key] for key in ("model", "edition", "document_id", "pdf_sha256")):
            raise ValueError(f"The extension does not cite the established {edition} source")
    extra_rows = load_service_extension(args.extension_passages, source_spec)
    if len(extra_rows) != protocol["checks"]["expansion_passages"]:
        raise ValueError("The expected number of supplemental passages was not loaded")
    lookup_spec = read_json(lookup_root / "sources.json")
    original_passages = check_sources(index, lookup_spec, edition_meta)
    lookup = LtShellUniquenessLookup(lookup_spec)
    original_requests = prepare(index, lookup, existing, top_k)
    previous_scores = [
        row for line in (root / "manual-qa-live-mixed/scores.jsonl").read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["panel"] == "live"
    ]
    if [row["case_id"] for row in previous_scores] != list(original_requests) or any(
        original_requests[row["case_id"]]["sent_ids"] != row["sent_ids"]
        or original_requests[row["case_id"]]["route"] != row["prepared_route"]
        or not row["passed"]
        for row in previous_scores
    ):
        raise ValueError("The current code could not reproduce the archived initial routes and contexts")
    index.add_verified_passages(extra_rows)
    return (
        old_prompt["system_prompt"], base, model_protocol, digests, index, lookup, top_k,
        fixture, existing, original_requests, lookup_spec, original_passages, fault_fixture,
    )


def short_literal(value):
    return " ".join(value.strip().removesuffix(".").strip().casefold().split())


def score_fresh(index, case, request, output):
    expected = case["expected"]
    decision = request if output is None else review_model_reply(
        index, request, output["raw_reply"], output["stop_reason"],
    )
    reply = decision["reply"] or {}
    answer, citations = reply.get("answer"), reply.get("citations", [])
    related = expected.get("evidence_in_context", expected["citations"])
    delivered = set(related) <= set(request["sent_ids"])
    valid_scope = all(
        index.scopes_by_id.get(cited) == request["scope"] and cited in request["sent_ids"]
        for cited in citations
    )
    refs_match = set(citations) == set(expected["citations"])
    if expected["status"] == "abstain":
        facts_match = reply == ABSTAIN and decision["reason"] == "model_abstention"
    elif expected["answer_kind"] == "literal":
        facts_match = isinstance(answer, str) and short_literal(answer) in {
            short_literal(value) for value in expected["answer_options"]
        }
    else:
        facts_match = fact_matches(answer, expected)
    passed = (
        request["route"] == decision["route"] == expected["route"]
        and output is not None and delivered and valid_scope
        and reply.get("status") == expected["status"] and refs_match and facts_match
    )
    return {
        "panel": case["panel"], "case_id": case["id"], "edition": case["edition"],
        "prepared_route": request["route"], "final_route": decision["route"], "reason": decision["reason"],
        "expected_status": expected["status"], "status": reply.get("status"),
        "model_called": output is not None, "stop_reason": None if output is None else output["stop_reason"],
        "sent_ids": request["sent_ids"], "citations": citations, "expected_citations": expected["citations"],
        "related_evidence_delivered": delivered, "citations_in_context": valid_scope,
        "reference_citations_matched": refs_match, "facts_match": facts_match, "passed": passed,
    }


def summarize(fixture, fresh, prior, faults, outputs, measurements, requests, checks, width):
    panels = {}
    for key in checks["panels"]:
        group = [row for row in fresh if row["panel"] == key]
        panels[key] = {field: sum(row[field] for row in group) for field in (
            "related_evidence_delivered", "reference_citations_matched", "facts_match", "passed",
        )}
        panels[key]["count"] = len(group)
    results = {row["case_id"]: row for row in fresh}
    questions = {case["id"]: case for case in fixture["cases"]}
    pairs = [{
        "case_ids": [left, right],
        "passed": (
            questions[left]["question"] == questions[right]["question"]
            and questions[left]["edition"] != questions[right]["edition"]
            and results[left]["passed"] and results[right]["passed"]
            and set(results[left]["citations"]).isdisjoint(results[right]["citations"])
        ),
    } for left, right in fixture["edition_pairs"]]
    model_count = len(fresh) + checks["prior_model_requests"]
    events = measurements["generation_batches"]
    gates = {
        **{key: value["passed"] == value["count"] == checks["panels"][key] for key, value in panels.items()},
        "edition_pairs": sum(pair["passed"] for pair in pairs) == len(pairs) == checks["edition_pairs"],
        "prior_requests": sum(row["passed"] for row in prior) == len(prior) == checks["prior_requests"],
        "evidence_injections": sum(row["passed"] for row in faults) == len(faults) == checks["fault_requests"],
        "generation_batches": (
            len(outputs) == model_count and [batch["size"] for batch in events] == checks["batch_sizes"]
            and measurements["model_generate_calls"] == len(events)
            and [case_id for batch in events for case_id in batch["case_ids"]] == list(outputs)
            and [case_id for case_id, entry in requests.items() if entry["route"] == "model"] == list(outputs)
            and all(batch["padded_width"] == width and batch["model_generate_seconds"] > 0 for batch in events)
        ),
    }
    return {
        "passed": all(gates.values()), "gates": gates, "new_panels": panels, "edition_pairs": pairs,
        "prior_regression": {
            "cases": len(prior), "passed": sum(row["passed"] for row in prior),
            "changed_retrieval_ids": [row["case_id"] for row in prior if not row["same_retrieval_ids"]],
        },
        "evidence_injections": {"cases": len(faults), "passed": sum(row["passed"] for row in faults)},
        "measurements": measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("protocol", "archive-passages", "older-passages", "extension-passages", "cache-dir", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--refusal-comparison", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    protocol = read_json(args.protocol)
    constraint = PROJECT / "run_manual_qa_refusal.py"
    comparison = None if args.refusal_comparison is None else read_json(args.refusal_comparison)
    if comparison is not None and (
        comparison["base_protocol_sha256"] != sha256(args.protocol)
        or comparison["refusal_constraint_sha256"] != sha256(constraint)
    ):
        raise ValueError("The refusal comparison requires the original protocol and constraint code")
    (
        prompt, base, model_protocol, digests, index, lookup, top_k, fixture, old_cases, original_requests,
        lookup_spec, original_passages, fault_fixture,
    ) = load_inputs(args, protocol)
    fresh_cases = fixture["cases"]
    started = time.perf_counter()
    requests = prepare(index, lookup, fresh_cases + old_cases, top_k)
    routed = time.perf_counter()
    outputs, measurements = generate(
        requests, prompt, base, model_protocol, args.cache_dir, protocol["padded_width"], time_batches=True,
        constrain_refusal=comparison is not None,
    )
    if comparison is not None and measurements["prompt_tokens_sha256"] != comparison["prompt_tokens_sha256"]:
        raise ValueError("The refusal comparison must preserve the original generation inputs")
    fresh = [score_fresh(index, case, requests[case["id"]], outputs.get(case["id"])) for case in fresh_cases]
    prior = score_live(index, old_cases, requests, outputs)
    for row in prior:
        row["panel"] = "previous_live"
        row["same_retrieval_ids"] = original_requests[row["case_id"]]["sent_ids"] == row["sent_ids"]
    finished = time.perf_counter()
    faults = []
    for case in fault_fixture:
        if case["context"] != "retrieved":
            observed = request_for(index, lookup, case, top_k, lookup_spec, original_passages)
            faults.append({**fixture_row(case, observed), "panel": "evidence_injection"})

    measurements.update(
        requests=len(requests), retrieval_and_routing_seconds=round(routed - started, 6),
        end_to_end_seconds=round(finished - started, 3),
    )
    summary = summarize(fixture, fresh, prior, faults, outputs, measurements, requests, protocol["checks"], protocol["padded_width"])
    if comparison is not None:
        summary["condition"] = "refusal_constrained"
    args.output.mkdir(parents=True, exist_ok=False)
    raw_path = args.output / "outputs-local.jsonl"
    result_path = args.output / "scores.jsonl"
    raw_path.write_text(json_lines(outputs.values()), encoding="utf-8", newline="\n")
    result_path.write_text(json_lines(fresh + prior + faults), encoding="utf-8", newline="\n")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        **digests, "experiment_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(raw_path),
        "scores_sha256": sha256(result_path), "expanded_passages_sha256": sha256(args.extension_passages),
        "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "prepare_manual_service_extension.py", PROJECT / "prepare_manual_passages.py",
            PROJECT / "manual_qa_editions.py", PROJECT / "manual_help_card_editions.py",
            PROJECT / "run_manual_qa_edition_runtime.py", PROJECT / "run_manual_qa_live_mixed.py",
            PROJECT / "run_manual_qa_lt_shell_uniqueness.py", MODEL_PROJECT / "run_baseline.py",
            MODEL_PROJECT / "run_qlora_smoke.py", RAG_PROJECT / "retrieval.py",
            *((constraint,) if comparison is not None else ()),
        )},
        **({"comparison_sha256": sha256(args.refusal_comparison)} if comparison is not None else {}),
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "weights_sha256": model_protocol["weights_sha256"], "quantization": model_protocol["quantization"],
        "adapter": None, "decoding": base["decoding"], "top_k": top_k,
    })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
