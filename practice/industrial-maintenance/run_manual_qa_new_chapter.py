"""Evaluate a verified safety-notes index extension and regenerate the existing QA panels."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

from evaluate_new_chapter_holdout import prepare_chapter_holdout, score_chapter_holdout
from manual_fault_parameter_lookup import FaultParameterLookup
from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from prepare_manual_service_extension import load_service_extension
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_display_binding import check_entry, count_passed, score_direct
from run_manual_qa_edition_runtime import generate, json_lines, read_json
from run_manual_qa_live_mixed import score_live
from run_manual_qa_lt_shell_uniqueness import fixture_row, request_for
from run_manual_qa_multibatch_sources import load_inputs, score_fresh


def check_manifest(root, current, added):
    original = read_json(root / "manual-help-card-editions/edition-index.json")["older_extraction"]["source"]
    official = {row["edition"]: row for row in (original, current)}
    if set(official) != set(added["editions"]):
        raise ValueError("New chapters must come from both indexed editions")
    for edition, expected in official.items():
        selected = added["editions"][edition]["source"]
        if any(selected[key] != expected[key] for key in ("model", "edition", "document_id", "pdf_sha256")):
            raise ValueError(f"The chapter for {edition} differs from the authenticated source")


def request_map(cases, prepare):
    return {case["id"]: prepare(case) for case in cases}


def prefixed(rows, panel):
    return [{**row, "panel": panel} for row in rows]


def compare_retrieval(cases, before, after):
    comparisons = []
    for case in cases:
        case_id = case["id"]
        need = set(case["expected"].get("evidence_in_context", case["expected"]["citations"]))
        old, new = before[case_id], after[case_id]
        comparisons.append({
            "case_id": case_id, "route_before": old["route"], "route_after": new["route"],
            "sent_ids_before": old["sent_ids"], "sent_ids_after": new["sent_ids"],
            "declared_reference_present_before": bool(need) and need <= set(old["sent_ids"]),
            "declared_reference_present_after": bool(need) and need <= set(new["sent_ids"]),
        })
    return comparisons


def score_new(index, cases, requests, outputs):
    rows = []
    for case in cases:
        case_id = case["id"]
        request, output = requests[case_id], outputs.get(case_id)
        if case["panel"] == "scope":
            row = fixture_row(case, request)
            row["passed"] &= output is None and not request["sent_ids"]
        else:
            row = score_fresh(index, case, request, output)
        rows.append({**row, "panel": f"chapter_{case['panel']}"})
    return rows


def score_regression(index, former_new, former_old, extra_observations, reasons, requests, outputs):
    first = []
    for case in former_new:
        case_id = case["id"]
        request, output = requests[case_id], outputs.get(case_id)
        first.append(
            score_direct(case, request, output, reasons[case_id]) if case_id in reasons else
            score_fresh(index, case, request, output)
        )
    second = score_live(index, [row for row in former_old if row["id"] not in reasons], requests, outputs)
    second.extend(
        score_direct(case, requests[case["id"]], outputs.get(case["id"]), reasons[case["id"]])
        for case in former_old if case["id"] in reasons
    )
    field = [score_fresh(index, case, requests[case["id"]], outputs.get(case["id"])) for case in extra_observations]
    return prefixed(first, "history_regression"), prefixed(second, "natural_regression"), prefixed(field, "observation_regression")


def expected_shapes(measurement, sizes, width):
    batches = measurement["generation_batches"]
    return [row["size"] for row in batches] == sizes and all(row["padded_width"] == width for row in batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "archive-passages", "older-passages", "extension-passages", "chapter-passages", "cache-dir", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    protocol = read_json(args.protocol)
    root = args.protocol.parent.parent
    for file, digest in protocol["sha256"].items():
        if sha256(root / file) != digest:
            raise ValueError(f"Input differs from the new-chapter protocol: {file}")

    older_protocol = root / "manual-qa-multibatch-sources/protocol.json"
    previous = SimpleNamespace(
        protocol=older_protocol, archive_passages=args.archive_passages, older_passages=args.older_passages,
        extension_passages=args.extension_passages,
    )
    (
        prompt, base, model_protocol, _, index, _, top_k, former_fixture, former_old, _,
        adapter_spec, original_passages, old_faults,
    ) = load_inputs(previous, read_json(older_protocol))
    checks = protocol["checks"]
    width = checks["padded_width"]

    fault = FaultParameterLookup(read_json(older_protocol.with_name("sources.json")))
    lt_shell = LtShellUniquenessLookup(adapter_spec, include_membership=True)

    def make_request(case):
        return prepare_request(index, case, top_k, lt_shell_lookup=lt_shell, fault_lookup=fault)

    chapter = read_json(args.protocol.with_name("cases.json"))
    fresh_cases = chapter["cases"]
    if [case["id"] for case in fresh_cases] != [f"j{number:02d}" for number in range(1, 15)]:
        raise ValueError("Expected the fourteen frozen new-chapter requests")
    earlier_questions = {
        case.get("question") for path in root.glob("*/*cases.json") if path != args.protocol.with_name("cases.json")
        for case in read_json(path).get("cases", [])
    }
    if any(case["question"] in earlier_questions for case in fresh_cases):
        raise ValueError("A new-chapter request matches an earlier fixture")

    binding_path = root / "manual-qa-display-binding/protocol.json"
    binding = read_json(binding_path)
    binding_cases = read_json(binding_path.with_name("cases.json"))["cases"]
    by_binding = {case["id"]: case for case in binding_cases}
    extra_observations = [
        {**by_binding[case_id], "panel": "field_observation", "expected": {
            "route": "model", "status": "abstain", "citations": [], "evidence_in_context": ids,
        }}
        for case_id, ids in binding["new_observations"].items()
    ]
    former_new = former_fixture["cases"]
    natural = former_new + former_old + extra_observations
    holdout_path = root / "manual-qa-binding-holdout/protocol.json"
    holdout_protocol = read_json(holdout_path)
    holdout = read_json(holdout_path.with_name("cases.json"))
    holdout_cases = holdout["cases"]
    chapter_before = request_map(fresh_cases, make_request)
    prior_before = request_map(natural, make_request)
    holdout_before = request_map(holdout_cases, make_request)
    before_size = len(index.passages)

    spec = read_json(args.protocol.with_name("sources.json"))
    check_manifest(root, base["source"], spec)
    chapter_passages = load_service_extension(args.chapter_passages, spec)
    if before_size != checks["corpus_before"] or len(chapter_passages) != checks["added_passages"]:
        raise ValueError("Corpus size differs from the frozen comparison")
    index.add_verified_passages(chapter_passages)

    fresh_requests = request_map(fresh_cases, make_request)
    prior_requests = request_map(natural, make_request)
    holdout_natural = request_map(holdout_cases, make_request)
    retrieval = compare_retrieval(fresh_cases, chapter_before, fresh_requests)
    old_delta = compare_retrieval(natural, prior_before, prior_requests)
    holdout_delta = compare_retrieval(holdout_cases, holdout_before, holdout_natural)

    holdout_requests, plan, entry_checks = prepare_chapter_holdout(index, make_request, holdout, holdout_protocol, top_k)
    public_batches, raw_batches = {}, {}

    def generate_panel(name, requests):
        replies, metrics = generate(
            requests, prompt, base, model_protocol, args.cache_dir, width, time_batches=True, constrain_refusal=True,
        )
        raw_batches[name] = replies
        public_batches[name] = metrics
        return replies

    chapter_rows = score_new(index, fresh_cases, fresh_requests, generate_panel("chapter", fresh_requests))
    history_rows, natural_rows, observation_rows = score_regression(
        index, former_new, former_old, extra_observations, binding["lookup_reasons"], prior_requests,
        generate_panel("historical_natural", prior_requests),
    )
    old_result = {
        "passed": all(row["passed"] for row in history_rows + natural_rows + observation_rows),
        "fault_history": count_passed(history_rows), "natural": count_passed(natural_rows),
        "field_observations": count_passed(observation_rows),
    }

    holdout_outputs = generate_panel("historical_holdout", holdout_requests)
    holdout_summary, holdout_rows = score_chapter_holdout(
        holdout, holdout_protocol, index, holdout_requests, plan, entry_checks, holdout_outputs,
        public_batches["historical_holdout"], old_result,
    )
    expanded_passages = {row["id"]: row for row in index.passages}
    binding_rows = []
    for case in binding_cases:
        result = check_entry(index, fault, make_request, case, top_k, expanded_passages)
        row = fixture_row(case, result)
        row["passed"] &= (result["reply"] or {}).get("status") == case["expected"]["status"]
        binding_rows.append({**row, "panel": "prior_binding_entry"})
    inject = [{
        **fixture_row(case, request_for(index, lt_shell, case, top_k, adapter_spec, original_passages)),
        "panel": "prior_evidence_injection",
    } for case in old_faults if case["context"] != "retrieved"]

    chapters = {
        panel: count_passed([row for row in chapter_rows if row["panel"] == f"chapter_{panel}"])
        for panel in checks["fresh_panels"]
    }
    by_case, by_result = ({row["id"]: row for row in fresh_cases}, {row["case_id"]: row for row in chapter_rows})
    pairs = [{
        "case_ids": [one, two],
        "passed": (
            by_case[one]["question"] == by_case[two]["question"] and by_case[one]["edition"] != by_case[two]["edition"]
            and by_result[one]["passed"] and by_result[two]["passed"]
            and set(by_result[one]["citations"]).isdisjoint(by_result[two]["citations"])
        ),
    } for one, two in chapter["edition_pairs"]]
    ready = {
        panel: {
            name: sum(row[name] for row in retrieval if by_case[row["case_id"]]["panel"] == panel)
            for name in ("declared_reference_present_before", "declared_reference_present_after")
        }
        for panel in ("point", "cross_passage", "insufficient")
    }
    gates = {
        **{f"chapter_{key}": val["passed"] == val["cases"] == checks["fresh_panels"][key] for key, val in chapters.items()},
        "chapter_edition_pairs": sum(pair["passed"] for pair in pairs) == len(pairs) == checks["new_edition_pairs"],
        "expanded_retrieval": all(
            row["declared_reference_present_before"] == 0
            and row["declared_reference_present_after"] == checks["fresh_panels"][panel] for panel, row in ready.items()
        ),
        "natural_regression": old_result["passed"] and (
            len(history_rows), len(natural_rows), len(observation_rows)
        ) == (checks["previous_fault_history"], checks["previous_natural"], checks["previous_new_observations"]),
        "holdout_regression": holdout_summary["passed"] and len(holdout_rows) == checks["previous_holdout_score_rows"],
        "old_entry_cases": sum(row["passed"] for row in binding_rows) == len(binding_rows) == checks["previous_entry"],
        "old_evidence_injections": sum(row["passed"] for row in inject) == len(inject) == checks["previous_injections"],
        "batch_shapes": all(expected_shapes(public_batches[key], shape, width) for key, shape in checks["model_shapes"].items()),
    }
    summary = {
        "passed": all(gates.values()), "gates": gates, "chapter_panels": chapters, "chapter_edition_pairs": pairs,
        "corpus_sizes": {"before": before_size, "after": len(index.passages)}, "chapter_retrieval": ready,
        "old_natural_sent_ids_changed": [row["case_id"] for row in old_delta if row["sent_ids_before"] != row["sent_ids_after"]],
        "old_holdout_natural_sent_ids_changed": [row["case_id"] for row in holdout_delta if row["sent_ids_before"] != row["sent_ids_after"]],
        "natural_regression": old_result, "holdout_regression": holdout_summary,
        "previous_entry": count_passed(binding_rows), "previous_injections": count_passed(inject),
        "measurements": public_batches,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    raw_hashes = {}
    for key, replies in raw_batches.items():
        raw = args.output / f"{key}-outputs-local.jsonl"
        raw.write_text(json_lines(replies.values()), encoding="utf-8", newline="\n")
        raw_hashes[key] = sha256(raw)
    scores = args.output / "scores.jsonl"
    scores.write_text(json_lines(chapter_rows + history_rows + natural_rows + observation_rows + holdout_rows + binding_rows + inject),
                      encoding="utf-8", newline="\n")
    write_json(args.output / "retrieval.json", {"chapter": retrieval, "previous_natural": old_delta, "previous_holdout": holdout_delta})
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        "protocol_sha256": sha256(args.protocol), "scores_sha256": sha256(scores),
        "retrieval_sha256": sha256(args.output / "retrieval.json"), "raw_outputs_sha256": raw_hashes,
        "chapter_passages_sha256": sha256(args.chapter_passages), "extension_passages_sha256": sha256(args.extension_passages),
        "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "model_id": model_protocol["model_id"], "revision": model_protocol["model_revision"],
        "weights_sha256": model_protocol["weights_sha256"], "quantization": model_protocol["quantization"],
        "decoding": base["decoding"], "top_k": top_k,
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "evaluate_new_chapter_holdout.py", PROJECT / "prepare_manual_service_extension.py",
            PROJECT / "run_manual_qa_binding_holdout.py", PROJECT / "run_manual_qa_display_binding.py",
            PROJECT / "run_manual_qa_multibatch_sources.py", PROJECT / "run_manual_qa_edition_runtime.py",
            PROJECT / "manual_qa_editions.py", PROJECT / "manual_help_card_editions.py",
            PROJECT / "manual_fault_parameter_lookup.py", PROJECT / "manual_lt_shell_uniqueness.py",
            PROJECT / "run_manual_qa_refusal.py", MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
    })
    print(f"Chapter gates: {summary['gates']}; new: {chapters}; prior: {old_result}; holdout: {holdout_summary['gates']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
