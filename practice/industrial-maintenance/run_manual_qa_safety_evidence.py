"""Validate the safety-chapter evidence rules and regenerate the existing model panels."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_new_chapter_holdout import prepare_chapter_holdout, score_chapter_holdout
from manual_fault_parameter_lookup import FaultParameterLookup
from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from manual_safety_evidence import SafetyEvidenceLookup
from prepare_manual_service_extension import load_service_extension
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_display_binding import check_entry, count_passed
from run_manual_qa_edition_runtime import generate, json_lines, read_json
from run_manual_qa_lt_shell_uniqueness import ABSTAIN, fixture_row, request_for
from run_manual_qa_multibatch_sources import load_inputs, score_fresh, short_literal
from run_manual_qa_new_chapter import check_manifest, score_regression
from score_manual_safety_aliases import score_archived_role_aliases


def prepare_fixture(index, make_request, case, top_k, passages):
    mode = case["context"]
    if mode == "retrieved":
        return make_request(case)
    hits, selected = index.retrieve(case, top_k)
    passage_id = case["mutation"]["passage_id"]
    row = passages[passage_id]
    ids = {item["id"] for item in selected}
    if mode in {"omit_required", "tamper_source"}:
        if passage_id not in ids:
            raise ValueError(f"Cannot mutate an undelivered passage: {case['id']}")
        replacement = {**row, "text": row["text"] + "\nEdited fixture marker."}
        selected = [
            replacement if item["id"] == passage_id else item
            for item in selected if mode != "omit_required" or item["id"] != passage_id
        ]
    elif mode in {"append_unrelated", "append_wrong_edition"}:
        same_scope = (row["model"], row["edition"]) == (case["model"], case["edition"])
        if passage_id in ids or same_scope != (mode == "append_unrelated"):
            raise ValueError(f"Invalid append fixture: {case['id']}")
        selected = [*selected, row]
    else:
        raise ValueError(f"Unknown fixture context: {mode}")
    with patch.object(index, "retrieve", return_value=(hits, selected)):
        return make_request(case)


def entry_score(case, request):
    expected = case["expected"]
    row = fixture_row(case, request)
    reply = request["reply"] or {}
    claims = request.get("claim_evidence", [])
    row["claim_evidence"] = claims
    row["passed"] &= reply.get("status") == expected["status"] and claims == expected.get("claim_evidence", [])
    row["passed"] &= set(expected.get("evidence_in_context", expected["citations"])) <= set(request["sent_ids"])
    if case["context"] == "omit_required":
        row["passed"] &= case["mutation"]["passage_id"] not in request["sent_ids"]
    return {**row, "panel": case["panel"]}


def original_panel(cases, requests, expected_claims):
    rows = []
    for case in cases:
        case_id, expected = case["id"], case["expected"]
        request = requests[case_id]
        reply = request["reply"] or {}
        citations = reply.get("citations", [])
        claim_map = request.get("claim_evidence", [])
        if expected["status"] == "answer":
            answer = reply.get("answer")
            passed = (
                request["route"] == "lookup" and request["reason"] == "verified_safety_evidence"
                and reply.get("status") == "answer" and isinstance(answer, str)
                and short_literal(answer) in {short_literal(value) for value in expected["answer_options"]}
                and citations == expected["citations"]
                and claim_map == [
                    {"claim": claim, "citation": proof}
                    for claim, proof in zip(expected_claims[case_id], expected["citations"], strict=True)
                ]
            )
        else:
            expected_reason = expected.get("reason", "missing_safety_field_record")
            passed = request["route"] == "refuse" and request["reason"] == expected_reason and reply == ABSTAIN
        rows.append({
            "panel": "dec04_chapter_replay", "case_id": case_id, "edition": case["edition"],
            "route": request["route"], "reason": request["reason"], "citations": citations,
            "sent_ids": request["sent_ids"], "claim_evidence": claim_map, "passed": passed and request["payload"] is None,
        })
    return rows


def load_baseline(root, args, protocol):
    for name, expected in protocol["sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Input differs from the frozen safety-evidence protocol: {name}")
    previous = root / "2026-12-04"
    multibatch = previous / "manual-qa-multibatch-sources/protocol.json"
    old_args = SimpleNamespace(
        protocol=multibatch, archive_passages=args.archive_passages, older_passages=args.older_passages,
        extension_passages=args.extension_passages,
    )
    return previous, multibatch, load_inputs(old_args, read_json(multibatch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "archive-passages", "older-passages", "extension-passages", "chapter-passages",
                 "archived-chapter-run", "cache-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh safety-evidence output directory")
    protocol, root = read_json(args.protocol), args.protocol.parent.parent.parent
    previous, multibatch, sources = load_baseline(root, args, protocol)
    (
        prompt, base, model_protocol, _, index, _, top_k, former_fixture, former_old, _,
        adapter_spec, original_passages, old_faults,
    ) = sources
    checks, width = protocol["checks"], protocol["padded_width"]

    chapter = previous / "manual-qa-new-chapter"
    safety_spec = read_json(chapter / "sources.json")
    check_manifest(previous, base["source"], safety_spec)
    index.add_verified_passages(load_service_extension(args.chapter_passages, safety_spec))
    if len(index.passages) != checks["corpus_passages"]:
        raise ValueError("The safety evidence candidate requires the frozen 25 snippets")
    by_passage = {row["id"]: row for row in index.passages}
    fault = FaultParameterLookup(read_json(multibatch.with_name("sources.json")))
    lt_shell = LtShellUniquenessLookup(adapter_spec, include_membership=True)
    safety = SafetyEvidenceLookup(safety_spec)

    def make_request(case, resolver=safety):
        return prepare_request(index, case, top_k, lt_shell_lookup=lt_shell, fault_lookup=fault, safety_lookup=resolver)

    def prepare_cases(cases, resolver=safety):
        return {case["id"]: make_request(case, resolver) for case in cases}

    archived = read_json(chapter / "run-receipt.json")
    if sha256(args.archived_chapter_run / "chapter-outputs-local.jsonl") != archived["raw_outputs_sha256"]["chapter"]:
        raise ValueError("The archived December 4 model replies do not match their receipt")
    aliases = score_archived_role_aliases(
        args.protocol.with_name("aliases.json"),
        cases_path=chapter / "cases.json", scores_path=chapter / "scores.jsonl",
        outputs_path=args.archived_chapter_run / "chapter-outputs-local.jsonl", passages_path=args.chapter_passages,
    )
    old_chapter = read_json(chapter / "cases.json")["cases"]
    replay = original_panel(old_chapter, prepare_cases(old_chapter), protocol["archived_claims"])

    case_path = args.protocol.with_name("cases.json")
    fixture = read_json(case_path)
    cases = fixture["cases"]
    old_questions = {
        case.get("question") for path in previous.glob("*/*cases.json") for case in read_json(path).get("cases", [])
    }
    if any(case["question"] in old_questions for case in cases):
        raise ValueError("A fresh safety-evidence request repeats an earlier fixture question")
    requests = {case["id"]: prepare_fixture(index, make_request, case, top_k, by_passage) for case in cases}
    fallbacks = [case for case in cases if case["expected"]["route"] == "model"]
    direct = [entry_score(case, requests[case["id"]]) for case in cases if case["expected"]["route"] != "model"]

    binding = previous / "manual-qa-display-binding"
    binding_protocol = read_json(binding / "protocol.json")
    binding_cases = read_json(binding / "cases.json")["cases"]
    binding_by_id = {case["id"]: case for case in binding_cases}
    observations = [
        {**binding_by_id[case_id], "panel": "field_observation", "expected": {
            "route": "model", "status": "abstain", "citations": [], "evidence_in_context": ids,
        }}
        for case_id, ids in binding_protocol["new_observations"].items()
    ]
    earlier = former_fixture["cases"] + former_old + observations
    earlier_requests = prepare_cases(earlier)
    holdout_protocol_path = previous / "manual-qa-binding-holdout/protocol.json"
    holdout_protocol = read_json(holdout_protocol_path)
    holdout = read_json(holdout_protocol_path.with_name("cases.json"))
    holdout_requests, plan, holdout_entries = prepare_chapter_holdout(index, make_request, holdout, holdout_protocol, top_k)
    unchanged_scoped = earlier_requests == prepare_cases(earlier, None) and (
        prepare_cases(holdout["cases"]) == prepare_cases(holdout["cases"], None)
    )

    raw_batches, measurements = {}, {}

    def generate_batch(name, to_model):
        replies, timing = generate(
            to_model, prompt, base, model_protocol, args.cache_dir, width, time_batches=True, constrain_refusal=True,
        )
        raw_batches[name], measurements[name] = replies, timing
        return replies

    fallbacks_outputs = generate_batch("new_fallbacks", {case["id"]: requests[case["id"]] for case in fallbacks})
    fallback_rows = [score_fresh(index, case, requests[case["id"]], fallbacks_outputs.get(case["id"])) for case in fallbacks]
    earlier_output = generate_batch("prior_natural", earlier_requests)
    earlier_groups = score_regression(
        index, former_fixture["cases"], former_old, observations,
        binding_protocol["lookup_reasons"], earlier_requests, earlier_output,
    )
    older = {key: count_passed(rows) for key, rows in zip(("fault_history", "natural", "field_observation"), earlier_groups, strict=True)}
    older["passed"] = all(row["passed"] == row["cases"] for row in older.values())
    holdout_output = generate_batch("prior_holdout", holdout_requests)
    holdout_summary, holdout_rows = score_chapter_holdout(
        holdout, holdout_protocol, index, holdout_requests, plan, holdout_entries, holdout_output,
        measurements["prior_holdout"], older,
    )

    prior_entry = []
    for case in binding_cases:
        request = check_entry(index, fault, make_request, case, top_k, by_passage)
        row = fixture_row(case, request)
        row["passed"] &= (request["reply"] or {}).get("status") == case["expected"]["status"]
        prior_entry.append({**row, "panel": "prior_entry"})
    injections = [{
        **fixture_row(case, request_for(index, lt_shell, case, top_k, adapter_spec, original_passages)),
        "panel": "prior_evidence_injection",
    } for case in old_faults if case["context"] != "retrieved"]

    fresh = direct + fallback_rows
    panels = {name: count_passed([row for row in fresh if row["panel"] == name]) for name in checks["panels"]}
    by_case = {case["id"]: case for case in cases}
    scored = {row["case_id"]: row for row in fresh}
    pairs = [{
        "case_ids": [one, two], "passed": (
            by_case[one]["question"] == by_case[two]["question"]
            and by_case[one]["edition"] != by_case[two]["edition"]
            and scored[one]["passed"] and scored[two]["passed"]
            and set(scored[one]["citations"]).isdisjoint(scored[two]["citations"])
        ),
    } for one, two in fixture["edition_pairs"]]
    replay_counts = count_passed(replay)
    gates = {
        **{f"fresh_{name}": row["passed"] == row["cases"] == checks["panels"][name] for name, row in panels.items()},
        "edition_pairs": len(pairs) == sum(row["passed"] for row in pairs) == checks["edition_pairs"],
        "archived_chapter_replay": replay_counts["cases"] == replay_counts["passed"] == checks["dec04_chapter_cases"],
        "role_alias_adjudication": (
            aliases["frozen_literal_passes"] == 0
            and aliases["source_backed_role_passes"] == len(aliases["cases"]) == checks["archived_role_aliases"]
        ),
        "prior_routes_and_context": unchanged_scoped,
        "prior_natural": older["passed"] and [older[k]["cases"] for k in ("fault_history", "natural", "field_observation")] == [12, 12, 2],
        "prior_holdout": holdout_summary["passed"] and len(holdout_rows) == 28,
        "prior_entry": len(prior_entry) == sum(row["passed"] for row in prior_entry) == 18,
        "prior_injections": len(injections) == sum(row["passed"] for row in injections) == 9,
        "fixed_gpu_batches": all(
            [item["size"] for item in measurements[key]["generation_batches"]] == layout
            for key, layout in checks["model_batches"].items()
        ),
    }
    summary = {
        "passed": all(gates.values()), "gates": gates, "fresh": count_passed(fresh), "fresh_panels": panels,
        "edition_pairs": pairs, "dec04_chapter_replay": replay_counts, "archived_role_aliases": aliases,
        "prior_natural": older, "prior_holdout": holdout_summary, "prior_entry": count_passed(prior_entry),
        "prior_injections": count_passed(injections), "measurements": measurements,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    raw_hashes = {}
    for panel, rows in raw_batches.items():
        raw = args.output / f"{panel}-outputs-local.jsonl"
        raw.write_text(json_lines(rows.values()), encoding="utf-8", newline="\n")
        raw_hashes[panel] = sha256(raw)
    scores = args.output / "scores.jsonl"
    scores.write_text(json_lines(fresh + replay + [row for group in earlier_groups for row in group]
                                + holdout_rows + prior_entry + injections), encoding="utf-8", newline="\n")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        "protocol_sha256": sha256(args.protocol), "scores_sha256": sha256(scores), "raw_outputs_sha256": raw_hashes,
        "chapter_passages_sha256": sha256(args.chapter_passages), "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"], "weights_sha256": model_protocol["weights_sha256"],
        "quantization": model_protocol["quantization"], "decoding": base["decoding"], "top_k": top_k,
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "manual_safety_evidence.py", PROJECT / "score_manual_safety_aliases.py",
            PROJECT / "manual_qa_editions.py", PROJECT / "run_manual_qa_edition_runtime.py",
            PROJECT / "evaluate_new_chapter_holdout.py", PROJECT / "run_manual_qa_new_chapter.py",
            PROJECT / "run_manual_qa_refusal.py", MODEL_PROJECT / "run_baseline.py",
        )},
    })
    print(f"Safety evidence: {summary['passed']}; fresh {summary['fresh']}; Dec 4 chapter {replay_counts}; gates {gates}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
