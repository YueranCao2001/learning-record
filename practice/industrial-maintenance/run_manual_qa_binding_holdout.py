"""Independently verify manual QA binding and same-edition distractor handling."""

import argparse
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manual_fault_parameter_lookup import FaultParameterLookup
from manual_lt_shell_uniqueness import LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from measure_manual_holdout_context import prepare_holdout_context, verify_holdout_context
from run_extraction_baseline import MODEL_PROJECT, PROJECT, sha256, write_json
from run_manual_qa_display_binding import count_passed
from run_manual_qa_edition_runtime import generate, json_lines, read_json
from run_manual_qa_lt_shell_uniqueness import fixture_row
from run_manual_qa_multibatch_sources import load_inputs, score_fresh


def regression_witness(run, archive, checks):
    receipt = read_json(run / "run-receipt.json")
    archived_receipt = read_json(archive / "run-receipt.json")
    if receipt["protocol_sha256"] != sha256(archive / "protocol.json"):
        raise ValueError("The prior suite rerun does not have its archived protocol")
    for field, filename in (
        ("scores_sha256", "scores.jsonl"),
        ("diagnostic_outputs_sha256", "diagnostic-outputs-local.jsonl"),
        ("candidate_outputs_sha256", "candidate-outputs-local.jsonl"),
    ):
        if receipt[field] != sha256(run / filename):
            raise ValueError(f"The prior suite rerun changes outside its receipt: {filename}")
    result = read_json(run / "summary.json")
    counts = {
        "previous_fresh": result["fresh"]["passed"], "previous_old": result["older"]["passed"],
        "previous_entry_cases": sum(row["passed"] for row in result["entry_cases"].values()),
        "previous_evidence_injections": result["old_injections"]["passed"],
        "previous_field_observations": result["new_field_observations"]["passed"],
    }
    return {
        "passed": result["passed"] and all(count == checks[name] for name, count in counts.items()),
        **counts,
        "score_bytes_match": receipt["scores_sha256"] == archived_receipt["scores_sha256"],
        "candidate_output_bytes_match": receipt["candidate_outputs_sha256"] == archived_receipt["candidate_outputs_sha256"],
        "diagnostic_output_bytes_match": receipt["diagnostic_outputs_sha256"] == archived_receipt["diagnostic_outputs_sha256"],
    }


def request_with_context(index, make_request, case, top_k, by_passage):
    context = case["context"]
    if context == "retrieved":
        return make_request(case)
    hits, selected = index.retrieve(case, top_k)
    target = case["mutation"]["passage_id"]
    selected_ids = {row["id"] for row in selected}
    scope = (case["model"], case["edition"])
    if index.scopes_by_id.get(target) != scope:
        raise ValueError("Holdout mutations require an indexed same-edition passage")
    if context in {"omit_required", "only_required"}:
        if target not in selected_ids:
            raise ValueError(f"Cannot remove or isolate a passage absent from retrieval for {case['id']}")
        changed = [row for row in selected if (row["id"] == target) == (context == "only_required")]
    elif context == "append_unrelated":
        if target in selected_ids:
            raise ValueError("The unrelated passage is already selected")
        changed = [*selected, by_passage[target]]
    else:
        raise ValueError(f"Unexpected directly prepared context: {context}")
    with patch.object(index, "retrieve", return_value=(hits, changed)):
        return make_request(case)


def entry_result(case, request):
    row = fixture_row(case, request)
    row["panel"] = "holdout_entry"
    expected = case["expected"]
    reply = request["reply"] or {}
    row["passed"] &= reply.get("status") == expected["status"] and set(
        expected.get("evidence_in_context", expected["citations"])
    ) <= set(request["sent_ids"])
    if case["context"] == "omit_required":
        row["passed"] &= case["mutation"]["passage_id"] not in request["sent_ids"]
    return row


def compare_rows(fixture, entries, model):
    model_by_case = {}
    for row in model:
        model_by_case.setdefault(row["case_id"], []).append(row)
    model_pairs = []
    entry_pairs = []
    for left, right in fixture["context_pairs"]:
        if left in entries:
            base, extra = entries[left], entries[right]
            entry_pairs.append({
                "case_ids": [left, right], "passed": base["passed"] and extra["passed"]
                and base["verdict"] == extra["verdict"] and base["citations"] == extra["citations"]
                and extra["sent_ids"] == [*base["sent_ids"], fixture["by_id"][right]["mutation"]["passage_id"]],
            })
            continue
        clean, = model_by_case[left]
        augmented, = model_by_case[right]
        model_pairs.append({
            "case_ids": [left, right], "reference_only_passed": clean["passed"],
            "same_edition_distractor_passed": augmented["passed"],
            "reference_only_status": clean["status"], "same_edition_distractor_status": augmented["status"],
        })
    return entry_pairs, model_pairs


def acceptance(fixture, entry, model, regression, checks):
    lookup = count_passed([row for row in entry.values() if row["expected_route"] == "lookup"])
    refuse = count_passed([row for row in entry.values() if row["expected_route"] == "refuse"])
    entry_pairs, model_pairs = compare_rows(fixture, entry, model)
    field_rows = [row for row in model if row["declared_distractor_id"] is None]
    fields = count_passed(field_rows)
    model_by_case = {}
    for row in model:
        model_by_case.setdefault(row["case_id"], []).append(row)
    edition_pair_results = []
    for left, right in fixture["edition_pairs"]:
        left_case, right_case = fixture["by_id"][left], fixture["by_id"][right]
        left_rows = model_by_case[left] if left in model_by_case else [entry[left]]
        right_rows = model_by_case[right] if right in model_by_case else [entry[right]]
        edition_pair_results.append({
            "case_ids": [left, right], "panel": left_case["panel"],
            "passed": left_case["question"] == right_case["question"] and left_case["edition"] != right_case["edition"]
            and all(row["passed"] for row in (*left_rows, *right_rows))
            and {c for row in left_rows for c in row["citations"]}.isdisjoint(
                {c for row in right_rows for c in row["citations"]}
            ),
        })
    gates = {
        "holdout_lookups": lookup["cases"] == lookup["passed"] == checks["entry_lookups"],
        "partial_evidence_refusals": refuse["cases"] == refuse["passed"] == checks["entry_refusals"],
        "lookup_distractor_controls": len(entry_pairs) == sum(row["passed"] for row in entry_pairs) == checks["lookup_context_pairs"],
        "clean_model_targets": len(model_pairs) == sum(row["reference_only_passed"] for row in model_pairs) == checks["model_context_pairs"],
        "augmented_model_targets": len(model_pairs) == sum(row["same_edition_distractor_passed"] for row in model_pairs) == checks["model_context_pairs"],
        "field_observation_slots": fields["cases"] == fields["passed"] == checks["observation_slots"],
        "edition_pairs": all(pair["passed"] for pair in edition_pair_results)
        and sum(pair["panel"] == "model_fallback" for pair in edition_pair_results) == checks["model_edition_pairs"],
        "real_previous_regression": regression["passed"],
    }
    return {
        "passed": all(gates.values()), "gates": gates, "lookup": lookup, "early_refusal": refuse,
        "entry_context_pairs": entry_pairs, "model_context_pairs": model_pairs, "field_observation_slots": fields,
        "edition_pairs": edition_pair_results, "previous_regression": regression,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "archive-passages", "older-passages", "extension-passages", "cache-dir", "regression-run", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    protocol = read_json(args.protocol)
    root = args.protocol.parent.parent
    for file, digest in protocol["sha256"].items():
        if sha256(root / file) != digest:
            raise ValueError(f"An input differs from the frozen holdout protocol: {file}")
    checks = protocol["checks"]
    regression = regression_witness(args.regression_run, root / "manual-qa-display-binding", checks)
    upstream = root / "manual-qa-multibatch-sources/protocol.json"
    boot = SimpleNamespace(
        protocol=upstream, archive_passages=args.archive_passages, older_passages=args.older_passages,
        extension_passages=args.extension_passages,
    )
    prompt, base, model_protocol, _, index, _, top_k, _, _, _, lookup_spec, _, _ = load_inputs(boot, read_json(upstream))
    fault = FaultParameterLookup(read_json(upstream.with_name("sources.json")))
    lt_shell = LtShellUniquenessLookup(lookup_spec, include_membership=True)

    def make_request(case):
        return prepare_request(index, case, top_k, lt_shell_lookup=lt_shell, fault_lookup=fault)

    by_passage = {row["id"]: row for row in index.passages}
    fixture_path = args.protocol.with_name("cases.json")
    fixture = read_json(fixture_path)
    cases = fixture["cases"]
    if [case["id"] for case in cases] != [f"h{number:02d}" for number in range(1, 19)]:
        raise ValueError("Holdout case identifiers or order changed")
    earlier = {
        case.get("question") for path in root.glob("*/*cases.json") if path != fixture_path
        for case in read_json(path).get("cases", [])
    }
    if any(case["question"] in earlier for case in cases):
        raise ValueError("A holdout question duplicates an earlier fixture")
    fixture["by_id"] = {case["id"]: case for case in cases}
    reference = fixture["by_id"]
    entries, originals = {}, {}
    for case in cases:
        if case["context"] == "only_required_plus_unrelated":
            continue
        prepared = request_with_context(index, make_request, case, top_k, by_passage)
        if case["panel"] == "entry":
            entries[case["id"]] = entry_result(case, prepared)
        else:
            originals[case["id"]] = prepared

    alternatives = {}
    for left, right in fixture["context_pairs"]:
        if left in entries:
            continue
        clean, augmented = reference[left], reference[right]
        if (
            augmented["context"] != "only_required_plus_unrelated"
            or augmented["mutation"]["keep_passage_id"] != clean["mutation"]["passage_id"]
            or any(augmented[key] != clean[key] for key in ("question", "model", "edition", "expected"))
        ):
            raise ValueError("A model counterpart differs outside its declared context append")
        alternatives[left] = right
    distractors = {key: reference[value]["mutation"]["passage_id"] for key, value in alternatives.items()}
    ordered, plan = prepare_holdout_context(originals, distractors, by_passage, protocol["fixed_slots"])
    started = time.perf_counter()
    outputs, measurements = generate(
        ordered, prompt, base, model_protocol, args.cache_dir, protocol["padded_width"],
        time_batches=True, constrain_refusal=True,
    )
    model = []
    for slot in verify_holdout_context(ordered, plan, outputs, measurements):
        source = slot["source_case_id"]
        case_id = alternatives.get(source, source) if slot["declared_distractor_id"] and slot["batch_ordinal"] == 2 else source
        row = score_fresh(index, reference[case_id], ordered[slot["trial_id"]], outputs[slot["trial_id"]])
        model.append({**row, **slot})
    summary = acceptance(fixture, entries, model, regression, checks)
    summary["model_measurements"] = {**measurements, "generation_and_scoring_wall_seconds": round(time.perf_counter() - started, 3)}
    summary["fixture_cases"] = len(cases)

    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "holdout-outputs-local.jsonl"
    raw.write_text(json_lines(outputs.values()), encoding="utf-8", newline="\n")
    scores = args.output / "scores.jsonl"
    scores.write_text(json_lines([*entries.values(), *model]), encoding="utf-8", newline="\n")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        "protocol_sha256": sha256(args.protocol), "scores_sha256": sha256(scores), "raw_outputs_sha256": sha256(raw),
        "regression_summary_sha256": sha256(args.regression_run / "summary.json"),
        "regression_receipt_sha256": sha256(args.regression_run / "run-receipt.json"),
        "extension_passages_sha256": sha256(args.extension_passages),
        "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "weights_sha256": model_protocol["weights_sha256"], "quantization": model_protocol["quantization"],
        "decoding": base["decoding"], "top_k": top_k,
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "measure_manual_holdout_context.py", PROJECT / "manual_qa_editions.py",
            PROJECT / "manual_fault_parameter_lookup.py", PROJECT / "manual_lt_shell_uniqueness.py",
            PROJECT / "run_manual_qa_edition_runtime.py", PROJECT / "run_manual_qa_multibatch_sources.py",
            PROJECT / "run_manual_qa_refusal.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
    })
    print(f"Holdout checks: {summary['gates']}; model context pairs: {summary['model_context_pairs']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
