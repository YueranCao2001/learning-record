"""Verify reviewed LT Shell lists through the edition QA entry point and replay fixed replies."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manual_lt_shell_uniqueness import LIST_CLAUSE, LtShellUniquenessLookup
from manual_qa_editions import prepare_request
from run_extraction_baseline import PROJECT, sha256, write_json
from run_manual_qa_edition_runtime import (
    fact_matches, frozen_setup, json_lines, read_json, score_case, verify_previous,
)


CONDITIONS = ("matched-baseline", "uniqueness")
ABSTAIN = {"status": "abstain", "answer": None, "citations": []}


def check_sources(index, spec, metadata):
    if spec["model"] != metadata["model"]:
        raise ValueError("Reviewed source model differs from the frozen index")
    passages = {row["id"]: row for row in index.passages}
    for edition, source in spec["editions"].items():
        info = metadata["editions"][edition]
        row = passages[source["passage_id"]]
        if (
            source["document_id"] != info.get("document_id", info.get("scope", {}).get("document_id"))
            or source["source_passages_sha256"] != info["source_passages_sha256"]
            or (row["model"], row["edition"]) != (spec["model"], edition)
        ):
            raise ValueError(f"Reviewed source does not match the indexed manual for {edition}")
    return passages


def mutate(selected, source, foreign, same_edition_control, mode):
    current, = [row for row in selected if row["id"] == source["passage_id"]]
    text = current["text"]
    if mode == "omit_source":
        return [same_edition_control]
    if mode == "foreign_only":
        return [foreign]
    if mode == "mixed":
        return [*selected, foreign]
    if mode == "duplicate_source":
        return [*selected, current]
    if mode == "wrong_page":
        updated = {**current, "page": current["page"] + 1}
    elif mode == "swapped_body":
        updated = {**current, "text": foreign["text"]}
    elif mode == "truncate_before_alternative":
        updated = {**current, "text": text[:text.index(" or ", source["list_start"], source["list_end"])]}
    elif mode == "truncate_older_tail":
        updated = {**current, "text": text[:-1]}
    elif mode == "delete_alternative":
        start = text.index(" or ", source["list_start"], source["list_end"])
        modified = text[:start] + text[source["list_end"]:]
        if LIST_CLAUSE.search(modified) is None:
            raise ValueError("This mutation must leave a parseable single-item clause")
        updated = {**current, "text": modified}
    else:
        raise ValueError(f"Undeclared context mode: {mode}")
    return [updated if row["id"] == current["id"] else row for row in selected]


def request_for(index, lookup, case, top_k, spec, passages):
    mode = case["context"]
    if mode == "retrieved":
        return prepare_request(index, case, top_k, lt_shell_lookup=lookup)
    hits, selected = index.retrieve(case, top_k)
    edition = case["edition"]
    source = spec["editions"][edition]
    foreign, = [
        passages[row["passage_id"]] for other, row in spec["editions"].items() if other != edition
    ]
    injected = mutate(selected, source, foreign, passages["p042-lt-features"], mode)
    with patch.object(index, "retrieve", return_value=(hits, injected)):
        return prepare_request(index, case, top_k, lt_shell_lookup=lookup)


def fixture_row(case, result):
    expected = case["expected"]
    reply = result["reply"] or {}
    route = result["route"]
    passed = (
        route == expected["route"]
        and result["reason"] == expected.get("reason", result["reason"])
        and reply.get("answer") == expected.get("answer")
        and reply.get("citations", []) == expected.get("citations", [])
    )
    if route == "refuse":
        passed &= reply == ABSTAIN and result["payload"] is None
    elif route == "lookup":
        passed &= reply.get("status") == "answer" and result["payload"] is None
    elif route == "model":
        payload = result["payload"]
        passed &= payload is not None and [row["id"] for row in payload["passages"]] == result["sent_ids"]
    return {
        "panel": "fixture", "case_id": case["id"], "edition": case["edition"], "context": case["context"],
        "expected_route": expected["route"], "route": route, "reason": result["reason"],
        "sent_ids": result["sent_ids"], "citations": reply.get("citations", []),
        "expected_verdict": expected.get("answer"), "verdict": reply.get("answer"), "passed": passed,
    }


def replay_model(index, lookup, cases, top_k, root, protocol_dir, condition, expected_lookups):
    receipt = read_json(protocol_dir / condition / "run-receipt.json")
    scores_path = protocol_dir / condition / "scores.jsonl"
    old_rows = {row["case_id"]: row for row in map(json.loads, scores_path.read_text(encoding="utf-8").splitlines())}
    raw_path = root / "outputs-local.jsonl"
    if receipt["raw_outputs_sha256"] != sha256(raw_path):
        raise ValueError(f"Frozen model reply bytes changed for {condition}")
    outputs = list(map(json.loads, raw_path.read_text(encoding="utf-8").splitlines()))
    if [row["sample_id"] for row in outputs] != [case["id"] for case in cases]:
        raise ValueError(f"Frozen model replies do not match every requested case: {condition}")

    rows = []
    for case, output in zip(cases, outputs, strict=True):
        case_id = case["id"]
        before = prepare_request(index, case, top_k)
        after = prepare_request(index, case, top_k, lt_shell_lookup=lookup)
        original = score_case(index, case, before, output)
        recorded = old_rows[case_id]
        if original != {key: recorded[key] for key in original}:
            raise ValueError(f"Frozen model verdict or retrieval changed for {case_id} ({condition})")
        intercepted = case_id in expected_lookups
        if intercepted:
            reply = after["reply"] or {}
            citations = reply.get("citations", [])
            passed = (
                after["route"] == "lookup" and after["reason"] == "complete_adapter_list"
                and after["payload"] is None and reply.get("status") == "answer"
                and fact_matches(reply.get("answer"), case["expected"])
                and citations == case["expected"]["citations"]
                and after["sent_ids"] == before["sent_ids"]
            )
        else:
            unchanged = after == before
            decision = score_case(index, case, after, output) if after["route"] == "model" else {}
            citations = decision.get("citations", [])
            passed = unchanged and decision == original and decision["passed"]
        rows.append({
            "panel": condition, "case_id": case_id, "route_before": before["route"], "route_after": after["route"],
            "passed_before": original["passed"], "passed_after": passed, "citations": citations,
            "model_reply_reused": not intercepted and after["route"] == "model",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("protocol", "archive-passages", "older-passages", "matched-baseline-run", "uniqueness-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    config = read_json(args.protocol)
    result_root = args.protocol.parent.parent
    for relative, digest in config["sha256"].items():
        if sha256(result_root / relative) != digest:
            raise ValueError(f"An input differs from the frozen protocol: {relative}")
    prior_root = result_root / "manual-qa-edition-runtime"
    previous = SimpleNamespace(
        protocol=prior_root / "protocol.json", archive_passages=args.archive_passages, older_passages=args.older_passages,
    )
    _, model_fixture, _, _, digests, setup = frozen_setup(previous)
    index, _, old_fixture, archive, top_k = setup
    legacy = verify_previous(*setup, digests["edition_scores_sha256"])
    spec = read_json(args.protocol.with_name("sources.json"))
    passages = check_sources(index, spec, read_json(result_root / "manual-help-card-editions/edition-index.json"))
    lookup = LtShellUniquenessLookup(spec)
    fixture = read_json(args.protocol.with_name("cases.json"))
    checks = config["checks"]
    legacy_requests = [case for case in old_fixture["cases"] if case["context_mode"] == "retrieved"]
    legacy_requests.extend(case for case, _ in archive)
    unchanged = sum(
        prepare_request(index, case, top_k, lt_shell_lookup=lookup) == prepare_request(index, case, top_k)
        for case in legacy_requests
    )
    cases = fixture["cases"]
    rows = [fixture_row(case, request_for(index, lookup, case, top_k, spec, passages)) for case in cases]
    subgroup = {"direct_cases": [], "model_routes": [], "scope_refusals": [], "evidence_refusals": []}
    for row in rows:
        key = {"lookup": "direct_cases", "model": "model_routes"}.get(row["expected_route"])
        if key is None:
            key = "scope_refusals" if row["context"] == "retrieved" else "evidence_refusals"
        subgroup[key].append(row)
    totals = {key: {"count": len(items), "passed": sum(row["passed"] for row in items)} for key, items in subgroup.items()}
    gates = {key: total["count"] == total["passed"] == checks[key] for key, total in totals.items()}
    by_id = {case["id"]: case for case in cases}
    results = {row["case_id"]: row for row in rows}
    pairs = sum(
        by_id[left]["question"] == by_id[right]["question"] and by_id[left]["edition"] != by_id[right]["edition"]
        and results[left]["passed"] and results[right]["passed"]
        and set(results[left]["citations"]).isdisjoint(results[right]["citations"])
        for left, right in fixture["edition_pairs"]
    )
    gates["edition_pairs"] = pairs == len(fixture["edition_pairs"]) == checks["edition_pairs"]
    gates["legacy_cpu_replay"] = legacy["legacy_scores_byte_match"] and legacy["legacy_rows"] == checks["legacy_cases"]
    gates["existing_entry_routes"] = unchanged == len(legacy_requests) == legacy["runtime_comparable_cases"]

    current_cases = [case for case in model_fixture["cases"] if case["expected"]["route"] == "model"]
    replays = {}
    for condition, source in zip(CONDITIONS, (args.matched_baseline_run, args.uniqueness_run), strict=True):
        old = replay_model(index, lookup, current_cases, top_k, source, prior_root, condition, checks["model_replay_lookup_ids"])
        rows.extend(old)
        replays[condition] = {
            "cases": len(old), "passed_before": sum(row["passed_before"] for row in old),
            "passed_after": sum(row["passed_after"] for row in old),
            "model_replies_reused": sum(row["model_reply_reused"] for row in old),
        }
        expected_cases = checks["model_replay_cases"]
        gates[condition] = replays[condition] == {
            "cases": expected_cases, "passed_before": checks["previous_passed"][condition], "passed_after": expected_cases,
            "model_replies_reused": expected_cases - len(checks["model_replay_lookup_ids"]),
        }

    summary = {
        "passed": all(gates.values()), "gates": gates, "fixture": totals,
        "edition_pairs_passed": pairs, "legacy": legacy,
        "existing_entry_unchanged": unchanged, "replayed_model_conditions": replays,
        "protocol_sha256": sha256(args.protocol),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "manual_qa_editions.py", PROJECT / "manual_lt_shell_uniqueness.py",
        )},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    (args.output / "scores.jsonl").write_text(json_lines(rows), encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
