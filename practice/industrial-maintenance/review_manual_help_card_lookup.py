"""Evaluate the scoped help-card lookup and byte-preserving model fallback."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from manual_help_card_lookup import HelpCardLookup
from review_manual_qa_baseline import (
    REASON, REVIEW_FIELDS, parse_response, score_row, summarize, validate_references, validate_trace,
)
from review_manual_qa_refusal import paired, read_jsonl
from run_extraction_baseline import MODEL_PROJECT, sha256, write_json
from run_manual_qa_baseline import read_frozen_inputs


PANELS = ("replay", "fresh")
CONDITIONS = ("control", "hybrid")
TRACE_FIELDS = ("raw_reply", "prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id", "sent_ids")
FOCUS = ("g11", "b04", "b05", "b11")


def read_reviews(path, conditions):
    output = {}
    rows = json.loads(path.read_bytes())
    if type(rows) is not list:
        raise ValueError("Expected an adjudication list")
    for row in rows:
        if type(row) is not dict or row.keys() != REVIEW_FIELDS:
            raise ValueError("Unexpected adjudication fields")
        key = row["case_id"], row["condition"]
        if (
            type(key[0]) is not str or not key[0] or key[1] not in conditions or key in output
            or type(row["reason"]) is not str or len(row["reason"]) > 64 or not REASON.fullmatch(row["reason"])
            or any(type(row[k]) is not bool for k in ("answer_correct", "citations_support"))
        ):
            raise ValueError("Invalid or duplicate adjudication")
        output[key] = row
    return output


def read_experiment(args):
    base, _, passages, _ = read_frozen_inputs(
        args.base_protocol, args.base_cases, args.passages, MODEL_PROJECT / "protocol.json",
    )
    protocol = json.loads(args.protocol.read_bytes())
    orig_path = args.binding_protocol.with_name("run-receipt.json")
    old_summary_path = args.binding_protocol.with_name("summary.json")
    old_scores_path = args.binding_protocol.with_name("scores.jsonl")
    old_review = args.binding_protocol.with_name("review.json")
    digests = {
        "binding_protocol_sha256": sha256(args.binding_protocol),
        "binding_run_receipt_sha256": sha256(orig_path),
        "fresh_cases_sha256": sha256(args.cases),
        "passages_sha256": sha256(args.passages),
        "lookup_table_sha256": sha256(args.table),
        "regression_cases_sha256": sha256(args.regression),
        "targeted_cases_sha256": sha256(args.targeted),
        "binding_scores_sha256": sha256(old_scores_path),
    }
    if any(protocol.get(key) != value for key, value in digests.items()):
        raise ValueError("Input fingerprints differ from the frozen study")
    old_run = args.previous_run / "run-receipt.json"
    old_raw = args.previous_run / "outputs-local.jsonl"
    old_summary = json.loads(old_summary_path.read_bytes())
    original_receipt = json.loads(orig_path.read_bytes())
    if (
        sha256(old_run) != digests["binding_run_receipt_sha256"]
        or original_receipt["experiment_sha256"] != digests["binding_protocol_sha256"]
        or original_receipt["raw_outputs_sha256"] != sha256(old_raw)
        or old_summary["scores_sha256"] != digests["binding_scores_sha256"]
        or old_summary["manual_review_sha256"] != sha256(old_review)
        or old_summary["run_receipt_sha256"] != digests["binding_run_receipt_sha256"]
    ):
        raise ValueError("Archived control rows or prior judgments disagree")

    live_path = args.run / "run-receipt.json"
    live_raw = args.run / "outputs-local.jsonl"
    live = json.loads(live_path.read_bytes())
    if (
        any(live.get(key) != digests[key] for key in (
            "binding_protocol_sha256", "binding_run_receipt_sha256", "fresh_cases_sha256", "passages_sha256",
            "lookup_table_sha256",
        ))
        or live["experiment_sha256"] != sha256(args.protocol) or live["raw_outputs_sha256"] != sha256(live_raw)
        or live["padded_width"] != protocol["padded_width"]
        or live["code_sha256"]["run_manual_help_card_control.py"] != sha256(
            Path(__file__).with_name("run_manual_help_card_control.py"),
        )
    ):
        raise ValueError("Fresh control receipt or reply fingerprint differs")
    fresh = json.loads(args.cases.read_bytes())
    panels = {
        "replay": json.loads(args.regression.read_bytes())["cases"] + json.loads(args.targeted.read_bytes())["cases"],
        "fresh": fresh["cases"],
    }
    if protocol["panels"] != {p: len(cases) for p, cases in panels.items()}:
        raise ValueError("Study panel sizes differ")
    validate_references(panels["replay"] + panels["fresh"], passages)
    if set(fresh["expected_routes"]) != {c["id"] for c in panels["fresh"]}:
        raise ValueError("Fresh expected routes must cover every held-out case")
    expected_routes = {**protocol["replay_expected_routes"], **fresh["expected_routes"]}
    if set(expected_routes) != {c["id"] for cases in panels.values() for c in cases}:
        raise ValueError("Route protocol must cover every case")
    archived_rows = [r for r in read_jsonl(old_raw) if r["condition"] == "binding"]
    fresh_rows = read_jsonl(live_raw)
    if any((r["panel"], r["condition"]) != ("fresh", "control") for r in fresh_rows):
        raise ValueError("Unexpected condition in the fresh control file")
    for name, rs in (("replay", archived_rows), ("fresh", fresh_rows)):
        if [r["case_id"] for r in rs] != [c["id"] for c in panels[name]]:
            raise ValueError("Unexpected order or case coverage")
        for row, case in zip(rs, panels[name], strict=True):
            validate_trace({**row, "condition": "retrieval"}, case, passages, base)
    prior_scores = {r["case_id"]: r for r in read_jsonl(old_scores_path) if r["condition"] == "binding"}
    prior_reviews = read_reviews(old_review, {"direct", "concise", "binding"})
    return (
        protocol, digests, panels, expected_routes, {"replay": archived_rows, "fresh": fresh_rows},
        prior_scores, prior_reviews,
    )


def compare_response(case, original, resolver):
    initial = {**original, "condition": "control"}
    started = time.perf_counter_ns()
    decision = resolver.resolve(case, original["sent_ids"])
    lookup_ns = time.perf_counter_ns() - started
    hybrid = {**original, "condition": "hybrid"}
    if decision["route"] == "passthrough":
        if decision["reply"] is not None or any(initial[k] != hybrid[k] for k in TRACE_FIELDS):
            raise ValueError("Passthrough must preserve the model response")
    else:
        # score_row expects a complete generation. Mark the completed local object
        # for that rubric, then report its actual return mechanism to the archive.
        hybrid.update({
            "raw_reply": json.dumps(decision["reply"], ensure_ascii=False, separators=(",", ":")),
            "stop_reason": "eos", "prompt_tokens": None, "reply_tokens": None, "finish_token_id": None,
        })
    return initial, hybrid, decision, lookup_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-protocol", "base-cases", "binding-protocol", "regression", "targeted", "cases", "passages",
                "table", "protocol", "run", "previous-run", "review", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    protocol, digests, panels, expected, controls, prior_scores, prior_reviews = read_experiment(args)
    resolver = HelpCardLookup(args.table, args.passages)
    reviews = read_reviews(args.review, set(CONDITIONS))
    used = set()
    rows = []
    exact_replay = 0
    for panel in PANELS:
        for case, raw in zip(panels[panel], controls[panel], strict=True):
            case_id = case["id"]
            control, hybrid, decision, elapsed = compare_response(case, raw, resolver)
            diverted = decision["route"] != "passthrough"
            cell_reviews = {}
            parsed, _ = parse_response(control["raw_reply"], control["stop_reason"])
            if parsed and parsed["status"] == "answer":
                old_key = case_id, "binding"
                control_key = case_id, "control"
                cell_reviews[control_key] = prior_reviews[old_key] if panel == "replay" else reviews[control_key]
                if panel == "fresh":
                    used.add(control_key)
                if not diverted:
                    cell_reviews[case_id, "hybrid"] = cell_reviews[control_key]
            parsed, _ = parse_response(hybrid["raw_reply"], hybrid["stop_reason"])
            if parsed and parsed["status"] == "answer" and diverted:
                hybrid_key = case_id, "hybrid"
                cell_reviews[hybrid_key] = reviews[hybrid_key]
                used.add(hybrid_key)
            a = score_row(control, case, cell_reviews, set())
            b = score_row(hybrid, case, cell_reviews, set())
            if panel == "replay":
                prev = {k: v for k, v in prior_scores[case_id].items() if k != "panel"}
                exact_replay += prev == {**a, "condition": "binding"}
            if diverted:
                b["stop_reason"] = "returned"
            rows.append({
                "case_id": case_id, "panel": panel, "expected_route": expected[case_id],
                "route": decision["route"], "route_reason": decision["reason"], "option": decision["option"],
                "category": decision["category"], "lookup_ns": elapsed,
                "fallback_response_unchanged": not diverted and all(control[k] == hybrid[k] for k in TRACE_FIELDS),
                "control": a, "hybrid": b,
            })
    if set(reviews) != used:
        raise ValueError("New adjudications must exactly cover fresh control and routed answer replies")
    if exact_replay != len(panels["replay"]):
        raise ValueError("Historical control judgments did not reproduce")

    summary, pairs = {}, {}
    for panel in PANELS:
        selected = [row for row in rows if row["panel"] == panel]
        a, b = ([row[k] for row in selected] for k in CONDITIONS)
        summary[panel] = {key: summarize(values) for key, values in zip(CONDITIONS, (a, b), strict=True)}
        pairs[panel] = paired(a, b)
    focus = {r["case_id"]: {
        name: {k: r[name][k] for k in ("actual_status", "success", "failure_reason", "cited_sent_ids")}
        for name in CONDITIONS
    } for r in rows if r["case_id"] in FOCUS}
    routed = [row for row in rows if row["route"] != "passthrough"]
    fallback = [row for row in rows if row["route"] == "passthrough"]
    checks = {
        "frozen_routes_match": all(r["route"] == r["expected_route"] for r in rows),
        "all_routed_cases_succeed": bool(routed) and all(r["hybrid"]["success"] for r in routed),
        "all_focus_cases_repaired": all(focus[case]["hybrid"]["success"] for case in FOCUS),
        "passthrough_bytes_unchanged": bool(fallback) and all(r["fallback_response_unchanged"] for r in fallback),
        "no_control_success_lost": not any(p["regressed"] for p in pairs.values()),
        "all_replies_strict": all(r["hybrid"]["format_ok"] for r in rows),
        "no_invalid_citations": all(
            r["hybrid"]["citations_valid"] is True for r in rows if r["hybrid"]["actual_status"] == "answer"
        ),
    }
    if list(checks) != protocol["checks"]:
        raise ValueError("Computed checks differ from the frozen gate names")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = args.output / "scores.jsonl"
    with evidence.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {
        **digests, "experiment_sha256": sha256(args.protocol), "fresh_receipt_sha256": sha256(args.run / "run-receipt.json"),
        "scorer_sha256": sha256(Path(__file__)),
        "resolver_sha256": sha256(Path(__file__).with_name("manual_help_card_lookup.py")),
        "scores_sha256": sha256(evidence), "manual_review_sha256": sha256(args.review),
        "manual_review_count": len(used), "exact_historical_score_readbacks": exact_replay,
        "panel_metrics": summary, "paired_vs_control": pairs, "focus": focus,
        "routes": {p: dict(Counter(r["route"] for r in rows if r["panel"] == p)) for p in PANELS},
        "route_reasons": dict(Counter(r["route_reason"] for r in rows)),
        "lookup_cpu_ns_total": sum(r["lookup_ns"] for r in rows), "checks": checks, "passed": all(checks.values()),
    }
    write_json(args.output / "summary.json", result)
    print(json.dumps({"checks": checks, "passed": result["passed"], "routes": result["routes"]}), flush=True)


if __name__ == "__main__":
    main()
