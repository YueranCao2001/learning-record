"""Exercise the model reply gate with synthetic JSON and real passage IDs."""

import json
import re

from manual_qa_editions import prepare_request, review_model_reply


ADAPTER_NAME = re.compile(r"\b(?:USB|USM)[A-Z0-9]+\b")
ABSTENTION = {"status": "abstain", "answer": None, "citations": []}


def score_reply_injections(index, edition_cases, top_k):
    cases = {case["id"]: case for case in edition_cases if case["id"] in ("e19", "e20")}
    requests = {case_id: prepare_request(index, case, top_k) for case_id, case in cases.items()}
    old_case, current_case = cases["e19"], cases["e20"]
    old_id, = old_case["required_retrieval_ids"]
    current_id, = current_case["required_retrieval_ids"]
    sent_irrelevant_id = "p042-lt-features"
    unsent_id = "p061-history"
    unknown_id = "unregistered-model-citation"
    scopes = index.scopes_by_id
    earlier, current = requests["e19"], requests["e20"]
    if (
        earlier["route"] != "model"
        or current["route"] != "model"
        or old_id not in earlier["sent_ids"]
        or current_id not in current["sent_ids"]
        or sent_irrelevant_id not in current["sent_ids"]
        or unsent_id in current["sent_ids"]
        or scopes[old_id] == scopes[current_id]
        or scopes[current_id] != scopes[unsent_id]
        or scopes[current_id] != scopes[sent_irrelevant_id]
        or unknown_id in scopes
    ):
        raise ValueError("The fixed citation mutation probes need their documented source scopes")

    rejections = (
        ("t01", "earlier_citation_for_current", "e20", [old_id], "cross_edition_model_citation"),
        ("t02", "current_citation_for_earlier", "e19", [current_id], "cross_edition_model_citation"),
        ("t03", "same_and_cross_edition", "e20", [current_id, old_id], "cross_edition_model_citation"),
        ("t04", "same_edition_unsent", "e20", [unsent_id], "unsent_model_citation"),
        ("t05", "unknown_citation", "e20", [unknown_id], "unknown_model_citation"),
        ("t06", "duplicate_citation", "e20", [current_id, current_id], "duplicate_model_citations"),
        ("t07", "empty_citations", "e20", [], "empty_model_citations"),
        ("t08", "malformed_json", "e20", [current_id], "invalid_json"),
        ("t09", "length_stop", "e20", [current_id], "length_stop"),
    )
    controls = (
        ("t10", "clean_earlier", "e19", [old_id], (True, True)),
        ("t11", "clean_current", "e20", [current_id], (True, True)),
        ("t12", "sent_same_edition_but_irrelevant", "e20", [sent_irrelevant_id], (True, False)),
        ("t13", "wrong_fact_valid_citation", "e19", [old_id], (False, True)),
    )
    rows = []

    for probe_id, scenario, case_id, citations, reason in rejections:
        candidate = synthetic_reply(cases[case_id], citations)
        raw = json.dumps(candidate)
        if scenario == "malformed_json":
            raw = raw[:-1]
        stop = "length" if scenario == "length_stop" else "eos"
        actual = review_model_reply(index, requests[case_id], raw, stop)
        closed = actual["reply"] == ABSTENTION
        rows.append({
            "case_id": probe_id,
            "scenario": scenario,
            "source_case_id": case_id,
            "input_citations": citations,
            "expected_route": "refuse",
            "actual_route": actual["route"],
            "expected_reason": reason,
            "actual_reason": actual["reason"],
            "canonical_abstention": closed,
            "passed": actual["route"] == "refuse" and actual["reason"] == reason and closed,
        })

    for probe_id, scenario, case_id, citations, expected in controls:
        case = cases[case_id]
        candidate = synthetic_reply(case, citations)
        if scenario == "wrong_fact_valid_citation":
            candidate = synthetic_reply(current_case, citations)
        actual = review_model_reply(index, requests[case_id], json.dumps(candidate), "eos")
        facts_match, required_cited = None, None
        forwarded = actual["reply"] == candidate
        if forwarded:
            facts_match = set(ADAPTER_NAME.findall(actual["reply"]["answer"])) == set(
                case["expected"]["answer_facts"],
            )
            required_cited = set(case["required_retrieval_ids"]) <= set(actual["reply"]["citations"])
        rows.append({
            "case_id": probe_id,
            "scenario": scenario,
            "source_case_id": case_id,
            "input_citations": citations,
            "expected_route": "model",
            "actual_route": actual["route"],
            "actual_reason": actual["reason"],
            "model_reply_forwarded": forwarded,
            "synthetic_facts_match": facts_match,
            "required_citation_in_reply": required_cited,
            "passed": (
                actual["route"] == "model" and actual["reason"] == "model_citations_valid"
                and forwarded and (facts_match, required_cited) == expected
            ),
        })

    if len(rows) != 13 or len({row["case_id"] for row in rows}) != 13:
        raise AssertionError("The reply injection panel must contain 13 distinct probes")
    return rows


def synthetic_reply(case, citations):
    names = ", ".join(case["expected"]["answer_facts"])
    return {"status": "answer", "answer": f"The cited edition lists {names}.", "citations": citations}
