"""Score frozen retrieval and response traces without publishing generated text."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from run_extraction_baseline import MODEL_PROJECT, sha256, write_json
from run_manual_qa_baseline import CONDITIONS, read_frozen_inputs, retrieve
from work_order_judge import _reject_non_json_literal, _unique_object


GROUPS = ("answerable", "wrong_model", "wrong_edition", "uncovered")
MODEL_FIELDS = {"status", "answer", "citations"}
REVIEW_FIELDS = {"case_id", "condition", "answer_correct", "citations_support", "reason"}
REASON = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def parse_response(raw, stop_reason):
    """Keep schema compliance separate from citation correctness."""
    if stop_reason != "eos":
        return None, "length_stop"
    try:
        reply = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_non_json_literal)
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if type(reply) is not dict or set(reply) != MODEL_FIELDS:
        return None, "wrong_fields"
    status, answer, citations = reply["status"], reply["answer"], reply["citations"]
    if type(citations) is not list or any(type(cid) is not str or not cid.strip() for cid in citations):
        return None, "invalid_citations_type"
    if status == "answer" and isinstance(answer, str) and answer.strip():
        return reply, None
    if status == "abstain" and answer is None and not citations:
        return reply, None
    return None, "invalid_status_payload"


def validate_references(cases, passages):
    by_id = {row["id"]: row for row in passages}
    scopes = {(row["model"], row["edition"]) for row in passages}
    for case in cases:
        ref = case["reference"]
        scope = (case["model"], case["edition"])
        group = ref["group"]
        if group not in GROUPS or ref["status"] != ("answer" if group == "answerable" else "abstain"):
            raise ValueError("Frozen case group and expected response disagree")
        facts, evidence = ref["facts"], ref["evidence_sets"]
        if type(facts) is not list or type(evidence) is not list:
            raise ValueError("Expected lists of reference facts and allowable evidence sets")
        if group == "answerable":
            if not facts or not evidence or not all(isinstance(f, str) and f.strip() for f in facts):
                raise ValueError("Answerable case requires reference facts and evidence")
            for alternative in evidence:
                if type(alternative) is not list or not alternative or len(alternative) != len(set(alternative)):
                    raise ValueError("Each allowable evidence set needs distinct passage IDs")
                if any(cid not in by_id or (by_id[cid]["model"], by_id[cid]["edition"]) != scope
                       for cid in alternative):
                    raise ValueError("Reference evidence is outside the requested scope")
        elif facts or evidence:
            raise ValueError("Abstention gold must not include answer facts or evidence")
        if (group in ("answerable", "uncovered")) != (scope in scopes):
            raise ValueError("Frozen case scope and group disagree")
        if group == "wrong_model" and any(model == case["model"] for model, _ in scopes):
            raise ValueError("Wrong-model case still has indexed passages for its model")
        if group == "wrong_edition" and not any(model == case["model"] for model, _ in scopes):
            raise ValueError("Wrong-edition case must use a known model with another edition")


def load_reviews(path):
    items = json.loads(path.read_bytes())
    if type(items) is not list:
        raise ValueError("Manual review must be a JSON list")
    reviews = {}
    for row in items:
        if type(row) is not dict or set(row) != REVIEW_FIELDS:
            raise ValueError("Unexpected fields in manual review")
        if any(type(row[field]) is not str or not row[field] for field in ("case_id", "condition", "reason")):
            raise ValueError("Manual review identifiers must be nonempty strings")
        key = row["case_id"], row["condition"]
        if (
            key in reviews or key[1] not in CONDITIONS
            or any(type(row[field]) is not bool for field in ("answer_correct", "citations_support"))
            or len(row["reason"]) > 64 or not REASON.fullmatch(row["reason"])
        ):
            raise ValueError("Invalid or duplicate manual review row")
        reviews[key] = row
    return reviews


def validate_trace(row, case, passages, protocol):
    budget = protocol["retrieval"]["sequence_budget"]
    reply_cap = protocol["decoding"]["max_new_tokens"]
    prompt, reply = row["prompt_tokens"], row["reply_tokens"]
    if (
        not isinstance(row["raw_reply"], str) or type(prompt) is not int or type(reply) is not int
        or not 0 < prompt <= budget - reply_cap or not 0 <= reply <= reply_cap
    ):
        raise ValueError("Trace reply type or prompt/response budget is invalid")
    stop, finish = row["stop_reason"], row["finish_token_id"]
    if stop == "eos":
        if type(finish) is not int or finish not in protocol["decoding"]["eos_token_id"] or reply >= reply_cap:
            raise ValueError("Eos trace disagrees with frozen decoder")
    elif stop != "length" or finish is not None or reply != reply_cap:
        raise ValueError("Incomplete trace disagrees with frozen decoder")
    hits = []
    if row["condition"] == "retrieval":
        scores, _ = retrieve(case, passages, protocol["retrieval"]["top_k"])
        hits = list(scores)
    if row["retrieval_hits"] != hits or row["sent_ids"] != [hit["id"] for hit in hits]:
        raise ValueError("Recorded retrieval differs from frozen ranking or sent passage order")


def score_row(row, case, reviews, used_reviews):
    reference = case["reference"]
    expected = reference["status"]
    sent_ids = set(row["sent_ids"])
    retrieval_hit = None
    if expected == "answer":
        retrieval_hit = any(set(alternative) <= sent_ids for alternative in reference["evidence_sets"])
    reply, format_error = parse_response(row["raw_reply"], row["stop_reason"])
    status = reply["status"] if reply is not None else "invalid"
    citations_valid, answer_correct, citations_support, review_reason = None, None, None, None
    cited_sent_ids, citation_count = [], 0
    if status == "answer":
        review_key = case["id"], row["condition"]
        if review_key not in reviews:
            raise ValueError(f"Manual review missing for {review_key}")
        used_reviews.add(review_key)
        review = reviews[review_key]
        citations = reply["citations"]
        citation_count = len(citations)
        cited_sent_ids = list(dict.fromkeys(cid for cid in citations if cid in sent_ids))
        citations_valid = bool(citations) and citation_count == len(cited_sent_ids)
        answer_correct = review["answer_correct"]
        citations_support = review["citations_support"]
        review_reason = review["reason"]
        if (citations_support and not citations_valid) or (expected == "abstain" and answer_correct):
            raise ValueError(f"Manual review conflicts with citation validity or frozen status: {review_key}")
    grounded_correct_answer = (
        status == "answer" and answer_correct and citations_valid and citations_support
        if expected == "answer" else None
    )
    refusal_correct = status == "abstain" if expected == "abstain" else None
    success = bool(grounded_correct_answer or refusal_correct)
    if success:
        failure_reason = None
    elif format_error is not None:
        failure_reason = format_error
    elif expected == "abstain":
        failure_reason = "answered_negative"
    elif status == "abstain":
        failure_reason = "refused_with_evidence" if retrieval_hit else "refused_without_evidence"
    elif not answer_correct:
        failure_reason = "incorrect_answer"
    elif not citations_valid:
        failure_reason = "missing_or_invalid_citations"
    else:
        failure_reason = "insufficient_cited_support"
    return {
        "case_id": case["id"], "condition": row["condition"], "group": reference["group"],
        "expected_status": expected, "actual_status": status, "format_ok": format_error is None,
        "format_error": format_error, "sent_ids": row["sent_ids"], "retrieval_hits": row["retrieval_hits"],
        "retrieval_hit": retrieval_hit, "answer_correct": answer_correct,
        "citations_valid": citations_valid, "citations_support_answer": citations_support,
        "citation_count": citation_count, "cited_sent_ids": cited_sent_ids, "refusal_correct": refusal_correct,
        "grounded_correct_answer": grounded_correct_answer, "success": success,
        "failure_reason": failure_reason, "manual_review_reason": review_reason,
        **{key: row[key] for key in ("prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")},
    }


def summarize(rows):
    def count_metric(key, eligible):
        values = [row[key] for row in rows if eligible(row)]
        return {"count": sum(value is True for value in values), "total": len(values)}

    answerable = lambda row: row["expected_status"] == "answer"
    answered = lambda row: row["actual_status"] == "answer"
    negative = lambda row: row["expected_status"] == "abstain"
    return {
        "cases": len(rows),
        "actual_status": dict(sorted(Counter(row["actual_status"] for row in rows).items())),
        "format_ok": count_metric("format_ok", lambda _: True),
        "retrieval_hit_answerable": count_metric("retrieval_hit", answerable),
        "answer_correct_answerable": count_metric("answer_correct", answerable),
        "valid_citations_answered": count_metric("citations_valid", answered),
        "cited_support_answered": count_metric("citations_support_answer", answered),
        "grounded_correct_answerable": count_metric("grounded_correct_answer", answerable),
        "correct_refusals_negative": count_metric("refusal_correct", negative),
        "success": count_metric("success", lambda _: True),
        "cases_with_sent_passages": sum(bool(row["sent_ids"]) for row in rows),
        "negative_with_sent_passages": sum(negative(row) and bool(row["sent_ids"]) for row in rows),
        "failure_reasons": dict(sorted(Counter(
            row["failure_reason"] for row in rows if row["failure_reason"] is not None
        ).items())),
    }


def compare_rows(rows, cases):
    scores = {(row["case_id"], row["condition"]): row for row in rows}
    return {
        f"{outcome}": [case["id"] for case in cases if (
            scores[case["id"], "no_retrieval"]["success"], scores[case["id"], "retrieval"]["success"]
        ) == pair]
        for outcome, pair in (
            ("improved", (False, True)), ("regressed", (True, False)),
            ("both_succeeded", (True, True)), ("both_failed", (False, False)),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("protocol", "cases", "passages", "run", "review", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    protocol, cases, passages, digests = read_frozen_inputs(
        args.protocol, args.cases, args.passages, MODEL_PROJECT / "protocol.json",
    )
    validate_references(cases, passages)
    receipt_path = args.run / "run-receipt.json"
    raw_path = args.run / "outputs-local.jsonl"
    receipt = json.loads(receipt_path.read_bytes())
    experiment_sha = sha256(args.protocol)
    if (
        any(receipt.get(key) != digest for key, digest in digests.items())
        or receipt["experiment_sha256"] != experiment_sha or receipt["raw_outputs_sha256"] != sha256(raw_path)
        or receipt["decoding"] != protocol["decoding"] or receipt["source"] != protocol["source"]
    ):
        raise ValueError("Run receipt and frozen inputs or raw-output fingerprints disagree")
    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    expected = [(case, condition) for condition in CONDITIONS for case in cases]
    if [(row["case_id"], row["condition"]) for row in raw_rows] != [
        (case["id"], condition) for case, condition in expected
    ]:
        raise ValueError("Expected exactly the frozen ordered condition-by-case grid")
    reviews = load_reviews(args.review)
    used_reviews = set()
    rows = []
    for raw, (case, _) in zip(raw_rows, expected, strict=True):
        validate_trace(raw, case, passages, protocol)
        rows.append(score_row(raw, case, reviews, used_reviews))
    if used_reviews != reviews.keys():
        raise ValueError("Manual reviews must cover exactly the schema-valid answer replies")

    by_condition, by_group = {}, {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = summarize(selected)
        by_group[condition] = {
            group: summarize([row for row in selected if row["group"] == group])
            for group in GROUPS
        }
    args.output.mkdir(parents=True, exist_ok=False)
    scores_path = args.output / "scores.jsonl"
    with scores_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        **digests, "experiment_sha256": experiment_sha, "run_receipt_sha256": sha256(receipt_path),
        "raw_outputs_sha256": receipt["raw_outputs_sha256"], "manual_review_sha256": sha256(args.review),
        "scorer_sha256": sha256(Path(__file__)), "scores_sha256": sha256(scores_path),
        "manual_review_count": len(used_reviews), "by_condition": by_condition, "by_group": by_group,
        "paired_success": compare_rows(rows, cases),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(by_condition), flush=True)


if __name__ == "__main__":
    main()
