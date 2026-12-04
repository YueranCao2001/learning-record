"""Recheck help-card edition scope and replay the archived adapter decisions on CPU."""

import argparse
import json
import re
from pathlib import Path

from manual_help_card_editions import EditionHelpCardLookup
from manual_help_card_lookup import HelpCardLookup
from run_extraction_baseline import PROJECT, sha256, write_json
from run_manual_qa_baseline import retrieve


ARCHIVE = Path("results/2026-12-04")
ARCHIVE_PANELS = (
    (ARCHIVE / "manual-refusal-composition/targeted-cases.json", "g", 16),
    (ARCHIVE / "manual-qa-binding/binding-cases.json", "b", 12),
    (ARCHIVE / "manual-help-card/lookup-cases.json", "h", 16),
)
ARCHIVE_SCORES = ARCHIVE / "manual-help-card/scores.jsonl"
CASE_COMPARISON_FIELDS = ("route", "option", "category", "citations")
ADAPTER = re.compile(r"\b(?:USB11A|USM21A)\b")
CABLE_SET = re.compile(r"\bcable set C\b", re.IGNORECASE)
INTERFACE = re.compile(r"\binterface adapters?\b", re.IGNORECASE)


def read_json(path):
    return json.loads(path.read_bytes())


def case_ids(prefix, count):
    return [f"{prefix}{number:02d}" for number in range(1, count + 1)]


def read_frozen_inputs(args):
    protocol = read_json(args.protocol)
    inputs = {
        "index_sha256": args.index,
        "archive_table_sha256": args.archive_table,
        "archive_passages_sha256": args.archive_passages,
        "older_passages_sha256": args.older_passages,
        "cases_sha256": args.cases,
    }
    for key, path in inputs.items():
        if protocol.get(key) != sha256(path):
            raise ValueError(f"Input differs from frozen protocol ({key})")
    archive_paths = [path for path, _, _ in ARCHIVE_PANELS] + [ARCHIVE_SCORES]
    archive_digests = {path.as_posix(): sha256(PROJECT / path) for path in archive_paths}
    if protocol.get("archive_sha256") != archive_digests:
        raise ValueError("Archived cases or scores differ from the frozen protocol")
    if type(protocol.get("top_k")) is not int or protocol["top_k"] != 3:
        raise ValueError("The edition experiment and archive replay require top-k of three")

    fixture = read_json(args.cases)
    if [case["id"] for case in fixture["cases"]] != case_ids("e", 20):
        raise ValueError("Expected the 20 edition fixture IDs in order")
    case_rows = []
    for relative_path, prefix, count in ARCHIVE_PANELS:
        rows = read_json(PROJECT / relative_path)["cases"]
        if [row["id"] for row in rows] != case_ids(prefix, count):
            raise ValueError(f"Unexpected case IDs in archive panel {prefix}")
        case_rows.extend(rows)
    score_rows = [
        json.loads(line)
        for line in (PROJECT / ARCHIVE_SCORES).read_text(encoding="utf-8").splitlines()
    ]
    if [row["case_id"] for row in score_rows] != [case["id"] for case in case_rows]:
        raise ValueError("Archived scores must align with all frozen case IDs")
    return protocol, fixture, zip(case_rows, score_rows, strict=True)


def passage_ids(selected):
    return [passage["id"] for passage in selected]


def scope(case):
    return case["model"], case["edition"]


def adapter_facts(passage):
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(passage["text"].split()))
    return sorted({
        name
        for sentence in sentences
        if CABLE_SET.search(sentence) and INTERFACE.search(sentence)
        for name in ADAPTER.findall(sentence)
    })


def score_cases(cases, index, top_k):
    passages = {passage["id"]: passage for passage in index.passages}
    # A separate copy makes the baseline rank the same questions over both editions.
    unscoped = [{**passage, "model": None, "edition": None} for passage in index.passages]
    results = []
    for case in cases:
        mode = case["context_mode"]
        if mode == "retrieved" and case["context_ids"] is None:
            _, selected = index.retrieve(case, top_k)
            sent_ids = passage_ids(selected)
        elif mode == "manual" and isinstance(case["context_ids"], list):
            sent_ids = case["context_ids"]
        else:
            raise ValueError(f"Invalid context specification for {case['id']}")

        decision = index.resolve(case, sent_ids)
        citations = (decision["reply"] or {}).get("citations", [])
        actual = {key: decision[key] for key in ("route", "option", "category")}
        actual["citations"] = citations
        expected = {key: case["expected"][key] for key in CASE_COMPARISON_FIELDS}
        off_scope = [
            citation for citation in citations
            if index.scopes_by_id.get(citation) != scope(case)
        ]
        result = {
            "case_id": case["id"],
            "panel": "edition",
            "scenario": case["scenario"],
            "model": case["model"],
            "edition": case["edition"],
            "context_mode": mode,
            "sent_ids": sent_ids,
            "expected": expected,
            "actual": actual,
            "route_reason": decision["reason"],
            "off_scope_citations": off_scope,
            "citations_are_sent": set(citations) <= set(sent_ids),
            "exact_match": actual == expected,
        }

        if mode == "retrieved" and case["scenario"] in ("lookup", "passthrough"):
            _, selected = retrieve({**case, "model": None, "edition": None}, unscoped, top_k)
            unscoped_ids = passage_ids(selected)
            result["unscoped"] = {
                "sent_ids": unscoped_ids,
                "other_edition_sent": any(
                    index.scopes_by_id[identifier] != scope(case) for identifier in unscoped_ids
                ),
            }

        if case["scenario"] == "passthrough":
            required = case["required_retrieval_ids"]
            if len(required) != 1:
                raise ValueError(f"Expected one named source passage for {case['id']}")
            source = passages.get(required[0])
            source_verified = (
                mode == "retrieved"
                and source is not None
                and source["id"] in sent_ids
                and scope(source) == scope(case)
            )
            found = adapter_facts(source) if source_verified else []
            expected_facts = sorted(case["expected"]["answer_facts"])
            result["named_evidence"] = {
                "required_retrieval_ids": required,
                "retrieved_in_scope": source_verified,
                "expected_facts": expected_facts,
                "found_facts": found,
                "verified": source_verified and bool(found) and found == expected_facts,
            }
        results.append(result)
    return results


def replay_archive(archive, index, original, top_k):
    results = []
    for case, previous in archive:
        archived_ids = previous["control"]["sent_ids"]
        _, selected = index.retrieve(case, top_k)
        sent_ids = passage_ids(selected)
        old = original.resolve(case, archived_ids)
        new = index.resolve(case, sent_ids)
        old_route = (old["route"], old["reason"], old["option"], old["category"])
        archived_route = tuple(previous[key] for key in ("route", "route_reason", "option", "category"))
        new_route = (new["route"], new["reason"], new["option"], new["category"])
        same_reply = old["reply"] == new["reply"]
        same_sent_ids = sent_ids == archived_ids
        same_route = new_route == old_route == archived_route
        results.append({
            "case_id": case["id"],
            "panel": "archive",
            "sent_ids": sent_ids,
            "archived_sent_ids": archived_ids,
            "route": new["route"],
            "route_reason": new["reason"],
            "option": new["option"],
            "category": new["category"],
            "citations": (new["reply"] or {}).get("citations", []),
            "sent_ids_unchanged": same_sent_ids,
            "route_unchanged": same_route,
            "adapter_reply_unchanged": same_reply,
            "unchanged": same_sent_ids and same_route and same_reply,
        })
    return results


def score_pairs(pairs, cases, results):
    cases_by_id = {case["id"]: case for case in cases}
    results_by_id = {row["case_id"]: row for row in results}
    comparisons = []
    for left_id, right_id in pairs:
        left_case, right_case = cases_by_id[left_id], cases_by_id[right_id]
        left, right = results_by_id[left_id], results_by_id[right_id]
        left_ids, right_ids = left["actual"]["citations"], right["actual"]["citations"]
        distinct_attribution = (
            left_case["question"] == right_case["question"]
            and left_case["model"] == right_case["model"]
            and left_case["edition"] != right_case["edition"]
            and left["actual"]["route"] == right["actual"]["route"] == "lookup"
            and left["exact_match"] and right["exact_match"]
            and bool(left_ids) and bool(right_ids) and set(left_ids).isdisjoint(right_ids)
        )
        comparisons.append({
            "case_ids": [left_id, right_id],
            "citations": [left_ids, right_ids],
            "distinct_attribution": distinct_attribution,
        })
    return comparisons


def summarize(rows, archive_rows, pairs, index):
    injected = [row for row in rows if row["context_mode"] == "manual"]
    comparator = [row["unscoped"] for row in rows if "unscoped" in row]
    named = [row["named_evidence"] for row in rows if "named_evidence" in row]
    edition_exact = sum(row["exact_match"] for row in rows)
    archive_unchanged = sum(row["unchanged"] for row in archive_rows)
    injected_refusals = sum(row["actual"]["route"] == "refuse" for row in injected)
    off_scope_citations = sum(len(row["off_scope_citations"]) for row in rows)
    pair_matches = sum(pair["distinct_attribution"] for pair in pairs)
    named_matches = sum(row["verified"] for row in named)
    gates = {
        "edition_cases_exact": edition_exact == len(rows) == 20,
        "archive_decisions_unchanged": archive_unchanged == len(archive_rows) == 44,
        "injected_contexts_refused": injected_refusals == len(injected) == 5,
        "citations_stay_in_scope_and_context": (
            off_scope_citations == 0 and all(row["citations_are_sent"] for row in rows)
        ),
        "edition_pairs_cite_distinct_expected_sources": pair_matches == len(pairs) == 3,
        "passthrough_adapter_facts_verified": named_matches == len(named) == 2,
    }
    return {
        "schema_version": 1,
        "gates": gates,
        "passed": all(gates.values()),
        "edition": {"cases": len(rows), "exact_match": edition_exact},
        "archive": {"cases": len(archive_rows), "unchanged": archive_unchanged},
        "injected_context": {"cases": len(injected), "refused": injected_refusals},
        "cross_edition_citations": off_scope_citations,
        "edition_pairs": pairs,
        "named_evidence": {"cases": len(named), "verified": named_matches},
        "unscoped_bm25": {
            "corpus_passages": len(index.passages),
            "cases": len(comparator),
            "other_edition_sent": sum(row["other_edition_sent"] for row in comparator),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "archive-table", "archive-passages", "older-passages", "cases", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summary_path = args.output / "summary.json"
    scores_path = args.output / "scores.jsonl"
    if summary_path.exists() or scores_path.exists():
        raise FileExistsError("Use an output directory without an existing edition result")

    protocol, fixture, archive = read_frozen_inputs(args)
    index = EditionHelpCardLookup(args.index, args.archive_table, args.archive_passages, args.older_passages)
    if len(index.passages) != 17:
        raise ValueError("The unscoped comparator requires all 17 frozen passages")
    original = HelpCardLookup(args.archive_table, args.archive_passages)
    cases = fixture["cases"]
    rows = score_cases(cases, index, protocol["top_k"])
    archive_rows = replay_archive(archive, index, original, protocol["top_k"])
    pairs = score_pairs(fixture["edition_pairs"], cases, rows)
    summary = summarize(rows, archive_rows, pairs, index)

    args.output.mkdir(parents=True, exist_ok=True)
    with scores_path.open("x", encoding="utf-8", newline="\n") as output:
        for row in (*rows, *archive_rows):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
