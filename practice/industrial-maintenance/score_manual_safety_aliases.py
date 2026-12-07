"""Adjudicate the role-name form of two archived answers against their cited rows."""

import argparse
import json
import re
from pathlib import Path

from prepare_manual_service_extension import load_service_extension
from review_manual_qa_baseline import parse_response
from run_extraction_baseline import sha256
from run_manual_qa_edition_runtime import read_json
from run_manual_qa_multibatch_sources import short_literal


ROLE_ROW = re.compile(
    r"^Specialist for (?P<heading_start>[a-z]+)- +Any electrotechnical work "
    r"(?:may only be performed|may be performed only) by "
    r"(?P<personnel>electrically skilled persons) with a\n"
    r"(?P<heading_end>[a-z]+ work) +suitable education\.",
)


def source_forms(text):
    """Read the heading across the two PDF lines and the role defined alongside it."""
    row = ROLE_ROW.match(text)
    if row is None:
        raise ValueError("The cited qualification row does not contain both role-name forms")
    return {
        "table_heading": f"Specialist for {row['heading_start']}{row['heading_end']}",
        "defined_personnel": row["personnel"],
    }


def archived_rows(path, field, case_ids):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        case_id = row[field]
        if case_id in case_ids:
            if case_id in rows:
                raise ValueError(f"Duplicate archived row for {case_id}")
            rows[case_id] = row
    if rows.keys() != case_ids:
        raise ValueError("The archived role-name rows are incomplete")
    return rows


def score_archived_role_aliases(aliases_path, *, cases_path, scores_path, outputs_path, passages_path):
    """Return frozen literal outcomes and separate source-backed alias decisions."""
    aliases = read_json(aliases_path)
    sources_path = cases_path.with_name("sources.json")
    receipt_path = cases_path.with_name("run-receipt.json")
    case_sources = aliases["cases"]
    case_ids = set(case_sources)
    if aliases["schema_version"] != 1 or case_ids != {"j03", "j04"}:
        raise ValueError("This adjudication is defined for the two archived role-name cases")
    for name, path in (("cases", cases_path), ("sources", sources_path), ("receipt", receipt_path)):
        if sha256(path) != aliases["archive_sha256"][name]:
            raise ValueError(f"The archived {name} fingerprint differs")
    receipt = read_json(receipt_path)
    for name, path, expected in (
        ("scores", scores_path, receipt["scores_sha256"]),
        ("outputs", outputs_path, receipt["raw_outputs_sha256"]["chapter"]),
        ("passages", passages_path, receipt["chapter_passages_sha256"]),
    ):
        if sha256(path) != expected:
            raise ValueError(f"The archived {name} fingerprint differs")

    cases = {row["id"]: row for row in read_json(cases_path)["cases"]}
    scores = archived_rows(scores_path, "case_id", case_ids)
    outputs = archived_rows(outputs_path, "sample_id", case_ids)
    passages = {row["id"]: row for row in load_service_extension(passages_path, read_json(sources_path))}

    rows = []
    for case_id, source_id in sorted(case_sources.items()):
        case, score, output = cases[case_id], scores[case_id], outputs[case_id]
        source = passages[source_id]
        expected = case["expected"]
        if (
            case["panel"] != "point" or expected["answer_kind"] != "literal"
            or expected["status"] != "answer" or expected["citations"] != [source_id]
            or (case["model"], case["edition"]) != (source["model"], source["edition"])
            or score["edition"] != case["edition"]
        ):
            raise ValueError(f"The role-name scope or reference differs for {case_id}")

        forms = source_forms(source["text"])
        if forms != aliases["source_forms"]:
            raise ValueError(f"The approved role-name forms differ from the cited row for {case_id}")
        reply, error = parse_response(output["raw_reply"], output["stop_reason"])
        if error or reply["status"] != "answer":
            raise ValueError(f"The archived role-name output is not a valid answer for {case_id}")
        answer = short_literal(reply["answer"])
        literal = answer in {short_literal(value) for value in expected["answer_options"]}
        citation_valid = (
            reply["citations"] == score["citations"] == score["expected_citations"] == [source_id]
            and source_id in score["sent_ids"] and score["citations_in_context"]
            and score["related_evidence_delivered"] and score["reference_citations_matched"]
            and score["prepared_route"] == score["final_route"] == "model" and score["model_called"]
            and score["status"] == score["expected_status"] == "answer"
            and score["stop_reason"] == output["stop_reason"]
        )
        if literal != score["facts_match"] or (citation_valid and literal) != score["passed"]:
            raise ValueError(f"The archived literal outcome does not reproduce for {case_id}")
        matched_form = next((kind for kind, form in forms.items() if short_literal(form) == answer), None)
        rows.append({
            "case_id": case_id, "edition": case["edition"], "source_id": source_id,
            "frozen_literal_passed": score["passed"], "citation_valid": citation_valid,
            "matched_role_form": matched_form, "source_backed_role_passed": citation_valid and matched_form is not None,
        })
    return {
        "cases": rows,
        "frozen_literal_passes": sum(row["frozen_literal_passed"] for row in rows),
        "source_backed_role_passes": sum(row["source_backed_role_passed"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aliases", "cases", "scores", "outputs", "passages"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = score_archived_role_aliases(
        args.aliases, cases_path=args.cases, scores_path=args.scores,
        outputs_path=args.outputs, passages_path=args.passages,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
