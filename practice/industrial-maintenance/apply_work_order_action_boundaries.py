"""Refine completed-action clauses using only the original work order and recorded proposals."""

import argparse
import json
from pathlib import Path
import re

from work_order_judge import validate_reply
from work_order_release_runtime import (
    ACTION_SUBJECT, ACTION_TAIL, CLAUSE, PAST, canonical, parsed_or_none, sha256, supported_action,
)


BREAK = re.compile(r"\s+[-–—/]\s+|,\s*(?=(?:and\s+)?(?:topped\s+up|checked|rechecked|replaced|repaired|filled|refitted|applied|installed)\b)", re.I)
END = re.compile(r"\s+rechecked\b|\s*@\s*\d+(?:[.,]\d+)?\s*(?:hours?|hrs?|h)\b", re.I)
INCOMPLETE_PREFIX = re.compile(r"\b(?:not|never|prevent|prohibit|requires?|needs?|scheduled\s+for|request\s+to)\s*(?::)?\s*$", re.I)


def segments(text):
    for clause in CLAUSE.finditer(text):
        start = clause.start()
        previous = ""
        for boundary in BREAK.finditer(text, clause.start(), clause.end()):
            fragment = text[start:boundary.start()]
            if fragment and not INCOMPLETE_PREFIX.search(previous):
                yield start, fragment
            previous = fragment
            start = boundary.end()
        if start < clause.end() and not INCOMPLETE_PREFIX.search(previous):
            yield start, text[start:clause.end()]


def trim(phrase):
    prefix = ACTION_TAIL.split(phrase, maxsplit=1)[0]
    if len(prefix.split()) >= 2:
        phrase = prefix
    return END.split(phrase, maxsplit=1)[0].strip(" ,:\t")


def proposed_action(proposal, fragments):
    if not proposal:
        return None
    for _, fragment in segments(proposal):
        phrase = trim(fragment)
        if not phrase:
            continue
        for start, local in fragments:
            if supported_action(phrase, local):
                return start + local.index(phrase), phrase
    return None


def choose_action(source, asset, *replies):
    fragments = list(segments(source))
    choices = []
    for preference, raw in enumerate(replies):
        parsed = parsed_or_none(raw)
        if parsed is not None and parsed["asset"] == asset:
            found = proposed_action(parsed["historical_action"], fragments)
            if found is not None:
                choices.append((found[0], preference, found[1], "adapter_proposal"))
    for start, text in fragments:
        for verb in PAST.finditer(text):
            if not ACTION_SUBJECT.fullmatch(text[:verb.start()]):
                continue
            phrase = trim(text[verb.start():])
            if 2 <= len(phrase.split()) <= 14 and supported_action(phrase, text):
                choices.append((start + verb.start(), len(replies), phrase, "explicit_clause"))
    if not choices:
        return None, "abstain"
    _, _, action, kind = min(choices)
    return action, kind


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "predictions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs = load_jsonl(args.input)
    predictions = load_jsonl(args.predictions)
    if not inputs or [row["case_id"] for row in inputs] != [row["sample_id"] for row in predictions]:
        parser.error("Runtime inputs and predictions have a different case order")
    rows = []
    for item, prior in zip(inputs, predictions, strict=True):
        if not {"case_id", "asset", "text"} <= item.keys() <= {"case_id", "asset", "text", "panel"}:
            parser.error("The action refinement only accepts model input fields")
        text, asset = item["text"], item["asset"]
        reply = json.loads(prior["raw_reply"])
        reply["historical_action"], chosen = choose_action(text, asset, prior["candidate_raw_reply"], prior["pilot_raw_reply"])
        release = canonical(reply)
        validate_reply(release, asset, text)
        reply["historical_action"], pilot_kind = choose_action(text, asset, prior["pilot_raw_reply"])
        single = canonical(reply)
        validate_reply(single, asset, text)
        rows.append({**prior, "raw_reply": release, "pilot_rules_raw_reply": single,
                     "action_source": chosen, "pilot_rules_action_source": pilot_kind})
    args.output.mkdir(parents=True, exist_ok=False)
    predictions_path = args.output / "predictions.jsonl"
    predictions_path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    receipt = {"input_sha256": sha256(args.input), "previous_predictions_sha256": sha256(args.predictions),
               "action_boundaries_sha256": sha256(Path(__file__)), "predictions_sha256": sha256(predictions_path), "rows": len(rows)}
    (args.output / "run-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
