"""Resolve explicit LT Shell adapter questions from a reviewed complete list."""

import re

from manual_help_card_lookup import SCOPE, decision, digest, refusal


ADAPTER = r"(?:USB|USM)[0-9][A-Z0-9]*"
TARGET_ADAPTER = r"[A-Z]{2,8}[0-9][A-Z0-9]{1,9}"
QUESTION = re.compile(
    rf"Is (?P<target>{TARGET_ADAPTER}) the only interface adapter "
    r"(?:this edition explicitly names in|(?:explicitly )?(?:named|listed) (?:in|for)) "
    r"(?:the )?LT Shell cable set C(?: connection)?(?: paragraph)?(?: in this edition)?"
    r"\?(?: Answer Yes or No only\.)?",
    re.IGNORECASE | re.ASCII,
)
MEMBERSHIP = re.compile(
    rf"Does the LT Shell cable set C connection paragraph of this edition include "
    rf"(?P<target>{TARGET_ADAPTER}) among its named interface adapters"
    r"\?(?: Answer only Yes or No\.)?",
    re.IGNORECASE | re.ASCII,
)
LIST_CLAUSE = re.compile(
    rf"\(cable set C\)\s+and\s+the\s+(?P<items>{ADAPTER}(?:\s+or\s+{ADAPTER})*)\s+interface\s+adapter"
    r"(?:\.|,\s+the inverter can be connected to the software\.)(?=\s|$)"
)
NAME = re.compile(ADAPTER)
SHA256 = re.compile(r"[0-9a-f]{64}")
DOCUMENT_ID = re.compile(r"[0-9]+/EN")
COORDINATES = ("page", "printed_page", "section")


class LtShellUniquenessLookup:
    def __init__(self, spec, *, include_membership=False):
        self.model = spec["model"]
        self.include_membership = include_membership
        editions = spec["editions"]
        if (
            type(spec["schema_version"]) is not int or spec["schema_version"] != 1
            or self.model != SCOPE["model"] or set(editions) != {"01/2018", SCOPE["edition"]}
            or editions[SCOPE["edition"]]["document_id"] != SCOPE["document_id"]
        ):
            raise ValueError("Expected the two reviewed MOVITRAC LTE-B+ editions")

        self.sources = {}
        for edition, source in editions.items():
            passage_id = source["passage_id"]
            document_id = source["document_id"]
            text_sha256 = source["text_sha256"]
            list_sha256 = source["list_sha256"]
            start, end = source["list_start"], source["list_end"]
            names = source["adapter_names"]
            if (
                not isinstance(passage_id, str) or not passage_id.strip()
                or not isinstance(document_id, str) or not DOCUMENT_ID.fullmatch(document_id)
                or not isinstance(text_sha256, str) or not SHA256.fullmatch(text_sha256)
                or not isinstance(list_sha256, str) or not SHA256.fullmatch(list_sha256)
                or type(start) is not int or type(end) is not int or not 0 <= start < end
                or not isinstance(names, list) or not names
                or any(not isinstance(name, str) or not NAME.fullmatch(name) for name in names)
                or len(names) != len(set(names))
                or type(source["page"]) is not int or source["page"] < 1
                or type(source["printed_page"]) is not int or source["printed_page"] < 1
                or not isinstance(source["section"], str) or not source["section"].strip()
            ):
                raise ValueError(f"Invalid reviewed adapter list source for {edition}")
            self.sources[edition] = {
                **{key: source[key] for key in COORDINATES},
                "passage_id": passage_id,
                "document_id": document_id,
                "text_sha256": text_sha256,
                "list_sha256": list_sha256,
                "list_span": (start, end),
                "adapter_names": tuple(names),
            }
        for key in ("passage_id", "document_id"):
            if len({source[key] for source in self.sources.values()}) != len(self.sources):
                raise ValueError(f"Reviewed adapter list sources must have distinct {key} values")

    def resolve(self, case, passages):
        """Return a decision for an applicable question, otherwise return None."""
        question = case.get("question")
        if not isinstance(question, str):
            return None
        prompt = " ".join(question.split())
        match = QUESTION.fullmatch(prompt)
        membership = match is None and self.include_membership
        if membership:
            match = MEMBERSHIP.fullmatch(prompt)
        if match is None:
            return None
        edition = case.get("edition")
        if case.get("model") != self.model:
            return refusal("wrong_model")
        if edition is None or isinstance(edition, str) and not edition.strip():
            return refusal("missing_edition")
        if not isinstance(edition, str) or edition not in self.sources:
            return refusal("wrong_edition")

        source = self.sources[edition]
        passages = list(passages)
        if any((row.get("model"), row.get("edition")) != (self.model, edition) for row in passages):
            return refusal("cross_scope_evidence")
        relevant = [row for row in passages if row.get("id") == source["passage_id"]]
        if not relevant:
            return refusal("missing_adapter_evidence")
        if len(relevant) != 1:
            return refusal("invalid_adapter_evidence")

        row = relevant[0]
        passage_text = row.get("text")
        if (
            any(row.get(key) != source[key] for key in COORDINATES)
            or row.get("document_id", source["document_id"]) != source["document_id"]
            or not isinstance(passage_text, str)
            or digest(passage_text.encode("utf-8")) != source["text_sha256"]
        ):
            return refusal("invalid_adapter_evidence")
        clauses = list(LIST_CLAUSE.finditer(passage_text))
        if len(clauses) != 1:
            return refusal("invalid_adapter_evidence")
        clause = clauses[0]
        if (
            clause.span("items") != source["list_span"]
            or digest(clause["items"].encode("utf-8")) != source["list_sha256"]
        ):
            return refusal("invalid_adapter_evidence")
        names = tuple(re.split(r"\s+or\s+", clause["items"]))
        if names != source["adapter_names"]:
            return refusal("invalid_adapter_evidence")
        target = match["target"].upper()
        matches = target in names if membership else names == (target,)
        reason = "adapter_list_membership" if membership else "complete_adapter_list"
        return decision("lookup", reason, {
            "status": "answer", "answer": "Yes" if matches else "No", "citations": [source["passage_id"]],
        })
