"""Bind a narrow fault-parameter question to authenticated diagnostic passages."""

import re

from manual_help_card_lookup import SCOPE, decision, digest, refusal


OT = r"O-t heat[- ]sink temperature"
OVOLT = r"O-Volt DC[- ]link voltage"
FAULT = rf"(?:{OT}|{OVOLT})"
PAIR_ANSWER = r"(?: Give only the two identifiers in that order, separated by a comma\.)?"
SINGLE_ANSWER = r"(?: Give only the parameter identifier\.)?"
RULES = (
    ("display", re.compile(
        rf"For the live display rather than the stored histories, which parameter shows (?P<first>{FAULT})"
        rf" and which shows (?P<second>{FAULT})\?{PAIR_ANSWER}", re.IGNORECASE | re.ASCII,
    )),
    ("display", re.compile(
        rf"Which live display parameter shows (?P<first>{FAULT})"
        rf"(?:,? and which shows (?P<second>{FAULT})\?{PAIR_ANSWER}|\?{SINGLE_ANSWER})",
        re.IGNORECASE | re.ASCII,
    )),
    ("history", re.compile(
        rf"Name the stored history parameter for (?P<first>{FAULT}), followed by the stored history parameter"
        rf" for (?P<second>{FAULT})\.{PAIR_ANSWER}", re.IGNORECASE | re.ASCII,
    )),
    ("history", re.compile(
        rf"Which stored history parameter records (?P<first>{FAULT})"
        rf"(?:,? and which records (?P<second>{FAULT})\?{PAIR_ANSWER}|\?{SINGLE_ANSWER})",
        re.IGNORECASE | re.ASCII,
    )),
)
SECTIONS = {
    "o-t": re.compile(r"\d+\.\d+ O-t heat sink temperature history"),
    "o-volt": re.compile(r"\d+\.\d+ O-Volt DC link voltage history"),
}
PARAMETER = r"(P00-\d{2})"
DISPLAY = re.compile(rf"\bdisplayed (?:in|on|via) {PARAMETER}\.")
HISTORY = re.compile(rf"\bhistorical (?:protocol|log) is saved in parameter {PARAMETER}\b")
COORDINATES = ("id", "page", "printed_page", "section")
SHA256 = re.compile(r"[0-9a-f]{64}")
DOCUMENT = re.compile(r"[0-9]+/EN")


def requested_parameters(question):
    if not isinstance(question, str):
        return None
    normalized = " ".join(question.split())
    for role, grammar in RULES:
        match = grammar.fullmatch(normalized)
        if match is None:
            continue
        faults = [target.split(maxsplit=1)[0].lower() for target in match.groups() if target]
        if len(faults) == len(set(faults)):
            return role, faults
    return None


def read_parameter_roles(body):
    # The PDF extractor places the subscript in U_z on its own line.
    lines = [line for line in body.splitlines() if line.strip() != "z"]
    text = " ".join(" ".join(lines).split())
    display = DISPLAY.findall(text)
    history = HISTORY.findall(text)
    if len(display) != 1 or len(history) != 1 or display == history:
        return None
    return {"display": display[0], "history": history[0]}


class FaultParameterLookup:
    def __init__(self, manifest):
        entries = manifest["editions"]
        if (
            type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or set(entries) != {"01/2018", SCOPE["edition"]}
            or entries[SCOPE["edition"]]["source"]["document_id"] != SCOPE["document_id"]
        ):
            raise ValueError("Expected the reviewed fault diagnostic sources for both editions")
        self.sources = {}
        self.documents = {}
        passage_ids = set()
        for edition, entry in entries.items():
            source = entry["source"]
            document_id = source["document_id"]
            if (
                (source["model"], source["edition"]) != (SCOPE["model"], edition)
                or not isinstance(document_id, str) or not DOCUMENT.fullmatch(document_id)
                or document_id in self.documents.values()
            ):
                raise ValueError(f"Invalid fault diagnostic document provenance for {edition}")
            self.documents[edition] = document_id
            specs = entry["extraction"]["passage_specs"]
            by_fault = {}
            for spec in specs:
                section = spec["section"]
                if not isinstance(section, str):
                    raise ValueError(f"Invalid fault diagnostic section for {edition}")
                fault = next((key for key, pattern in SECTIONS.items() if pattern.fullmatch(section)), None)
                if (
                    fault is None or fault in by_fault
                    or not isinstance(spec["id"], str) or not spec["id"].strip() or spec["id"] in passage_ids
                    or type(spec["page"]) is not int or spec["page"] < 1
                    or type(spec["printed_page"]) is not int or spec["printed_page"] < 1
                    or not isinstance(spec["text_sha256"], str) or not SHA256.fullmatch(spec["text_sha256"])
                ):
                    raise ValueError(f"Invalid fault diagnostic passage specification for {edition}")
                passage_ids.add(spec["id"])
                by_fault[fault] = {key: spec[key] for key in (*COORDINATES, "text_sha256")}
            if set(by_fault) != set(SECTIONS):
                raise ValueError(f"Expected distinct O-t and O-Volt passages in {edition}")
            self.sources[edition] = by_fault

    def resolve(self, case, passages):
        """Resolve only explicit display or history identifiers for the reviewed fault rows."""
        query = requested_parameters(case.get("question"))
        if query is None:
            return None
        if case.get("model") != SCOPE["model"]:
            return refusal("wrong_model")
        edition = case.get("edition")
        if edition is None or isinstance(edition, str) and not edition.strip():
            return refusal("missing_edition")
        if not isinstance(edition, str) or edition not in self.sources:
            return refusal("wrong_edition")
        role, faults = query
        passages = list(passages)
        if any((row.get("model"), row.get("edition")) != (SCOPE["model"], edition) for row in passages):
            return refusal("cross_scope_evidence")

        codes, citations = [], []
        for fault in faults:
            expected = self.sources[edition][fault]
            rows = [row for row in passages if row.get("id") == expected["id"]]
            if not rows:
                return refusal("missing_fault_parameter_evidence")
            if len(rows) != 1:
                return refusal("invalid_fault_parameter_evidence")
            row = rows[0]
            body = row.get("text")
            if (
                any(row.get(key) != expected[key] for key in COORDINATES)
                or row.get("document_id") != self.documents[edition] or not isinstance(body, str)
                or digest(body.encode("utf-8")) != expected["text_sha256"]
            ):
                return refusal("invalid_fault_parameter_evidence")
            parameters = read_parameter_roles(body)
            if parameters is None:
                return refusal("invalid_fault_parameter_evidence")
            codes.append(parameters[role])
            citations.append(row["id"])
        return decision("lookup", f"bound_{role}_parameters", {
            "status": "answer", "answer": ", ".join(codes), "citations": citations,
        })
