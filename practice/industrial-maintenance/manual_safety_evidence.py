"""Resolve reviewed manual safety statements and reject unsupported field records."""

import re

from manual_help_card_lookup import PASSAGE_FIELDS, SCOPE, decision, digest, refusal


DOCUMENTS = {"01/2018": "24802948/EN", SCOPE["edition"]: SCOPE["document_id"]}
SECTIONS = {
    "signal_words": re.compile(r"[0-9]+(?:\.[0-9]+)+ Meaning of signal words"),
    "electrical_qualification": re.compile(
        r"[0-9]+(?:\.[0-9]+)+ Target group, electrotechnical qualifications"
    ),
}
SOURCE_BY_CLAIM = {
    "imminent_hazard": "signal_words",
    "minor_injury": "signal_words",
    "property_damage": "signal_words",
    "electrical_role": "electrical_qualification",
    "electrical_role_heading": "electrical_qualification",
    "documentation_familiarity": "electrical_qualification",
}
SIGNAL_QUESTION = (
    r"(?:which|what) (?:safety[- ]note )?(?:signal word|label|warning level) "
    r"(?:denotes|designates|means|covers|is used for)"
)
CLAUSES = {
    "imminent_hazard": rf"{SIGNAL_QUESTION} (?:an? )?imminent hazard",
    "minor_injury": (
        rf"{SIGNAL_QUESTION} (?:a possible hazard that may result in minor injury|possible minor injury)"
    ),
    "property_damage": rf"{SIGNAL_QUESTION} (?:a risk of )?property damage",
    "electrical_role": (
        r"(?:in the target[- ]group notes, )?what (?:category of personnel may perform|"
        r"personnel category is specified for) electrical work"
        r"|who may (?:carry out|perform|do) (?:electrical|electrotechnical) work"
    ),
    "electrical_role_heading": r"what heading names the electrotechnical work role in the target[- ]group notes",
    "documentation_familiarity": (
        r"is familiarity with the documentation required of the electrical[- ]work target group"
        r"|must the electrical[- ]work (?:personnel|target group) be familiar with the documentation"
    ),
}
QUESTION_RULES = {
    claim: re.compile(pattern, re.IGNORECASE | re.ASCII) for claim, pattern in CLAUSES.items()
}
QUESTION_SUFFIX = re.compile(
    r"(?:give only the (?:signal word|role name|role heading|recorded label|recorded certificate number)"
    r"|answer with the signal word followed by the role name, separated by a comma"
    r"|give only the signal word and yes or no, in that order, separated by a comma)\.",
    re.IGNORECASE | re.ASCII,
)
FIELD_RECORD = re.compile(
    r"(?:the electrical[- ]work target group needs relevant qualifications\. )?"
    r"(?:what (?:actual certificate number does the assigned electrician hold|"
    r"is the certificate number recorded for the assigned electrician)"
    r" (?:for|on) this particular service visit"
    r"|which (?:exact )?(?:safety[- ]note )?signal word"
    r" (?:did the inspector enter|is recorded) in the site incident report for this (?:particular )?inverter)",
    re.IGNORECASE | re.ASCII,
)
SIGNAL_ROWS = {
    "imminent_hazard": r"Imminent hazard\b",
    "minor_injury": r"Possible dangerous situation Minor injuries\b",
    "property_damage": r"Possible damage to property\b",
}
QUALIFICATION_LAYOUT = re.compile(
    r"^(?P<heading_start>Specialist for [a-z]+)- (?P<first_line>Any electrotechnical work [^\n]+)"
    r"\n(?P<heading_end>[a-z]+ work) (?P<rest>.*)",
    re.DOTALL,
)
ROLE_SENTENCE = re.compile(
    r"^Any electrotechnical work may (?:only be performed|be performed only) by "
    r"(?P<role>[a-z]+(?: [a-z]+)*) with a suitable education\."
)
DOCUMENTATION_ITEM = re.compile(
    r"possess the following qualifications:\n(?:[^\n]+\n)*• Familiarity with this documentation(?:\n|$)"
)
SHA256 = re.compile(r"[0-9a-f]{64}")


def requested_claims(question):
    if not isinstance(question, str):
        return None
    stem, marker, suffix = " ".join(question.split()).partition("?")
    suffix = suffix.strip()
    if not marker or (suffix and QUESTION_SUFFIX.fullmatch(suffix) is None):
        return None

    if FIELD_RECORD.fullmatch(stem):
        return ("field_record",)
    clauses = re.split(r",? and ", stem, flags=re.IGNORECASE | re.ASCII)
    if len(clauses) > 2:
        return None
    claims = []
    for clause in clauses:
        for name, pattern in QUESTION_RULES.items():
            if pattern.fullmatch(clause):
                claims.append(name)
                break
        else:
            return None
    return tuple(claims) if len(claims) == len(set(claims)) else None


def read_signal_words(body):
    values = {}
    for claim, pattern in SIGNAL_ROWS.items():
        matches = re.findall(rf"^([A-Z]+) {pattern}", body, re.MULTILINE | re.ASCII)
        if len(matches) == 1:
            values[claim] = matches[0]
    return values


def read_qualifications(body):
    layout = QUALIFICATION_LAYOUT.match(body)
    if layout is None:
        return {}
    prose = " ".join(f"{layout['first_line']} {layout['rest']}".split())
    role = ROLE_SENTENCE.match(prose)
    if role is None:
        return {}
    claims = {
        "electrical_role": role["role"],
        "electrical_role_heading": layout["heading_start"] + layout["heading_end"],
    }
    if DOCUMENTATION_ITEM.search(layout["rest"]):
        claims["documentation_familiarity"] = "Yes"
    return claims


READERS = {"signal_words": read_signal_words, "electrical_qualification": read_qualifications}


class SafetyEvidenceLookup:
    def __init__(self, manifest):
        editions = manifest["editions"]
        if manifest["schema_version"] != 1 or set(editions) != set(DOCUMENTS):
            raise ValueError("Expected the reviewed safety passages for both editions")
        self.sources = {}
        passage_ids = set()
        for edition, entry in editions.items():
            source = entry["source"]
            if (source["model"], source["edition"], source["document_id"]) != (
                SCOPE["model"], edition, DOCUMENTS[edition]
            ):
                raise ValueError(f"Unexpected safety source document for {edition}")
            sources = {}
            for spec in entry["extraction"]["passage_specs"]:
                section = next((name for name, pattern in SECTIONS.items() if pattern.fullmatch(spec["section"])), None)
                if (
                    section is None or section in sources
                    or not isinstance(spec["id"], str) or not spec["id"] or spec["id"] in passage_ids
                    or any(type(spec[key]) is not int or spec[key] < 1 for key in ("page", "printed_page"))
                    or not isinstance(spec["text_sha256"], str) or not SHA256.fullmatch(spec["text_sha256"])
                ):
                    raise ValueError(f"Invalid safety passage metadata for {edition}")
                sources[section] = {key: spec[key] for key in (*PASSAGE_FIELDS, "text_sha256")}
                passage_ids.add(spec["id"])
            if set(sources) != set(SECTIONS):
                raise ValueError(f"Expected both reviewed safety passages for {edition}")
            self.sources[edition] = sources

    def resolve(self, case, selected):
        """Return a supported lookup, refusal, or None so ordinary questions can continue."""
        claims = requested_claims(case.get("question"))
        if claims is None:
            return None
        if case.get("model") != SCOPE["model"]:
            return refusal("wrong_model")
        edition = case.get("edition")
        if edition is None or isinstance(edition, str) and not edition.strip():
            return refusal("missing_edition")
        if not isinstance(edition, str) or edition not in self.sources:
            return refusal("wrong_edition")
        if claims == ("field_record",):
            return refusal("missing_safety_field_record")

        rows = list(selected)
        if any((row.get("model"), row.get("edition")) != (SCOPE["model"], edition) for row in rows):
            return refusal("cross_scope_evidence")

        evidence = {}
        for section in dict.fromkeys(SOURCE_BY_CLAIM[claim] for claim in claims):
            expected = self.sources[edition][section]
            matches = [row for row in rows if row.get("id") == expected["id"]]
            if not matches:
                return refusal("missing_safety_evidence")
            if len(matches) != 1:
                return refusal("invalid_safety_evidence")
            row = matches[0]
            body = row.get("text")
            if (
                any(row.get(key) != expected[key] for key in PASSAGE_FIELDS)
                or row.get("document_id") != DOCUMENTS[edition] or not isinstance(body, str)
                or digest(body.encode("utf-8")) != expected["text_sha256"]
            ):
                return refusal("invalid_safety_evidence")
            evidence[section] = (row["id"], READERS[section](body))

        answers = []
        bindings = []
        for claim in claims:
            citation, values = evidence[SOURCE_BY_CLAIM[claim]]
            if claim not in values:
                return refusal("invalid_safety_evidence")
            answers.append(values[claim])
            bindings.append({"claim": claim, "citation": citation})
        return {
            **decision("lookup", "verified_safety_evidence", {
                "status": "answer",
                "answer": ", ".join(answers),
                "citations": list(dict.fromkeys(binding["citation"] for binding in bindings)),
            }),
            "claim_evidence": bindings,
        }
