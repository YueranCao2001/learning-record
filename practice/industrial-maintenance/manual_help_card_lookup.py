"""Resolve the documented help-card position from one explicit housing option."""

import hashlib
import json
import re
from pathlib import Path


SCOPE = {"model": "MOVITRAC LTE-B+", "edition": "03/2024", "document_id": "31965865/EN"}
OPTION_ROWS = {
    "00": ("IP20", "IP20", None),
    "30": ("IP66", "IP66/NEMA 4X", False),
    "40": ("IP66", "IP66/NEMA 4X", True),
}
EVIDENCE_IDS = {"housing": "p016-housing", "location": "p034-help-card"}
PASSAGE_FIELDS = ("id", "page", "printed_page", "section")
CODE = r"[0-9][A-Z0-9]*(?:[.-][A-Z0-9]+)*"
OPTION = re.compile(
    rf"\b(?:(?:housing|enclosure)\s+(?:options?|designs?|codes?|suffix(?:es)?)|suffix(?:es)?)"
    rf"(?:\s+(?:is|of))?\s*[:=#]?\s*(?P<code>{CODE})(?!\w)",
    re.IGNORECASE,
)
OTHER_OPTION = re.compile(rf"\s*(?:\bor\b|\band\b|\bversus\b|\bvs\.?\b|/|,)\s*(?P<code>{CODE})(?!\w)", re.IGNORECASE)
TYPE = re.compile(rf"\bMCLTEB[0-9]{{4}}-[125][0AB][13]-[14]-(?P<code>{CODE})(?!\w)", re.IGNORECASE)
HELP_CARD = re.compile(r"\bhelp[ -]+card\b", re.IGNORECASE)
LOCATION = re.compile(r"\b(?:where|location|located|position|mounted|move|moved|relocat\w*)\b", re.IGNORECASE)
POSITION_QUESTION = re.compile(
    r"\b(?:is|was)\s+(?:the\s+)?help[ -]+card\s+(?:above|below|behind|inside|outside|near)\b",
    re.IGNORECASE,
)
SITE = re.compile(r"\b(?:actually|relocat\w*|yesterday|last\s+shift|field\s+observation)\b", re.IGNORECASE)
COMPARISON = re.compile(r"\b(?:and|both|each|differ\w*|compar\w*)\b", re.IGNORECASE)
IP_CLASS = re.compile(r"\bIP\s*(20|66)\b", re.IGNORECASE)
SWITCH = re.compile(r"\bswitch\b", re.IGNORECASE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def codes(question):
    """Read only numbers attached to housing markers or a full model designation."""
    found = {match["code"].upper() for match in TYPE.finditer(question)}
    for match in OPTION.finditer(question):
        found.add(match["code"].upper())
        end = match.end()
        while alternative := OTHER_OPTION.match(question, end):
            found.add(alternative["code"].upper())
            end = alternative.end()
    return found


def decision(route, reason, reply=None, option=None, category=None):
    return {"route": route, "reason": reason, "reply": reply, "option": option, "category": category}


def refusal(reason, option=None, category=None):
    return decision("refuse", reason, {"status": "abstain", "answer": None, "citations": []}, option, category)


class HelpCardLookup:
    def __init__(self, table_path, passages_path):
        table = json.loads(Path(table_path).read_bytes())
        source = Path(passages_path).read_bytes()
        if table["schema_version"] != 1 or table["scope"] != SCOPE:
            raise ValueError("Expected the frozen MOVITRAC LTE-B+ manual and edition")
        if digest(source) != table["source_passages_sha256"]:
            raise ValueError("Passage file does not match the reviewed source")
        rows = json.loads(source)["passages"]
        passages = {row["id"]: row for row in rows}
        if len(rows) != len(passages) or set(table["evidence"]) != set(EVIDENCE_IDS):
            raise ValueError("Expected distinct passage IDs and the two reviewed evidence sections")
        for name, passage_id in EVIDENCE_IDS.items():
            evidence = table["evidence"][name]
            row = passages.get(passage_id)
            if row is None or any(row[k] != evidence[k] for k in PASSAGE_FIELDS):
                raise ValueError("Evidence ID or page location differs from the reviewed source")
            if (
                (row["model"], row["edition"]) != (SCOPE["model"], SCOPE["edition"])
                or digest(row["text"].encode("utf-8")) != evidence["text_sha256"]
            ):
                raise ValueError("Evidence scope or text differs from the reviewed source")
        expected_options = {
            key: {"category": category, "enclosure": enclosure, "switch": switch}
            for key, (category, enclosure, switch) in OPTION_ROWS.items()
        }
        options = table["housing_options"]
        if options != expected_options or any(type(row["switch"]) not in (bool, type(None)) for row in options.values()):
            raise ValueError("Unexpected housing-option map")
        locations = table["card_locations"]
        if locations.keys() != {"IP20", "IP66"} or any(type(value) is not str or not value.strip()
                                                        for value in locations.values()):
            raise ValueError("Expected one reviewed help-card location per housing category")
        location_text = " ".join(passages[EVIDENCE_IDS["location"]]["text"].split())
        for category, location in locations.items():
            clause = re.search(
                rf"\bIn the {category} housing, the help card is (?:attached |located )([^\.]+)\.",
                location_text,
            )
            if not clause or location.replace("in the slot", "in a slot") != clause[1]:
                raise ValueError("The location must agree with the cited sentence for its housing category")
        self.housing_options = options
        self.card_locations = locations
        self.citations = tuple(EVIDENCE_IDS.values())

    def resolve(self, case, sent_ids):
        question = case["question"]
        if not HELP_CARD.search(question) or not (LOCATION.search(question) or POSITION_QUESTION.search(question)):
            return decision("passthrough", "not_help_card_location")
        if case["model"] != SCOPE["model"]:
            return refusal("wrong_model")
        if case["edition"] != SCOPE["edition"]:
            return refusal("wrong_edition")
        if SITE.search(question):
            return refusal("site_observation_required")

        options = codes(question)
        if not options:
            if set(IP_CLASS.findall(question)) == {"20", "66"} and COMPARISON.search(question):
                return decision("passthrough", "comparative_locations")
            return refusal("missing_option")
        if len(options) != 1:
            return refusal("conflicting_options")
        option = next(iter(options))
        if not re.fullmatch(r"[0-9]{2}", option):
            return refusal("malformed_option")
        if option not in self.housing_options:
            return refusal("unknown_option", option)
        housing = self.housing_options[option]
        category = housing["category"]
        if not set(self.citations) <= set(sent_ids):
            return refusal("missing_support", option, category)

        switch = housing["switch"]
        detail = ""
        asks_switch = SWITCH.search(question)
        if asks_switch and switch is not None:
            detail = " with a switch" if switch else " without a switch"
        answer = (
            f"Housing option {option} uses an {housing['enclosure']} enclosure{detail}. "
            f"The help card is {self.card_locations[category]}."
        )
        if asks_switch and switch is None:
            answer += f" The manual does not specify a switch for option {option}."
        reply = {"status": "answer", "answer": answer, "citations": list(self.citations)}
        return decision("lookup", "documented_two_hop", reply, option, category)
