"""Check edition provenance before answering from the help-card tables."""

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from manual_help_card_lookup import (
    EVIDENCE_IDS, HELP_CARD, LOCATION, PASSAGE_FIELDS, POSITION_QUESTION, SCOPE,
    HelpCardLookup, decision, digest, refusal,
)
from run_manual_qa_baseline import retrieve


OPTION_ROW = re.compile(
    r"(?m)(?:^[ \t]*(?:[–-][ \t]*)?|•[ \t]*)(\d{2})[ \t]*=[ \t]*([^\r\n]+)"
)
IP_CLASS = re.compile(r"\b(IP20|IP66)\b", re.IGNORECASE)
SWITCH_DETAIL = re.compile(r"\b(without|with)\s+(?:a\s+)?switch\b", re.IGNORECASE)


def load_passages(path, scope, expected_digest):
    data = Path(path).read_bytes()
    if digest(data) != expected_digest:
        raise ValueError("Passage bytes differ from the selected edition")
    document = json.loads(data)
    # The archived corpus predates the source header and its frozen table binds the bytes.
    source = document.get("source")
    if (scope != SCOPE or "source" in document) and (
        not isinstance(source, dict) or any(source.get(key) != value for key, value in scope.items())
    ):
        raise ValueError("Source metadata disagrees with the edition index")
    rows = document["passages"]
    if not rows or any(
        (row["model"], row["edition"]) != (scope["model"], scope["edition"])
        or row.get("document_id", scope["document_id"]) != scope["document_id"]
        or type(row["page"]) is not int or row["page"] < 1
        or not all(type(row[key]) is str and row[key].strip() for key in ("id", "section", "text"))
        for row in rows
    ):
        raise ValueError("Passage provenance disagrees with the edition index")
    return rows


def canonical(text):
    normalized = re.sub(r"[-\u2010-\u2015]", " ", unicodedata.normalize("NFKC", text))
    return " ".join(normalized.split()).casefold()


def read_housing_rows(text, options):
    rows = OPTION_ROW.findall(text)
    if len(rows) != len({code for code, _ in rows}) or {code for code, _ in rows} != {"00", "30", "40"}:
        raise ValueError("Expected the three distinct cited housing option rows")
    if options.keys() != {"00", "30", "40"}:
        raise ValueError("Housing map must cover exactly the cited options")
    for code, description in rows:
        option = options[code]
        if option.keys() != {"category", "enclosure", "switch"}:
            raise ValueError("Invalid housing map fields")
        category = IP_CLASS.search(description)
        switch = SWITCH_DETAIL.search(description)
        switch_value = switch[1].casefold() == "with" if switch else None
        enclosure = option["enclosure"]
        if (
            not category or category[1].upper() != option["category"]
            or type(enclosure) is not str or option["category"] != enclosure.split("/")[0].strip()
            or canonical(enclosure) not in canonical(description)
            or option["switch"] is not switch_value
        ):
            raise ValueError(f"Option {code} disagrees with its cited row")


def check_locations(text, locations):
    if locations.keys() != {"IP20", "IP66"}:
        raise ValueError("Expected both cited help-card locations")
    text = " ".join(text.split())
    for category, location in locations.items():
        cited = re.search(
            rf"\bIn the {category} housing, the help card is (?:attached |located |inserted )([^\.]+)\.",
            text,
            re.IGNORECASE,
        )
        if type(location) is not str or not cited or canonical(location).replace(
            "in the slot", "in a slot",
        ) != canonical(cited[1]):
            raise ValueError(f"{category} location disagrees with its cited sentence")


class _EarlierHelpCardLookup(HelpCardLookup):
    def __init__(self, table, passages):
        if table["schema_version"] != 1 or table["evidence"].keys() != {"housing", "location"}:
            raise ValueError("Expected a source table with two types of cited evidence")
        rows = {row["id"]: row for row in passages}
        evidence = {}
        for kind in ("housing", "location"):
            reference = table["evidence"][kind]
            row = rows.get(reference["id"])
            if (
                not row or any(row[key] != reference[key] for key in PASSAGE_FIELDS)
                or digest(row["text"].encode("utf-8")) != reference["text_sha256"]
            ):
                raise ValueError("Evidence coordinate or text does not match the source table")
            evidence[kind] = row
        if evidence["housing"]["page"] == evidence["location"]["page"]:
            raise ValueError("Expected distinct housing and location evidence pages")
        read_housing_rows(evidence["housing"]["text"], table["housing_options"])
        check_locations(evidence["location"]["text"], table["card_locations"])
        self.housing_options = table["housing_options"]
        self.card_locations = table["card_locations"]
        self.citations = tuple(row["id"] for row in evidence.values())

    def resolve(self, case, sent_ids):
        # The caller already checked the real edition. Adapt this one argument for
        # the frozen interpreter, whose edition check was hard-coded in its API.
        return super().resolve({**case, "edition": SCOPE["edition"]}, sent_ids)


class EditionHelpCardLookup:
    def __init__(self, index_path, archive_table_path, archive_passages_path, older_passages_path):
        index = json.loads(Path(index_path).read_bytes())
        editions = index["editions"]
        current = SCOPE["edition"]
        if index["model"] != SCOPE["model"] or len(editions) != 2 or current not in editions:
            raise ValueError("Expected the archived edition and one other edition of the same model")
        older = next(edition for edition in editions if edition != current)
        if (
            not re.fullmatch(r"(?:0[1-9]|1[0-2])/\d{4}", older)
            or datetime.strptime(older, "%m/%Y") >= datetime.strptime(current, "%m/%Y")
        ):
            raise ValueError("Expected an earlier edition identified by MM/YYYY")
        current_table = json.loads(Path(archive_table_path).read_bytes())
        if current_table["scope"] != SCOPE or editions[current] != {
            "document_id": SCOPE["document_id"],
            "source_passages_sha256": current_table["source_passages_sha256"],
        }:
            raise ValueError("Current edition differs from the archived source table")
        older_table = editions[older]
        older_scope = older_table["scope"]
        older_document_id = older_scope.get("document_id")
        if (
            older_scope != {
                "model": SCOPE["model"], "edition": older, "document_id": older_document_id,
            }
            or not isinstance(older_document_id, str)
            or not re.fullmatch(r"\d+/EN", older_document_id)
            or older_document_id == SCOPE["document_id"]
        ):
            raise ValueError("Earlier edition has an invalid document identity")
        current_rows = load_passages(archive_passages_path, SCOPE, current_table["source_passages_sha256"])
        older_rows = load_passages(older_passages_path, older_scope, older_table["source_passages_sha256"])
        self.passages = [*current_rows, *older_rows]
        self.scopes_by_id = {row["id"]: (row["model"], row["edition"]) for row in self.passages}
        if len(self.scopes_by_id) != len(self.passages):
            raise ValueError("Passage IDs must be distinct across editions")
        current_resolver = HelpCardLookup(archive_table_path, archive_passages_path)
        current_by_id = {row["id"]: row for row in current_rows}
        current_housing = current_by_id[EVIDENCE_IDS["housing"]]
        current_location = current_by_id[EVIDENCE_IDS["location"]]
        if current_housing["page"] == current_location["page"]:
            raise ValueError("Expected distinct archived housing and location evidence pages")
        read_housing_rows(current_housing["text"], current_resolver.housing_options)
        self.resolvers = {
            current: current_resolver,
            older: _EarlierHelpCardLookup(older_table, older_rows),
        }
        self.document_ids = {current: SCOPE["document_id"], older: older_document_id}

    def add_verified_passages(self, rows):
        """Index verified supplemental rows for the same supported manuals."""
        rows = tuple(rows)
        if any(
            row["model"] != SCOPE["model"] or row["edition"] not in self.document_ids
            or row["document_id"] != self.document_ids[row["edition"]]
            for row in rows
        ):
            raise ValueError("Supplemental passage provenance disagrees with the indexed editions")
        new_scopes = {row["id"]: (row["model"], row["edition"]) for row in rows}
        if len(new_scopes) != len(rows) or self.scopes_by_id.keys() & new_scopes.keys():
            raise ValueError("Supplemental passage IDs must be unique and new")
        self.passages.extend(rows)
        self.scopes_by_id.update(new_scopes)

    def retrieve(self, case, top_k):
        request = {**case, "model": case.get("model"), "edition": case.get("edition")}
        return retrieve(request, self.passages, top_k)

    def resolve(self, case, sent_ids):
        question = case["question"]
        targeted = HELP_CARD.search(question) and (LOCATION.search(question) or POSITION_QUESTION.search(question))
        sent_ids = tuple(sent_ids)
        if not targeted and not sent_ids:
            return decision("passthrough", "not_help_card_location")
        if case.get("model") != SCOPE["model"]:
            return refusal("wrong_model")
        edition = case.get("edition")
        if edition is None or (isinstance(edition, str) and not edition.strip()):
            return refusal("missing_edition")
        if not isinstance(edition, str) or edition not in self.resolvers:
            return refusal("wrong_edition")
        scope = SCOPE["model"], edition
        if any(not isinstance(identifier, str) or identifier not in self.scopes_by_id for identifier in sent_ids):
            return refusal("unknown_evidence")
        if any(self.scopes_by_id[identifier] != scope for identifier in sent_ids):
            return refusal("cross_scope_evidence")
        if not targeted:
            return decision("passthrough", "not_help_card_location")
        return self.resolvers[edition].resolve(case, sent_ids)
