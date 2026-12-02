"""Validate a role verdict before changing a proposed work-order component."""

import json
import re

from work_order_judge import _reject_non_json_literal, _unique_object


ROLES = ("named_part", "identifier", "location", "measurement", "material", "function", "unclear")
MAX_QUOTE_CHARACTERS = 128


def whole_candidate_matches(candidate, source):
    if not candidate or not candidate.strip():
        return []
    return list(re.finditer(rf"(?<!\w){re.escape(candidate)}(?!\w)", source))


def role_verifier_status(raw, candidate, source):
    """Return enum-only evidence and action status. Invalid replies preserve input."""
    try:
        result = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_non_json_literal)
    except (ValueError, RecursionError):
        result = None
    if (
        not isinstance(result, dict) or result.keys() != {"role", "evidence"}
        or result["role"] not in ROLES
        or (result["evidence"] is not None and not isinstance(result["evidence"], str))
    ):
        return {
            "schema_valid": False, "role": None, "evidence_status": "not_checked",
            "disposition": "preserve_invalid_schema",
        }

    role, quote = result["role"], result["evidence"]
    status = {"schema_valid": True, "role": role}
    if role == "unclear":
        if quote is None:
            return {**status, "evidence_status": "expected_null", "disposition": "preserve_unclear"}
        reason = "unexpected_evidence"
    elif not quote or len(quote) > MAX_QUOTE_CHARACTERS or quote not in source:
        reason = "not_literal_context"
    elif len(whole_candidate_matches(candidate, source)) != 1:
        reason = "ambiguous_candidate_occurrence"
    else:
        anchors = whole_candidate_matches(candidate, quote)
        if len(anchors) != 1:
            reason = "candidate_missing"
        else:
            anchor = anchors[0]
            outside = quote[:anchor.start()] + " " + quote[anchor.end():]
            if any(char.isalnum() for char in outside) and not re.search(r"[;?!\r\n]", outside):
                return {
                    **status, "evidence_status": "exact_context",
                    "disposition": "preserve_named_part" if role == "named_part" else "clear",
                }
            reason = "no_role_context"
    return {**status, "evidence_status": reason, "disposition": "preserve_invalid_evidence"}
