"""Validate the work-order contract and score against reviewed source spans."""

import json
from pathlib import Path


CONTRACT = json.loads(Path(__file__).with_name("contract.json").read_bytes())
FIELDS = tuple(CONTRACT["fields"])
SPAN_FIELDS = FIELDS[1:]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_key")
    return result


def _reject_non_json_literal(value: str) -> None:
    raise ValueError(f"invalid_json_literal:{value}")


def parse_reply(raw_reply: str) -> dict[str, str | None]:
    """Check strict JSON, the exact set of keys, and the allowed field types."""
    try:
        reply = json.loads(
            raw_reply, object_pairs_hook=_unique_object,
            parse_constant=_reject_non_json_literal,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid_json") from exc
    if not isinstance(reply, dict):
        raise ValueError("not_object")
    if reply.keys() != set(FIELDS):
        raise ValueError("wrong_keys")
    if not isinstance(reply["asset"], str) or not reply["asset"].strip():
        raise ValueError("invalid_type:asset")
    for field in SPAN_FIELDS:
        value = reply[field]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"invalid_type:{field}")
    return reply


def validate_grounding(reply: dict[str, str | None], asset: str, text: str) -> None:
    """Require the input asset and literal source spans in a parsed reply."""
    if reply["asset"] != asset:
        raise ValueError("asset_mismatch")
    for field in SPAN_FIELDS:
        value = reply[field]
        if value is not None and value not in text:
            raise ValueError(f"span_not_in_text:{field}")


def validate_reply(raw_reply: str, asset: str, text: str) -> dict[str, str | None]:
    """Return the parsed reply after strict format and grounding checks."""
    reply = parse_reply(raw_reply)
    validate_grounding(reply, asset, text)
    return reply


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def validate_answers(text: str, answers: dict) -> dict[str, set[str] | None]:
    """Validate reviewed Python [start, end) offsets and resolve accepted spans."""
    if not isinstance(answers, dict) or answers.keys() != set(SPAN_FIELDS):
        raise ValueError("Reference must contain exactly the four span fields")
    accepted = {}
    for field, offsets in answers.items():
        if offsets is None:
            accepted[field] = None
            continue
        if not isinstance(offsets, list) or not offsets:
            raise ValueError(f"Reference {field} must be null or a nonempty list of ranges")
        values = set()
        for span in offsets:
            if (
                not isinstance(span, list)
                or len(span) != 2
                or any(type(bound) is not int for bound in span)
                or not 0 <= span[0] < span[1] <= len(text)
            ):
                raise ValueError(f"Invalid range for reference {field}")
            value = _normalize(text[span[0]:span[1]])
            if not value:
                raise ValueError(f"Empty span for reference {field}")
            values.add(value)
        accepted[field] = values
    return accepted


def score_fields(
    reply: dict[str, str | None], asset: str, text: str, answers: dict,
) -> dict[str, bool]:
    """Compare each parsed prediction to gold independently of grounding."""
    accepted = validate_answers(text, answers)
    scores = {"asset": reply["asset"] == asset}
    for field, choices in accepted.items():
        prediction = reply[field]
        scores[field] = (
            prediction is None if choices is None
            else prediction is not None and _normalize(prediction) in choices
        )
    return scores
