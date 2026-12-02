"""Select ambiguous work-order component outputs for source-context verification."""

import re

from evaluate_component_verifier import component_trigger, normalized_term


def component_routes(candidate, source, v1_rules, context_rules):
    """Return the V1 and superset V2 route types for a literal candidate."""
    if not candidate or candidate not in source:
        return None, None
    original = component_trigger(candidate, source, v1_rules)
    if original is not None:
        return original, original
    if re.fullmatch(context_rules["spaced_identifier_regex"], candidate):
        return None, "spaced_identifier"
    if re.fullmatch(context_rules["measurement_phrase_regex"], candidate):
        return None, "measurement_phrase"

    abbreviation = re.fullmatch(context_rules["short_abbreviation_regex"], candidate) is not None
    motion = normalized_term(candidate) in context_rules["motion_terms"]
    span_pattern = rf"(?<!\w){re.escape(candidate)}(?!\w)"
    window = context_rules["context_characters"]
    for match in re.finditer(span_pattern, source):
        left = source[max(0, match.start() - window):match.start()]
        right = source[match.end():match.end() + window]
        if abbreviation and re.search(context_rules["alarm_prefix_regex"], left):
            return None, "alarm_adjacent_abbreviation"
        if re.search(context_rules["location_preposition_regex"], left) and re.search(
            context_rules["location_event_regex"], left,
        ):
            return None, "location_in_event"
        if motion and re.search(context_rules["motion_followup_regex"], right):
            return None, "motion_with_condition"
    return None, None
