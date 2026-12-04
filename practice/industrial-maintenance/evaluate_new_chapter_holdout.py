"""Run the frozen binding holdout against a caller-provided chapter index."""

from measure_manual_holdout_context import prepare_holdout_context, verify_holdout_context
from run_manual_qa_binding_holdout import acceptance, entry_result, request_with_context, score_fresh


def _cases_by_id(fixture):
    cases = {case["id"]: case for case in fixture["cases"]}
    if len(cases) != len(fixture["cases"]):
        raise ValueError("Binding holdout case identifiers must be unique")
    return cases


def _model_alternatives(fixture, cases):
    alternatives = {}
    for left, right in fixture["context_pairs"]:
        clean, augmented = cases[left], cases[right]
        if clean["panel"] == "entry":
            continue
        if (
            augmented["context"] != "only_required_plus_unrelated"
            or augmented["mutation"]["keep_passage_id"] != clean["mutation"]["passage_id"]
            or any(augmented[key] != clean[key] for key in ("question", "model", "edition", "expected"))
        ):
            raise ValueError("A holdout counterpart differs outside its declared context append")
        alternatives[left] = right
    return alternatives


def prepare_chapter_holdout(index, make_request, fixture, prior_protocol, top_k):
    """Prepare deterministic entries and the two original eight-slot holdout calls."""
    by_passage = {row["id"]: row for row in index.passages}
    cases = _cases_by_id(fixture)
    entries, originals = {}, {}
    for case in cases.values():
        if case["context"] == "only_required_plus_unrelated":
            continue
        prepared = request_with_context(index, make_request, case, top_k, by_passage)
        if case["panel"] == "entry":
            entries[case["id"]] = entry_result(case, prepared)
        else:
            originals[case["id"]] = prepared
    distractors = {
        original: cases[augmented]["mutation"]["passage_id"]
        for original, augmented in _model_alternatives(fixture, cases).items()
    }
    ordered, plan = prepare_holdout_context(originals, distractors, by_passage, prior_protocol["fixed_slots"])
    return ordered, plan, entries


def score_chapter_holdout(fixture, prior_protocol, index, ordered, plan, entries, outputs, measurements, regression):
    """Check the observed batches and apply the original holdout acceptance rules."""
    cases = _cases_by_id(fixture)
    alternatives = _model_alternatives(fixture, cases)
    model = []
    for slot in verify_holdout_context(ordered, plan, outputs, measurements):
        source = slot["source_case_id"]
        case_id = alternatives.get(source, source) if slot["batch_ordinal"] == 2 else source
        trial_id = slot["trial_id"]
        row = score_fresh(index, cases[case_id], ordered[trial_id], outputs[trial_id])
        model.append({**row, **slot})
    summary = acceptance({**fixture, "by_id": cases}, entries, model, regression, prior_protocol["checks"])
    summary["model_measurements"] = measurements
    summary["fixture_cases"] = len(cases)
    return summary, [*entries.values(), *model]
