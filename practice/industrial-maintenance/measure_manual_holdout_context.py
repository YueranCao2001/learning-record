"""Prepare two fixed-shape batches that differ only by explicit distractor passages."""

from measure_l03_context import PADDED_WIDTH, payload_digest
from run_manual_qa_baseline import PASSAGE_FIELDS


CONDITIONS = ("reference_only", "same_edition_distractor")
BATCH_SIZE = 8
PASSAGE_KEYS = set(PASSAGE_FIELDS)


def _append_passage(request, passage):
    payload = request["payload"]
    scope = (payload["model"], payload["edition"])
    if (
        request["scope"] != scope
        or (passage["model"], passage["edition"]) != scope
        or passage["id"] in request["sent_ids"]
        or not PASSAGE_KEYS <= passage.keys()
    ):
        raise ValueError("A distractor must be a new indexed passage from the request's edition")
    return {
        **request,
        "sent_ids": [*request["sent_ids"], passage["id"]],
        "payload": {
            **payload,
            "passages": [*payload["passages"], {field: passage[field] for field in PASSAGE_FIELDS}],
        },
    }


def prepare_holdout_context(requests, distractors, passages, slots):
    """Create clean and augmented batches with identical target and filler slots."""
    slots = tuple(slots)
    if len(slots) != BATCH_SIZE or not distractors or any(slots.count(case_id) != 1 for case_id in distractors):
        raise ValueError("Both batches require eight slots and each declared target must occur exactly once")
    if any(case_id not in requests for case_id in slots):
        raise ValueError("Every fixed slot requires a prepared model request")

    originals = {case_id: requests[case_id] for case_id in slots}
    for case_id, request in originals.items():
        payload = request["payload"]
        if (
            request["route"] != "model" or payload is None
            or not request["sent_ids"]
            or [row["id"] for row in payload["passages"]] != request["sent_ids"]
        ):
            raise ValueError(f"Invalid clean model context for {case_id}")

    augmented = {}
    for case_id, passage_id in distractors.items():
        if passage_id not in passages or passages[passage_id]["id"] != passage_id:
            raise ValueError(f"Distractor {passage_id!r} is absent from the frozen index")
        augmented[case_id] = _append_passage(originals[case_id], passages[passage_id])

    ordered_requests = {}
    plan = []
    for ordinal, condition in enumerate(CONDITIONS, start=1):
        planned_slots = []
        for slot, case_id in enumerate(slots, start=1):
            trial_id = f"holdout-{ordinal}-{slot}"
            request = augmented.get(case_id, originals[case_id]) if ordinal == 2 else originals[case_id]
            ordered_requests[trial_id] = request
            planned_slots.append({
                "trial_id": trial_id,
                "source_case_id": case_id,
                "target_slot": slot,
                "sent_ids": list(request["sent_ids"]),
                "payload_sha256": payload_digest(request),
                "declared_distractor_id": distractors.get(case_id),
            })
        plan.append({
            "batch_ordinal": ordinal,
            "condition": condition,
            "case_ids": [row["trial_id"] for row in planned_slots],
            "slots": planned_slots,
        })
    return ordered_requests, plan


def verify_holdout_context(ordered_requests, plan, outputs, measurements):
    """Validate the exact two observed batches and return text-free slot metadata."""
    batches = measurements["generation_batches"]
    if (
        list(outputs) != list(ordered_requests)
        or measurements["model_generate_calls"] != len(CONDITIONS)
        or len(plan) != len(CONDITIONS) or len(batches) != len(CONDITIONS)
    ):
        raise RuntimeError("The holdout comparison requires both exact generated batches")

    rows = []
    original_rows = plan[0]["slots"]
    for ordinal, (condition, expected, actual) in enumerate(zip(CONDITIONS, plan, batches, strict=True), start=1):
        expected_ids = [row["trial_id"] for row in expected["slots"]]
        if (
            expected["condition"] != condition
            or actual["batch_ordinal"] != ordinal or expected["batch_ordinal"] != ordinal
            or actual["case_ids"] != expected_ids or expected["case_ids"] != expected_ids
            or len(expected["slots"]) != BATCH_SIZE
            or actual["size"] != BATCH_SIZE or actual["padded_width"] != PADDED_WIDTH
        ):
            raise RuntimeError("The actual comparison batch order or dimensions differ from the frozen plan")

        for slot, (row, clean) in enumerate(zip(expected["slots"], original_rows, strict=True), start=1):
            request = ordered_requests[row["trial_id"]]
            clean_request = ordered_requests[clean["trial_id"]]
            extra = row["declared_distractor_id"]
            extra_ids = [extra] if ordinal == 2 and extra is not None else []
            supplied = request["payload"]["passages"]
            original_passages = clean_request["payload"]["passages"]
            if (
                row["target_slot"] != slot or row["source_case_id"] != clean["source_case_id"]
                or extra != clean["declared_distractor_id"]
                or outputs[row["trial_id"]]["sample_id"] != row["trial_id"]
                or row["sent_ids"] != request["sent_ids"]
                or payload_digest(request) != row["payload_sha256"]
                or row["sent_ids"] != [*clean["sent_ids"], *extra_ids]
                or [passage["id"] for passage in supplied] != row["sent_ids"]
                or {**request["payload"], "passages": supplied[:len(original_passages)]} != clean_request["payload"]
            ):
                raise RuntimeError(f"Comparison input differs outside the planned append at slot {slot}")
            rows.append({
                **row, "condition": condition, "batch_ordinal": ordinal, "padded_width": PADDED_WIDTH,
            })
    return rows
