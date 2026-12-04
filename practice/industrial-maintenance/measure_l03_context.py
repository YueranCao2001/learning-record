"""Prepare and score the paired l03 context and batch-neighbor diagnostic."""

import hashlib
import json

from run_manual_qa_edition_runtime import score_case


REFERENCE_CASE = "l03"
TARGET_SLOT = 6
PADDED_WIDTH = 864
OLD_CONTEXT = ("e18-p043-lt-shell",)
EXTRA_CONTEXT = (*OLD_CONTEXT, "e18-p060-ot-history")
# None is the target slot. The original five peers are kept in order before
# adding two repeats to match the expanded batch size and target position.
BACKGROUNDS = {
    "original_peers": ("l01", "l02", "l04", "l05", "l06", "l01", None, "l02"),
    "expanded_peers": ("n09", "n10", "n11", "n12", "l01", "l02", None, "l04"),
}
TRIALS = (
    ("original_peers", "original_context"),
    ("original_peers", "additional_fragment"),
    ("expanded_peers", "additional_fragment"),
    ("expanded_peers", "original_context"),
)


def payload_digest(request):
    return hashlib.sha256(json.dumps(
        request["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def prepare_l03_matrix(original_requests, expanded_requests):
    """Construct exactly four size-eight batches. Each uses the original l03 question."""
    original = original_requests[REFERENCE_CASE]
    expanded = expanded_requests[REFERENCE_CASE]
    contexts = {"original_context": original, "additional_fragment": expanded}
    for request, expected_ids in ((original, OLD_CONTEXT), (expanded, EXTRA_CONTEXT)):
        payload = request["payload"]
        if (
            request["route"] != "model" or tuple(request["sent_ids"]) != expected_ids
            or payload is None or tuple(row["id"] for row in payload["passages"]) != expected_ids
        ):
            raise ValueError("The l03 target does not carry the two frozen context alternatives")
    original_payload = original["payload"]
    if {**expanded["payload"], "passages": expanded["payload"]["passages"][:1]} != original_payload:
        raise ValueError("The two l03 payloads differ outside the added passage")

    ordered_requests = {}
    trials = []
    for ordinal, (background, context) in enumerate(TRIALS, 1):
        peers = original_requests if background == "original_peers" else expanded_requests
        layout = BACKGROUNDS[background]
        case_ids = []
        peer_hashes = []
        for position, peer in enumerate(layout):
            request = contexts[context] if peer is None else peers[peer]
            if request["route"] != "model" or request["payload"] is None:
                raise ValueError(f"Diagnostic batch {ordinal} has a non-model request")
            case_id = f"l03diag-{ordinal}-{position + 1}"
            ordered_requests[case_id] = request
            case_ids.append(case_id)
            if peer is not None:
                peer_hashes.append(payload_digest(request))
        target_id = case_ids[TARGET_SLOT]
        if layout[TARGET_SLOT] is not None:
            raise AssertionError("The diagnostic target must occupy the fixed slot")
        trials.append({
            "batch_ordinal": ordinal,
            "background": background,
            "context": context,
            "target_slot": TARGET_SLOT + 1,
            "target_id": target_id,
            "case_ids": case_ids,
            "neighbor_case_ids": [peer for peer in layout if peer is not None],
            "neighbor_payload_sha256": peer_hashes,
            "target_payload_sha256": payload_digest(contexts[context]),
        })
    return ordered_requests, trials


def score_l03_matrix(index, target_case, requests, trials, outputs, measurements):
    """Check actual batch shapes and score only the designated targets."""
    if target_case["id"] != REFERENCE_CASE or list(outputs) != list(requests):
        raise ValueError("Expected the frozen l03 reference and exactly the diagnostic outputs")
    if measurements["model_generate_calls"] != len(TRIALS):
        raise RuntimeError("The four l03 conditions must generate in separate batches")
    rows = []
    for trial, actual in zip(trials, measurements["generation_batches"], strict=True):
        if (
            actual["case_ids"] != trial["case_ids"] or actual["batch_ordinal"] != trial["batch_ordinal"]
            or actual["size"] != 8 or actual["padded_width"] != PADDED_WIDTH
        ):
            raise RuntimeError("Actual batch membership differs from the pinned l03 layout")
        target_id = trial["target_id"]
        row = score_case(index, target_case, requests[target_id], outputs[target_id])
        rows.append({
            **row, **trial, "case_id": target_id, "reference_case_id": REFERENCE_CASE,
            "padded_width": actual["padded_width"], "model_generate_seconds": actual["model_generate_seconds"],
        })
    return rows
