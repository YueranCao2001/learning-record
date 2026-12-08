"""Materialize the pinned work-order comparison panels for local evaluation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from evaluate_work_order_acceptance import load_panels
from prepare_data import normalize, read_source, trigrams
from run_extraction_baseline import read_development_examples
from work_order_judge import SPAN_FIELDS, validate_answers


PROJECT = Path(__file__).resolve().parent
ARCHIVED = PROJECT / "results/2026-12-02"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_unique_keys(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate external label key")
    return result


def text_signature(text):
    normalized = normalize(text)
    return normalized, tuple(sorted(normalized.split())), trigrams(normalized)


def external_rows(path, original):
    signatures = [(case_id, text_signature(row["text"])) for case_id, row in original.items()]
    rows = []
    ids = set(original)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=require_unique_keys)
        if not isinstance(row, dict) or row.keys() != {"case_id", "asset", "text", "fields"}:
            raise ValueError(f"Unexpected external record fields at line {line_number}")
        case_id, asset, text = (row[key] for key in ("case_id", "asset", "text"))
        if any(not isinstance(item, str) or not item.strip() for item in (case_id, asset, text)):
            raise ValueError(f"Empty or invalid external identity/text at line {line_number}")
        if case_id in ids:
            raise ValueError(f"External label identity overlaps at line {line_number}: {case_id}")
        normalized, tokens, grams = text_signature(text)
        if not normalized:
            raise ValueError(f"No normalized text for external case {case_id}")
        for other, (other_text, other_tokens, other_grams) in signatures:
            similar = bool(grams and other_grams) and 4 * len(grams & other_grams) >= 3 * len(grams | other_grams)
            if normalized == other_text or tokens == other_tokens or similar:
                raise ValueError(f"External text overlaps {other}: {case_id}")
        validate_answers(text, row["fields"])
        signatures.append((case_id, (normalized, tokens, grams)))
        ids.add(case_id)
        rows.append((case_id, asset, text, row["fields"], "external"))
    if not rows:
        raise ValueError("External labels file has no records")
    return rows


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_panel(directory, examples, provenance):
    directory.mkdir()
    model_rows = [{"case_id": case_id, "asset": asset, "text": text, "panel": panel}
                  for case_id, asset, text, _, panel in examples]
    labeled_rows = [{**record, "fields": example[3]}
                    for record, example in zip(model_rows, examples, strict=True)]
    model_path = directory / "model-input.jsonl"
    labels_path = directory / "local-labels.jsonl"
    for path, rows in ((model_path, model_rows), (labels_path, labeled_rows)):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    panels = Counter(row["panel"] for row in model_rows)
    panel_stats = {
        panel: {
            "samples": count,
            "by_asset": dict(sorted(Counter(row["asset"] for row in model_rows if row["panel"] == panel).items())),
            "positive_by_field": {
                field: sum(row["panel"] == panel and row["fields"][field] is not None for row in labeled_rows)
                for field in SPAN_FIELDS
            },
        }
        for panel, count in panels.items()
    }
    receipt = {
        **provenance,
        "model_input_sha256": digest(model_path),
        "local_labels_sha256": digest(labels_path),
        "counts": panel_stats,
    }
    write_json(directory / "data-receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned Nestor CSV")
    parser.add_argument("--output", required=True, type=Path, help="New local evaluation directory")
    parser.add_argument("--external-labels", type=Path, help="Optional reviewed external case JSONL")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")

    manifest_path = ARCHIVED / "data_manifest.json"
    dev_labels = ARCHIVED / "development_labels.json"
    acceptance_labels = ARCHIVED / "phase1-acceptance/frozen_labels.json"
    acceptance_path = PROJECT / "work_order_acceptance_protocol.json"
    acceptance = json.loads(acceptance_path.read_bytes())
    original = read_source(args.source)
    development = read_development_examples(args.source, manifest_path, dev_labels)
    legacy, legacy_pins, test_pool_size = load_panels(args.source, manifest_path, acceptance_labels, acceptance)
    confirmation = [*legacy["primary"], *legacy["diagnostics"]]
    if len(development) != 56 or len(legacy["primary"]) != 64 or len(legacy["diagnostics"]) != 16:
        raise ValueError("Archived development or regression counts differ")
    if args.external_labels:
        confirmation.extend(external_rows(args.external_labels, original))
    combined = [*development, *confirmation]
    if len(combined) != len({row[0] for row in combined}):
        raise ValueError("Duplicate identity within or across evaluation panels")

    shared = {
        "source_sha256": digest(args.source),
        "original_data_manifest_sha256": digest(manifest_path),
        "assembler_sha256": digest(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = {
        "development": write_panel(args.output / "development", development, {
            **shared, "development_label_sha256": digest(dev_labels),
        }),
        "confirmation": write_panel(args.output / "confirmation", confirmation, {
            **shared, "legacy_acceptance_protocol_sha256": digest(acceptance_path),
            "legacy_acceptance_labels_sha256": legacy_pins["labels_sha256"], "legacy_test_pool_size": test_pool_size,
            "external_labels_sha256": digest(args.external_labels) if args.external_labels else None,
            "external_overlap_comparison": "All original CSV rows and prior external rows. NFKC/casefold text, sorted tokens, or character-trigram Jaccard >= 0.75.",
        }),
    }
    print(json.dumps(receipts, ensure_ascii=True))


if __name__ == "__main__":
    main()
