"""Assemble public-source training offsets and clearly marked synthetic contrasts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from prepare_data import normalize, read_source
from work_order_judge import SPAN_FIELDS, validate_answers


PROJECT = Path(__file__).resolve().parent
ARCHIVED = PROJECT / "results/2026-12-02"
SYNTHETIC_FRAMES = (
    ("brake relay", "switches intermittently", "R741-62", "the brake relay"),
    ("pressure transducer", "indicates low pressure", "C513-09", "the pressure transducer"),
    ("travel motor", "runs unevenly", "9158-07", "the travel motor connector"),
    ("coolant pump", "leaks at the inlet", "Q6417", "the coolant pump seal"),
    ("ladder actuator", "stalls during travel", "M039-14", "the ladder actuator"),
    ("fan controller", "reports unstable speed", "5819", "the fan controller harness"),
    ("boom sensor", "gives no signal", "B71-29", "the boom sensor"),
    ("drive module", "drops communication", "D:7814", "the drive module plug"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_rows():
    for idx, (component, symptom, code, target) in enumerate(SYNTHETIC_FRAMES, 1):
        for observed in (True, False):
            for completed in (True, False):
                alarm = (
                    f"Logged fault code {code}." if observed
                    else f"Service reference {code}. Pending check for active alarms."
                )
                action = f"Replaced {target}" if completed else f"Replace {target} after inspection"
                if idx % 2:
                    text = f"{component} {symptom}. {alarm} {action}."
                else:
                    text = f"{component} {symptom}. {action}. {alarm}"
                fields = dict.fromkeys(SPAN_FIELDS)
                for field, fragment in (
                    ("component", component), ("symptom", symptom),
                    ("alarm_code", code if observed else None),
                    ("historical_action", action if completed else None),
                ):
                    if fragment is not None:
                        start = text.index(fragment)
                        fields[field] = [[start, start + len(fragment)]]
                yield {
                    "case_id": f"synthetic-{idx:02d}-{int(observed)}{int(completed)}",
                    "asset": f"SIM-{idx:02d}", "text": text, "fields": fields, "kind": "synthetic_contrast",
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = read_source(args.source)
    manifest_path = ARCHIVED / "data_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    splits = manifest["splits"]
    retained = {row["sample_id"]: row for row in splits["train"]}
    held_out = {row["normalized_sha256"] for name in ("dev", "test") for row in splits[name]}
    rows = []
    label_paths = (
        ARCHIVED / "component-pilot/training_labels.json", PROJECT / "work-order-release-action-labels.json",
    )
    for path in label_paths:
        payload = json.loads(path.read_bytes())
        if (payload["schema_version"] != 1 or payload["source_sha256"] != sha(args.source)
                or payload["data_manifest_sha256"] != sha(manifest_path)):
            raise ValueError("Training labels differ from the pinned source")
        for item in payload["samples"]:
            case_id = item["sample_id"]
            item_source, frozen = source[case_id], retained[case_id]
            text, asset = item_source["text"], item_source["asset"]
            digest = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
            if asset not in "ABC" or asset != item["asset"] or digest != frozen["normalized_sha256"] or digest in held_out:
                raise ValueError(f"Training row fails asset or held-out isolation: {case_id}")
            rows.append({"case_id": case_id, "asset": asset, "text": text, "fields": item["fields"], "kind": "nist_real"})
    rows.extend(synthetic_rows())
    if len(rows) != len({r["case_id"] for r in rows}) or len(rows) != len({normalize(r["text"]) for r in rows}):
        raise ValueError("Duplicate training ID or normalized text")
    for row in rows:
        validate_answers(row["text"], row["fields"])
    args.output.mkdir(parents=True, exist_ok=False)
    train = args.output / "train-local.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    by_kind = {
        name: {
            "samples": count,
            "positive_by_field": {field: sum(row["kind"] == name and row["fields"][field] is not None for row in rows)
                                  for field in SPAN_FIELDS},
        }
        for name, count in Counter(row["kind"] for row in rows).items()
    }
    receipt = {
        "source_sha256": sha(args.source), "original_data_manifest_sha256": sha(manifest_path),
        "label_file_sha256": {path.name: sha(path) for path in label_paths},
        "assembler_sha256": sha(Path(__file__)), "local_train_sha256": sha(train), "counts": by_kind,
    }
    (args.output / "data-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
