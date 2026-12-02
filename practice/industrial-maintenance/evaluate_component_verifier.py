"""Evaluate selective literal checks on frozen work-order pilot predictions."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from evaluate_component_hard_boundary import HARD, read_jsonl
from evaluate_component_null import ABLATION, DAY, PILOT, adapter_receipt, component_pair, verify_fresh_text
from evaluate_component_paired_context import PAIRED
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)
from work_order_judge import _reject_non_json_literal, _unique_object, parse_reply


VERIFIER = DAY / "component-verifier"
CONDITIONS = ("pilot", "shape_only", "verified")
ARCHIVED = ("replay", "prior_fresh", "hard", "holdback")
VERDICTS = ("no_named_part", "named_part", "unclear")
TOKEN_FIELDS = ("prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")


def normalized_term(value):
    return " ".join(value.casefold().split())


def component_trigger(candidate, source, rules):
    if not candidate or candidate not in source:
        return None
    if re.fullmatch(rules["compact_identifier_regex"], candidate):
        return "compact_identifier"
    if re.fullmatch(rules["digits_regex"], candidate):
        return "digits"
    if normalized_term(candidate) in rules["fluid_terms"]:
        return "fluid_term"
    return None


def verifier_status(raw, candidate, source):
    try:
        result = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_non_json_literal)
    except (ValueError, RecursionError):
        result = None
    if (
        not isinstance(result, dict) or result.keys() != {"verdict", "evidence"}
        or result["verdict"] not in VERDICTS
        or (result["evidence"] is not None and not isinstance(result["evidence"], str))
    ):
        return {
            "schema_valid": False, "verdict": None,
            "evidence_status": "not_checked", "disposition": "preserve_invalid_schema",
        }
    verdict, evidence = result["verdict"], result["evidence"]
    if verdict == "unclear":
        evidence_status = "expected_null" if evidence is None else "unexpected_evidence"
        disposition = "preserve_unclear" if evidence is None else "preserve_invalid_evidence"
    elif evidence != candidate or not evidence or evidence not in source:
        evidence_status = "candidate_mismatch" if evidence and evidence in source else "not_literal_source"
        disposition = "preserve_invalid_evidence"
    else:
        evidence_status = "exact_candidate"
        disposition = "clear" if verdict == "no_named_part" else "preserve_named_part"
    return {"schema_valid": True, "verdict": verdict, "evidence_status": evidence_status, "disposition": disposition}


def encode_verification(tokenizer, prompt, example, candidate):
    sample_id, asset, source, _, _ = example
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({"asset": asset, "text": source, "candidate": candidate}, ensure_ascii=False)},
    ]
    return sample_id, None, tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def validate_cohorts(cohorts):
    if tuple(len(cohorts[name]) for name in ARCHIVED) != (56, 40, 32, 24):
        raise ValueError("Expected all 152 archived development rows")
    previous = [row for name in ARCHIVED for row in cohorts[name]]
    fresh = cohorts["fresh"]
    ids = [row[0] for row in previous + fresh]
    if len(ids) != len(set(ids)):
        raise ValueError("Development cohort IDs must be disjoint")
    if any(row[1] != "D" for row in previous + fresh):
        raise ValueError("Only asset-D development rows may be evaluated")
    positives = sum(row[3]["component"] is not None for row in fresh)
    if not fresh or 2 * positives != len(fresh):
        raise ValueError("Expected a balanced fresh component panel")
    verify_fresh_text(previous, fresh)


def compare(row, output, example, verification, trigger):
    if trigger is None:
        return {
            "pilot": row, "shape_only": row, "verified": row, "trigger": None,
            "verifier": {
                "schema_valid": None, "verdict": None, "evidence_status": "not_checked",
                "disposition": "not_triggered", **dict.fromkeys(TOKEN_FIELDS),
            },
        }
    parsed = parse_reply(output["raw_reply"])
    checked = verifier_status(verification["raw_reply"], parsed["component"], example[2])
    shape = score_output({
        **output, "raw_reply": json.dumps({**parsed, "component": None}, ensure_ascii=False),
    }, example)
    return {
        "pilot": row, "shape_only": shape, "verified": shape if checked["disposition"] == "clear" else row,
        "trigger": trigger, "verifier": {**checked, **{key: verification[key] for key in TOKEN_FIELDS}},
    }


def measurements(rows):
    by_trigger = Counter(row["trigger"] for row in rows if row["trigger"] is not None)
    dispositions = Counter(row["verifier"]["disposition"] for row in rows)
    return {
        "trigger_count": sum(by_trigger.values()), "triggers_by_type": dict(sorted(by_trigger.items())),
        "accepted_clears": dispositions["clear"], "abstentions": dispositions["preserve_unclear"],
        "named_part_preserved": dispositions["preserve_named_part"],
        "schema_failures": dispositions["preserve_invalid_schema"],
        "evidence_failures": dispositions["preserve_invalid_evidence"],
        "dispositions": dict(sorted(dispositions.items())),
        "evidence_statuses": dict(sorted(Counter(row["verifier"]["evidence_status"] for row in rows).items())),
        "pilot_prompt_tokens": sum(row["pilot"]["prompt_tokens"] for row in rows),
        "pilot_reply_tokens": sum(row["pilot"]["reply_tokens"] for row in rows),
        "pilot_finish_tokens": sum(row["pilot"]["finish_token_id"] is not None for row in rows),
        "verifier_prompt_tokens": sum(row["verifier"]["prompt_tokens"] or 0 for row in rows),
        "verifier_reply_tokens": sum(row["verifier"]["reply_tokens"] or 0 for row in rows),
        "verifier_finish_tokens": sum(row["verifier"]["finish_token_id"] is not None for row in rows),
    }


def cohort_summary(rows):
    scores = {name: [row[name] for row in rows] for name in CONDITIONS}
    return {
        **{name: summarize(group) for name, group in scores.items()},
        "pairs_vs_pilot": {name: component_pair(scores["pilot"], scores[name]) for name in CONDITIONS[1:]},
        "measurements": measurements(rows),
    }


def advancement_checks(cohorts):
    fresh = cohorts["fresh"]
    pair = fresh["pairs_vs_pilot"]["verified"]
    return {
        "fresh_component_false_positives_decrease": pair["replacement_false_positives"] < pair["pilot_false_positives"],
        "fresh_valid_component_nulls_increase": pair["replacement_valid_nulls"] > pair["pilot_valid_nulls"],
        "fresh_component_positive_regressions_zero": pair["positive_regressions"] == 0,
        "fresh_source_grounded_rows_preserved": fresh["verified"]["source_grounded"] >= fresh["pilot"]["source_grounded"],
        "archived_component_positive_regressions_zero": all(
            cohorts[name]["pairs_vs_pilot"]["verified"]["positive_regressions"] == 0 for name in ARCHIVED
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    manifest_path = DAY / "data_manifest.json"
    model_protocol_path = MODEL_PROJECT / "protocol.json"
    contract_path = PROJECT / "contract.json"
    experiment_path = PROJECT / "component_verifier_protocol.json"
    prior_path = PAIRED / "paired-context-summary.json"
    archive = PAIRED / "paired-scores.jsonl"
    protocol = json.loads(model_protocol_path.read_bytes())
    experiment = json.loads(experiment_path.read_bytes())
    prior = json.loads(prior_path.read_bytes())
    baseline = json.loads((DAY / "baseline_summary.json").read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest_path),
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    if (
        any(prior.get(key) != value for key, value in expected.items())
        or prior["decoding"] != baseline["decoding"] or prior["quantization"] != protocol["quantization"]
    ):
        raise ValueError("Inputs differ from the archived pilot comparison")
    training_labels = PILOT / "training_labels.json"
    pilot, pilot_digest = adapter_receipt(args.pilot, training_labels, expected)
    if pilot["adapter_sha256"] != prior["adapter_sha256"]["pilot"]:
        raise ValueError("Pilot weights differ from the archived control")
    labels = {
        "replay": DAY / "development_labels.json", "prior_fresh": ABLATION / "fresh_dev_labels.json",
        "hard": HARD / "hard_dev_labels.json", "holdback": PAIRED / "holdback_dev_labels.json",
        "fresh": VERIFIER / "fresh_labels.json",
    }
    label_hashes = {key: sha256(path) for key, path in labels.items()}
    if {key: label_hashes[key] for key in ARCHIVED} != prior["cohort_labels_sha256"]:
        raise ValueError("Archived development label hashes differ")
    cohorts = {key: read_development_examples(args.source, manifest_path, path) for key, path in labels.items()}
    validate_cohorts(cohorts)
    archive_digest = sha256(archive)
    if archive_digest != prior["paired_scores_sha256"]:
        raise ValueError("Archived prediction hash differs")
    archived_rows = read_jsonl(archive)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    decoding = prior["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"], cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {key: list(encode_examples(tokenizer, examples, prompt)) for key, examples in cohorts.items()}
    if any(len(row[2]) + decoding["max_new_tokens"] > 512 for batch in batches.values() for row in batch):
        raise ValueError("Pilot input exceeds the original 512-token budget")

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    model.eval().requires_grad_(False)
    if model.get_model_status().active_adapters != ["pilot"]:
        raise RuntimeError("Wrong PEFT adapter active")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        pilot_outputs = {key: list(generate_replies(model, tokenizer, batch, config, decoding))
                         for key, batch in batches.items()}
    torch.cuda.synchronize()
    pilot_seconds = round(time.perf_counter() - started, 3)
    pilot_scores = {key: [score_output(output, example) for output, example in zip(
        pilot_outputs[key], examples, strict=True,
    )] for key, examples in cohorts.items()}
    expected_rows = [(name, score) for name in ARCHIVED for score in pilot_scores[name]]
    if [(row["cohort"], row["pilot"]) for row in archived_rows] != expected_rows:
        raise RuntimeError("Pilot did not reproduce all archived row scores")

    rules = {**experiment["trigger"], "fluid_terms": set(map(normalized_term, experiment["trigger"]["fluid_terms"]))}
    triggers = {}
    verification_inputs = []
    for key, examples in cohorts.items():
        for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True):
            if row["schema_valid"]:
                candidate = parse_reply(output["raw_reply"])["component"]
                trigger = component_trigger(candidate, example[2], rules)
                if trigger is not None:
                    triggers[row["sample_id"]] = trigger
                    verification_inputs.append(encode_verification(
                        tokenizer, experiment["verifier_system_prompt"], example, candidate,
                    ))
    verifier_seconds = 0.0
    verifier_outputs = {}
    if verification_inputs:
        if any(len(row[2]) + decoding["max_new_tokens"] > 512 for row in verification_inputs):
            raise ValueError("Verifier input exceeds the 512-token experiment budget")
        with torch.inference_mode(), model.disable_adapter():
            if model.get_model_status().enabled is not False:
                raise RuntimeError("Verifier requires the bare base model")
            torch.cuda.synchronize()
            started = time.perf_counter()
            verifier_outputs = {row["sample_id"]: row for row in generate_replies(
                model, tokenizer, verification_inputs, config, decoding,
            )}
            torch.cuda.synchronize()
            verifier_seconds = round(time.perf_counter() - started, 3)
    if verifier_outputs.keys() != triggers.keys():
        raise RuntimeError("Verifier outputs do not match triggered rows")

    compared = {
        key: [compare(row, output, example, verifier_outputs.get(example[0]), triggers.get(example[0]))
              for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True)]
        for key, examples in cohorts.items()
    }
    metrics = {key: cohort_summary(rows) for key, rows in compared.items()}
    checks = advancement_checks(metrics)
    if checks.keys() != experiment["advancement_checks"].keys():
        raise ValueError("Evaluation checks differ from the frozen experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    scored_path = args.output / "paired-scores.jsonl"
    with scored_path.open("x", encoding="utf-8", newline="\n") as stream:
        for cohort, rows in compared.items():
            for row in rows:
                stream.write(json.dumps({
                    "cohort": cohort, "sample_id": row["pilot"]["sample_id"], **row,
                }, separators=(",", ":")) + "\n")
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path),
        "runner_sha256": sha256(Path(__file__)),
        "prior_comparison_sha256": sha256(prior_path),
        "archived_paired_scores_sha256": archive_digest,
        "cohort_labels_sha256": label_hashes,
        "pilot_training_labels_sha256": sha256(training_labels),
        "pilot_training_report_sha256": pilot_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"],
        "archived_pilot_exact_scores": len(expected_rows),
        "quantization": protocol["quantization"],
        "pilot_decoding": decoding,
        "verifier_decoding": decoding,
        "gpu": torch.cuda.get_device_name(0),
        "paired_scores_sha256": sha256(scored_path),
        "generation_seconds": {"pilot": pilot_seconds, "verifier": verifier_seconds},
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "measurements": measurements([row for rows in compared.values() for row in rows]),
        "cohorts": metrics,
        "advancement_checks": checks,
        "advance_verified": all(checks.values()),
    }
    write_json(args.output / "verifier-summary.json", report)
    print(json.dumps({"measurements": report["measurements"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
