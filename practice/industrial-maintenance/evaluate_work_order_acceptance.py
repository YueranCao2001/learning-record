"""Evaluate a frozen phase-1 extraction policy on independent asset-E panels."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import component_context_router as router
import component_role_verifier as role_verifier
import evaluate_component_context_router as context_eval
import evaluate_component_role_verifier as development
import evaluate_component_verifier as v2_verifier
from evaluate_component_null import DAY, PILOT, adapter_receipt
from prepare_data import normalize, read_source
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    score_output, sha256, write_json,
)
from work_order_judge import parse_reply, validate_answers


ACCEPTANCE = DAY / "phase1-acceptance"
PRIMARY_SAMPLE_COUNT = 64
PRIMARY_SALT = "industrial-maintenance-phase1-acceptance-v1:"
PANELS = ("primary", "diagnostics")
FROZEN_THRESHOLDS = {
    "primary_min_schema_valid_rate": 0.95,
    "primary_min_source_grounded_rate": 0.90,
    "primary_min_whole_record_rate": 0.40,
    "primary_min_component_recall": 0.50,
    "primary_min_symptom_recall": 0.50,
    "min_alarm_positive_support": 3,
    "min_action_positive_support": 4,
    "min_alarm_recall": 0.50,
    "min_action_recall": 0.50,
}


def canonical_primary_ids(test_ids, salt=PRIMARY_SALT):
    ranked = sorted(test_ids, key=lambda key: (
        hashlib.sha256((salt + key).encode("utf-8")).digest(), key,
    ))
    return ranked[:PRIMARY_SAMPLE_COUNT]


def load_panels(source_path, manifest_path, labels_path, acceptance):
    pinned = {
        "source_sha256": sha256(source_path),
        "manifest_sha256": sha256(manifest_path),
        "labels_sha256": sha256(labels_path),
    }
    if any(acceptance.get(key) != digest for key, digest in pinned.items()):
        raise ValueError("Acceptance source, manifest, or label digest differs")
    if (
        acceptance["primary_sample_count"] != PRIMARY_SAMPLE_COUNT
        or acceptance["primary_salt"] != PRIMARY_SALT
    ):
        raise ValueError("Primary sampling policy differs from the frozen 64-row draw")
    manifest = json.loads(manifest_path.read_bytes())
    labels = json.loads(labels_path.read_bytes())
    if manifest["source"]["sha256"] != pinned["source_sha256"]:
        raise ValueError("Input CSV disagrees with the dataset manifest")
    records = read_source(source_path)
    retained = manifest["splits"]["test"]
    test = {row["sample_id"]: row for row in retained}
    prior = {row["sample_id"] for split in ("train", "dev") for row in manifest["splits"][split]}
    if len(retained) != len(test) or prior & test.keys() or any(row["asset"] != "E" for row in retained):
        raise ValueError("Acceptance pool must contain unique retained E records only")
    expected = canonical_primary_ids(test)
    if len(expected) != PRIMARY_SAMPLE_COUNT or [row["sample_id"] for row in labels["samples"]] != expected:
        raise ValueError("Frozen primary IDs do not match the independent hash-ranked draw")

    selected = set()
    normalized = set()
    panels = {}
    for panel, key in (("primary", "samples"), ("diagnostics", "diagnostics")):
        rows = []
        for label in labels[key]:
            sample_id = label["sample_id"]
            if sample_id not in test or sample_id in selected:
                raise ValueError("Expected disjoint retained test identities")
            record = records[sample_id]
            if label["asset"] != "E" or record["asset"] != "E" or test[sample_id]["source_row"] != record["source_row"]:
                raise ValueError("Frozen acceptance label does not refer to its asset-E source record")
            source_text = record["text"]
            normalized_text = normalize(source_text)
            normalized_digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
            if not normalized_text or normalized_digest != test[sample_id]["normalized_sha256"] or normalized_digest in normalized:
                raise ValueError("Expected unique acceptance text matching the retained test manifest")
            fields = label["fields"]
            validate_answers(source_text, fields)
            rows.append((sample_id, record["asset"], source_text, fields, panel))
            selected.add(sample_id)
            normalized.add(normalized_digest)
        if not rows:
            raise ValueError(f"Acceptance panel is empty: {panel}")
        panels[panel] = rows
    return panels, pinned, len(test)


def verify_development_receipt(path, acceptance, expected, local_artifacts):
    digest = sha256(path)
    if digest != acceptance["development_receipt_sha256"]:
        raise ValueError("Development receipt differs from the frozen acceptance protocol")
    report = json.loads(path.read_bytes())
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Acceptance model or data disagrees with the development receipt")
    checked = {key: sha256(file) for key, file in local_artifacts.items()}
    if any(report.get(key) != value for key, value in checked.items()):
        raise ValueError("The archived protocol, helper, or development artifact has changed")
    if report.get("advance_role_verified") is not True or report["archived_pilot_exact_scores"] != 216:
        raise ValueError("Expected the advanced role policy and its complete development replay")
    return report, digest, checked


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def meets(actual, threshold):
    return actual is not None and actual >= threshold


def acceptance_results(panels, policy):
    primary = panels["primary"]
    role = primary["role_verified"]
    primary_rates = {
        "primary_min_schema_valid_rate": divide(role["schema_valid"], role["samples"]),
        "primary_min_source_grounded_rate": divide(role["source_grounded"], role["samples"]),
        "primary_min_whole_record_rate": divide(role["whole_record_match"], role["samples"]),
        **{
            f"primary_min_{field}_recall": divide(
                role["fields"][field]["true_positive"], role["fields"][field]["gold_present"],
            ) for field in ("component", "symptom")
        },
    }
    pilot_pair = primary["pairs_vs_pilot"]["role_verified"]
    v2_pair = primary["pairs_vs_v2"]
    core_checks = {
        **{key: meets(actual, policy[key]) for key, actual in primary_rates.items()},
        "primary_component_fp_below_pilot": pilot_pair["replacement_false_positives"] < pilot_pair["pilot_false_positives"],
        "primary_component_fp_no_worse_than_v2": v2_pair["replacement_false_positives"] <= v2_pair["pilot_false_positives"],
        "primary_whole_record_no_worse_than_pilot": role["whole_record_match"] >= primary["pilot"]["whole_record_match"],
        "primary_grounded_no_worse_than_pilot": role["source_grounded"] >= primary["pilot"]["source_grounded"],
        "all_pilot_component_hits_preserved": all(
            panel["pairs_vs_pilot"]["role_verified"]["positive_regressions"] == 0
            for panel in panels.values()
        ),
    }
    publication_checks = {}
    publication_fields = {}
    for name, field in (("alarm", "alarm_code"), ("action", "historical_action")):
        support = sum(panel["role_verified"]["fields"][field]["gold_present"] for panel in panels.values())
        hits = sum(panel["role_verified"]["fields"][field]["true_positive"] for panel in panels.values())
        recall = divide(hits, support)
        publication_fields[field] = {"positive_support": support, "true_positive": hits, "recall": recall}
        publication_checks[f"min_{name}_positive_support"] = support >= policy[f"min_{name}_positive_support"]
        publication_checks[f"min_{name}_recall"] = meets(recall, policy[f"min_{name}_recall"])
    accepted = all(core_checks.values())
    return {
        "primary_rates": primary_rates,
        "panel_coverage": {
            name: {
                "samples": panel["role_verified"]["samples"],
                "positive_fields": {
                    field: stats["gold_present"] for field, stats in panel["role_verified"]["fields"].items()
                },
            } for name, panel in panels.items()
        },
        "acceptance_checks": core_checks,
        "accepted_role_verified": accepted,
        "publication_fields": publication_fields,
        "publication_checks": publication_checks,
        "release_eligible": accepted and all(publication_checks.values()),
    }


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    model_protocol_path = MODEL_PROJECT / "protocol.json"
    acceptance_path = PROJECT / "work_order_acceptance_protocol.json"
    contract_path = PROJECT / "contract.json"
    role_protocol_path = PROJECT / "component_role_protocol.json"
    context_protocol_path = PROJECT / "component_context_protocol.json"
    v2_protocol_path = PROJECT / "component_verifier_protocol.json"
    receipt_path = development.ROLE / "role-summary.json"
    training_labels = PILOT / "training_labels.json"
    manifest = DAY / "data_manifest.json"
    labels = ACCEPTANCE / "frozen_labels.json"
    acceptance = json.loads(acceptance_path.read_bytes())
    if any(acceptance["policy"].get(key) != value for key, value in FROZEN_THRESHOLDS.items()):
        raise ValueError("Acceptance thresholds differ from the frozen policy")
    protocol = json.loads(model_protocol_path.read_bytes())
    panels, input_digests, test_pool_count = load_panels(args.source, manifest, labels, acceptance)
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": input_digests["source_sha256"],
        "data_manifest_sha256": input_digests["manifest_sha256"],
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    receipt, receipt_digest, dependencies = verify_development_receipt(receipt_path, acceptance, expected, {
        "experiment_sha256": role_protocol_path,
        "runner_sha256": Path(development.__file__),
        "role_verifier_sha256": Path(role_verifier.__file__),
        "router_sha256": Path(router.__file__),
        "context_protocol_sha256": context_protocol_path,
        "v2_verifier_protocol_sha256": v2_protocol_path,
        "v2_verifier_runner_sha256": Path(v2_verifier.__file__),
        "prior_comparison_sha256": context_eval.CONTEXT / "router-summary.json",
        "archived_paired_scores_sha256": context_eval.CONTEXT / "paired-scores.jsonl",
        "paired_scores_sha256": development.ROLE / "paired-scores.jsonl",
        "verifier_probes_sha256": development.ROLE / "verifier-probes.jsonl",
        "pilot_training_labels_sha256": training_labels,
    })
    pilot, pilot_digest = adapter_receipt(args.pilot, training_labels, expected)
    if pilot["adapter_sha256"] != receipt["pilot_adapter_sha256"] or pilot_digest != receipt["pilot_training_report_sha256"]:
        raise ValueError("Pilot adapter or training receipt differs from the frozen development candidate")
    decoding = receipt["pilot_decoding"]
    baseline_path = DAY / "baseline_summary.json"
    baseline = json.loads(baseline_path.read_bytes())
    shared_code = {
        name: sha256(directory / name) for directory, names in (
            (PROJECT, ("run_extraction_baseline.py", "work_order_judge.py", "prepare_data.py")),
            (MODEL_PROJECT, ("run_baseline.py", "run_qlora_smoke.py")),
        ) for name in names
    }
    if (
        any(baseline.get(key) != value for key, value in expected.items())
        or shared_code != baseline["code_sha256"]
        or decoding != receipt["verifier_decoding"] or decoding != baseline["decoding"]
        or receipt["quantization"] != protocol["quantization"]
    ):
        raise ValueError("Shared code, decoder, or quantization differs from the archived operational policy")

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    model_metadata = acceptance.get("model_metadata_sha256", {})
    if any(Path(name).name != name or sha256(snapshot / name) != digest
           for name, digest in model_metadata.items()):
        raise ValueError("Cached model metadata differs from the frozen acceptance protocol")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    pilot_prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {name: list(encode_examples(tokenizer, examples, pilot_prompt))
               for name, examples in panels.items()}

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    model.eval().requires_grad_(False)
    if model.get_model_status().active_adapters != ["pilot"]:
        raise RuntimeError("Wrong PEFT adapter active")

    def generate_checked(batch, budget):
        if not batch:
            return [], 0.0
        if any(len(row[2]) + decoding["max_new_tokens"] > budget for row in batch):
            raise ValueError("Acceptance input exceeds the frozen sequence budget")
        torch.cuda.synchronize()
        started = time.perf_counter()
        replies = list(generate_replies(model, tokenizer, batch, config, decoding))
        torch.cuda.synchronize()
        if [reply["sample_id"] for reply in replies] != [row[0] for row in batch]:
            raise RuntimeError("Unexpected acceptance reply identity or order")
        return replies, round(time.perf_counter() - started, 3)

    pilot_outputs, durations = {}, {name: {} for name in PANELS}
    with torch.inference_mode():
        for name, batch in batches.items():
            pilot_outputs[name], durations[name]["pilot"] = generate_checked(batch, 512)
    pilot_scores = {name: [score_output(output, example) for output, example in zip(
        pilot_outputs[name], examples, strict=True,
    )] for name, examples in panels.items()}
    role = json.loads(role_protocol_path.read_bytes())
    v2 = json.loads(v2_protocol_path.read_bytes())
    context = json.loads(context_protocol_path.read_bytes())
    rules = {**v2["trigger"], "fluid_terms": set(map(v2_verifier.normalized_term, v2["trigger"]["fluid_terms"]))}
    triggers, routed = {}, {name: [] for name in PANELS}
    for name, examples in panels.items():
        for row, output, example in zip(pilot_scores[name], pilot_outputs[name], examples, strict=True):
            if row["schema_valid"]:
                candidate = parse_reply(output["raw_reply"])["component"]
                _, trigger = router.component_routes(candidate, example[2], rules, context["context_rules"])
                if trigger is not None:
                    triggers[row["sample_id"]] = trigger
                    routed[name].append((example, candidate))
    prompts = {"v2": v2["verifier_system_prompt"], "role": role["role_system_prompt"]}
    budgets = receipt["verifier_sequence_budgets"]
    if budgets != {"v2": 512, "role": role["verifier_sequence_budget"]}:
        raise ValueError("Verifier budgets differ from the archived policy")

    verifier_outputs = {name: {} for name in PANELS}
    with torch.inference_mode(), model.disable_adapter():
        if model.get_model_status().enabled is not False:
            raise RuntimeError("Verifiers require the bare base model")
        for name, examples in routed.items():
            for kind, prompt in prompts.items():
                batch = [v2_verifier.encode_verification(tokenizer, prompt, example, candidate)
                         for example, candidate in examples]
                outputs, durations[name][kind] = generate_checked(batch, budgets[kind])
                verifier_outputs[name][kind] = {row["sample_id"]: row for row in outputs}

    compared = {
        name: [development.compare_operational(
            row, output, example, verifier_outputs[name]["v2"].get(example[0]),
            verifier_outputs[name]["role"].get(example[0]), triggers.get(example[0]),
        ) for row, output, example in zip(pilot_scores[name], pilot_outputs[name], examples, strict=True)]
        for name, examples in panels.items()
    }
    metrics = {name: development.cohort_summary(rows) for name, rows in compared.items()}
    decision = acceptance_results(metrics, acceptance["policy"])
    args.output.mkdir(parents=True, exist_ok=False)
    paired = args.output / "paired-scores.jsonl"
    write_rows(paired, (
        {"panel": name, "sample_id": row["pilot"]["sample_id"], **row}
        for name, rows in compared.items() for row in rows
    ))
    report = {
        **expected,
        **input_digests,
        "experiment_sha256": sha256(acceptance_path),
        "runner_sha256": sha256(Path(__file__)),
        "development_receipt_sha256": receipt_digest,
        "development_artifacts_sha256": dependencies,
        "baseline_summary_sha256": sha256(baseline_path),
        "shared_code_sha256": shared_code,
        "pilot_training_report_sha256": pilot_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"],
        "base_model_weights_sha256": protocol["weights_sha256"],
        "model_metadata_sha256": model_metadata,
        "test_pool_count": test_pool_count,
        "primary_sample_count": PRIMARY_SAMPLE_COUNT,
        "primary_salt": PRIMARY_SALT,
        "paired_scores_sha256": sha256(paired),
        "quantization": protocol["quantization"],
        "pilot_decoding": decoding,
        "verifier_decoding": decoding,
        "verifier_sequence_budgets": budgets,
        "gpu": torch.cuda.get_device_name(0),
        "generation_seconds": durations,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "panels": metrics,
        "policy": acceptance["policy"],
        **decision,
    }
    write_json(args.output / "acceptance-summary.json", report)
    print(json.dumps({
        "checks": decision["acceptance_checks"], "accepted": decision["accepted_role_verified"],
        "publication_checks": decision["publication_checks"], "release_eligible": decision["release_eligible"],
    }), flush=True)


if __name__ == "__main__":
    main()
