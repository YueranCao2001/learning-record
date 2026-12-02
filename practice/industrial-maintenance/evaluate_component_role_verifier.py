"""Compare bare-model verifiers under a frozen work-order component router."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import component_context_router as router
import component_role_verifier as role_verifier
import evaluate_component_context_router as context_eval
import evaluate_component_verifier as v2_verifier
from evaluate_component_hard_boundary import HARD, read_jsonl
from evaluate_component_null import ABLATION, DAY, PILOT, adapter_receipt, component_pair, verify_fresh_text
from evaluate_component_paired_context import PAIRED
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)
from work_order_judge import parse_reply


ROLE = DAY / "component-role-verifier"
ARCHIVED = (*context_eval.ARCHIVED, "context_fresh")
CONDITIONS = ("pilot", "v2_verified", "role_verified")
VERIFIERS = ("v2", "role")
PROBE_ROLES = ("component", "identifier", "location", "measurement", "material", "function")


def archived_name(name):
    return "context_fresh" if name == "fresh" else name


def validate_cohorts(cohorts):
    if tuple(len(cohorts[key]) for key in (*ARCHIVED, "fresh")) != (56, 40, 32, 24, 32, 32, 32):
        raise ValueError("Expected 216 archived and 32 new D development records")
    previous = [row for key in ARCHIVED for row in cohorts[key]]
    fresh = cohorts["fresh"]
    ids = [row[0] for row in previous + fresh]
    if len(ids) != len(set(ids)) or any(row[1] != "D" for row in previous + fresh):
        raise ValueError("Expected disjoint asset-D-only development labels")
    if sum(row[3]["component"] is not None for row in fresh) != 16:
        raise ValueError("Expected 16 component-positive and 16 component-null records")
    verify_fresh_text(previous, fresh)


def direct_probes(path, fresh):
    rows = json.loads(path.read_bytes())["verifier_probes"]
    examples = {row[0]: row for row in fresh}
    if len(rows) != len(fresh) or {row["sample_id"] for row in rows} != examples.keys():
        raise ValueError("Expected one direct verifier probe per fresh record")
    probes = []
    for probe in rows:
        example = examples[probe["sample_id"]]
        expected = "keep" if example[3]["component"] is not None else "clear"
        if probe["expected_action"] != expected:
            raise ValueError("Probe action differs from its annotated component polarity")
        start, end = probe["candidate_span"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(example[2]):
            raise ValueError("Direct probe candidate must be a valid literal source span")
        if expected == "keep" and [start, end] not in example[3]["component"]:
            raise ValueError("Direct keep candidate must match an accepted annotated component span")
        candidate = example[2][start:end]
        if (
            not candidate.strip()
            or probe["role"] not in PROBE_ROLES
            or (probe["role"] == "component") != (expected == "keep")
        ):
            raise ValueError("Direct probe requires a nonblank candidate and an action-compatible role")
        probes.append((probe, example, candidate))
    return probes


def token_trace(status, output):
    return {**status, **{key: output[key] for key in v2_verifier.TOKEN_FIELDS}}


def compare_operational(row, output, example, v2_output, role_output, trigger):
    old = v2_verifier.compare(row, output, example, v2_output, trigger)
    if trigger is None:
        role_trace = old["verifier"]
    else:
        candidate = parse_reply(output["raw_reply"])["component"]
        role_trace = token_trace(
            role_verifier.role_verifier_status(role_output["raw_reply"], candidate, example[2]), role_output,
        )
    return {
        "pilot": row,
        "v2_verified": old["verified"],
        "role_verified": old["shape_only"] if role_trace["disposition"] == "clear" else row,
        "context_trigger": trigger,
        "v2_verifier": old["verifier"],
        "role_verifier": role_trace,
    }


def score_direct(probes, responses):
    results = []
    for meta, example, candidate in probes:
        sample_id = meta["sample_id"]
        expected = meta["expected_action"]
        traces = {}
        for name, checker in (
            ("v2", v2_verifier.verifier_status), ("role", role_verifier.role_verifier_status),
        ):
            output = responses[name][sample_id]
            trace = token_trace(checker(output["raw_reply"], candidate, example[2]), output)
            action = "clear" if trace["disposition"] == "clear" else "keep"
            traces[name] = {
                **trace,
                "action": action,
                "action_correct": action == expected,
                "affirmative_keep": expected == "keep" and trace["disposition"] == "preserve_named_part",
            }
        results.append({
            "sample_id": sample_id, "candidate_span": meta["candidate_span"],
            "expected_action": expected, "gold_role": meta["role"],
            "whole_candidate_occurrences": len(role_verifier.whole_candidate_matches(candidate, example[2])),
            **traces,
        })
    return results


def trace_measurements(traces):
    dispositions = Counter(trace["disposition"] for trace in traces)
    return {
        "generation_rows": len(traces),
        "accepted_clears": dispositions["clear"],
        "named_part_preserved": dispositions["preserve_named_part"],
        "abstentions": dispositions["preserve_unclear"],
        "schema_failures": dispositions["preserve_invalid_schema"],
        "evidence_failures": dispositions["preserve_invalid_evidence"],
        "dispositions": dict(sorted(dispositions.items())),
        "evidence_statuses": dict(sorted(Counter(trace["evidence_status"] for trace in traces).items())),
        "prompt_tokens": sum(trace["prompt_tokens"] for trace in traces),
        "reply_tokens": sum(trace["reply_tokens"] for trace in traces),
        "finish_tokens": sum(trace["finish_token_id"] is not None for trace in traces),
    }


def operational_measurements(rows):
    triggered = [row for row in rows if row["context_trigger"] is not None]
    measurements = {
        "trigger_count": len(triggered),
        "triggered_by_type": dict(sorted(Counter(row["context_trigger"] for row in triggered).items())),
        "triggered_gold_false_positives": sum(
            not row["pilot"]["gold_present"]["component"] and row["pilot"]["prediction_present"]["component"]
            for row in triggered
        ),
    }
    for name in VERIFIERS:
        key = f"{name}_verifier"
        measurements[name] = {
            **trace_measurements([row[key] for row in triggered]),
            "matched_true_positives_preserved_named_part": sum(
                row["pilot"]["gold_present"]["component"] and row["pilot"]["fields_match"]["component"]
                and row[key]["disposition"] == "preserve_named_part"
                and row[f"{name}_verified"]["fields_match"]["component"] for row in triggered
            ),
        }
    return measurements


def cohort_summary(rows):
    scores = {name: [row[name] for row in rows] for name in CONDITIONS}
    return {
        **{name: summarize(group) for name, group in scores.items()},
        "pairs_vs_pilot": {name: component_pair(scores["pilot"], scores[name]) for name in CONDITIONS[1:]},
        "pairs_vs_v2": component_pair(scores["v2_verified"], scores["role_verified"]),
        "measurements": operational_measurements(rows),
    }


def diagnostic_summary(rows):
    def count(group):
        return {
            "count": len(group),
            "unique_whole_candidate_rows": sum(row["whole_candidate_occurrences"] == 1 for row in group),
            "expected_actions": dict(sorted(Counter(row["expected_action"] for row in group).items())),
            **{name: {
                **trace_measurements([row[name] for row in group]),
                "actions_correct": sum(row[name]["action_correct"] for row in group),
                "clears_correct": sum(row["expected_action"] == "clear" and row[name]["action_correct"] for row in group),
                "keeps_correct": sum(row["expected_action"] == "keep" and row[name]["action_correct"] for row in group),
                "affirmative_keeps": sum(row[name]["affirmative_keep"] for row in group),
            } for name in VERIFIERS},
        }

    return {
        **count(rows),
        "by_role": {role: count([row for row in rows if row["gold_role"] == role])
                    for role in sorted({row["gold_role"] for row in rows})},
    }


def advancement_checks(cohorts, diagnostic):
    fresh = cohorts["fresh"]
    pair = fresh["pairs_vs_v2"]
    return {
        "fresh_operational_false_positives_below_v2": (
            pair["replacement_false_positives"] < pair["pilot_false_positives"]
        ),
        "fresh_operational_positive_regressions_zero": fresh["pairs_vs_pilot"]["role_verified"]["positive_regressions"] == 0,
        "archived_operational_positive_regressions_zero": all(
            cohorts[key]["pairs_vs_pilot"]["role_verified"]["positive_regressions"] == 0 for key in ARCHIVED
        ),
        "fresh_operational_source_grounded_preserved": (
            fresh["role_verified"]["source_grounded"] >= fresh["pilot"]["source_grounded"]
        ),
        "direct_null_correct_clears_increase": diagnostic["role"]["clears_correct"] > diagnostic["v2"]["clears_correct"],
        "direct_named_part_wrong_clears_zero": diagnostic["role"]["keeps_correct"] == diagnostic["expected_actions"]["keep"],
        "direct_affirmative_named_part_evidence_observed": diagnostic["role"]["affirmative_keeps"] > 0,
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

    manifest = DAY / "data_manifest.json"
    model_protocol = MODEL_PROJECT / "protocol.json"
    contract = PROJECT / "contract.json"
    experiment_path = PROJECT / "component_role_protocol.json"
    context_protocol = PROJECT / "component_context_protocol.json"
    v2_protocol = PROJECT / "component_verifier_protocol.json"
    prior_path = context_eval.CONTEXT / "router-summary.json"
    archive = context_eval.CONTEXT / "paired-scores.jsonl"
    protocol = json.loads(model_protocol.read_bytes())
    experiment = json.loads(experiment_path.read_bytes())
    context = json.loads(context_protocol.read_bytes())
    v2 = json.loads(v2_protocol.read_bytes())
    prior = json.loads(prior_path.read_bytes())
    baseline = json.loads((DAY / "baseline_summary.json").read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest),
        "contract_sha256": sha256(contract), "base_protocol_sha256": sha256(model_protocol),
    }
    if (
        any(prior.get(key) != value for key, value in expected.items())
        or prior["pilot_decoding"] != baseline["decoding"] or prior["quantization"] != protocol["quantization"]
        or prior["verifier_decoding"] != prior["pilot_decoding"]
        or prior["experiment_sha256"] != sha256(context_protocol)
        or prior["runner_sha256"] != sha256(Path(context_eval.__file__))
        or prior["router_sha256"] != sha256(Path(router.__file__))
        or prior["verifier_protocol_sha256"] != sha256(v2_protocol)
        or prior["verifier_runner_sha256"] != sha256(Path(v2_verifier.__file__))
    ):
        raise ValueError("Inputs differ from the archived pilot or V2 router and verifier")
    training_labels = PILOT / "training_labels.json"
    pilot, pilot_digest = adapter_receipt(args.pilot, training_labels, expected)
    if pilot["adapter_sha256"] != prior["pilot_adapter_sha256"]:
        raise ValueError("Pilot weights differ from the archived control")

    labels = {
        "replay": DAY / "development_labels.json", "prior_fresh": ABLATION / "fresh_dev_labels.json",
        "hard": HARD / "hard_dev_labels.json", "holdback": PAIRED / "holdback_dev_labels.json",
        "verifier_fresh": v2_verifier.VERIFIER / "fresh_labels.json",
        "context_fresh": context_eval.CONTEXT / "fresh_labels.json", "fresh": ROLE / "fresh_labels.json",
    }
    label_hashes = {key: sha256(path) for key, path in labels.items()}
    if {key: label_hashes[key] for key in ARCHIVED} != {
        archived_name(key): digest for key, digest in prior["cohort_labels_sha256"].items()
    }:
        raise ValueError("Archived development label hashes differ")
    cohorts = {key: read_development_examples(args.source, manifest, path) for key, path in labels.items()}
    validate_cohorts(cohorts)
    probes = direct_probes(labels["fresh"], cohorts["fresh"])
    archive_digest = sha256(archive)
    if archive_digest != prior["paired_scores_sha256"]:
        raise ValueError("Archived prediction hash differs")
    archived_rows = read_jsonl(archive)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    decoding = prior["pilot_decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    pilot_prompt = json.loads(contract.read_bytes())["system_prompt"]
    batches = {key: list(encode_examples(tokenizer, examples, pilot_prompt)) for key, examples in cohorts.items()}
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
    durations = {"pilot": round(time.perf_counter() - started, 3)}
    pilot_scores = {key: [score_output(output, example) for output, example in zip(
        pilot_outputs[key], examples, strict=True,
    )] for key, examples in cohorts.items()}
    expected_rows = [(name, score) for name in ARCHIVED for score in pilot_scores[name]]
    if [(archived_name(row["cohort"]), row["pilot"]) for row in archived_rows] != expected_rows:
        raise RuntimeError("Pilot did not reproduce all archived row scores")

    original_rules = {**v2["trigger"], "fluid_terms": set(map(v2_verifier.normalized_term, v2["trigger"]["fluid_terms"]))}
    triggers = {}
    operational = {"archived": [], "fresh": []}
    for key, examples in cohorts.items():
        for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True):
            if row["schema_valid"]:
                candidate = parse_reply(output["raw_reply"])["component"]
                _, trigger = router.component_routes(candidate, example[2], original_rules, context["context_rules"])
                if trigger is not None:
                    triggers[row["sample_id"]] = trigger
                    group = "fresh" if key == "fresh" else "archived"
                    operational[group].append((example, candidate))
    if any(row["context_trigger"] != triggers.get(row["sample_id"]) for row in archived_rows):
        raise RuntimeError("V2 trigger did not reproduce all archived rows")

    prompts = {"v2": v2["verifier_system_prompt"], "role": experiment["role_system_prompt"]}
    budgets = {"v2": 512, "role": experiment.get("verifier_sequence_budget", 512)}
    inputs_by_scope = {
        "operational": tuple(operational.values()),
        "diagnostic": ([(example, candidate) for _, example, candidate in probes],),
    }
    responses = {scope: {} for scope in inputs_by_scope}
    with torch.inference_mode(), model.disable_adapter():
        if model.get_model_status().enabled is not False:
            raise RuntimeError("Verifiers require the bare base model")
        for scope, groups in inputs_by_scope.items():
            for name, prompt in prompts.items():
                batches_by_group = [
                    [v2_verifier.encode_verification(tokenizer, prompt, example, candidate)
                     for example, candidate in examples]
                    for examples in groups
                ]
                if any(len(row[2]) + decoding["max_new_tokens"] > budgets[name]
                       for batch in batches_by_group for row in batch):
                    raise ValueError(f"{name} {scope} verifier input exceeds the configured sequence budget")
                torch.cuda.synchronize()
                started = time.perf_counter()
                outputs = {
                    row["sample_id"]: row
                    for batch in batches_by_group if batch
                    for row in generate_replies(model, tokenizer, batch, config, decoding)
                }
                torch.cuda.synchronize()
                durations[f"{scope}_{name}"] = round(time.perf_counter() - started, 3) if outputs else 0.0
                if outputs.keys() != {row[0] for batch in batches_by_group for row in batch}:
                    raise RuntimeError(f"{name} {scope} verifier produced unexpected sample IDs")
                responses[scope][name] = outputs

    compared = {
        key: [compare_operational(
            row, output, example,
            responses["operational"]["v2"].get(example[0]), responses["operational"]["role"].get(example[0]),
            triggers.get(example[0]),
        ) for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True)]
        for key, examples in cohorts.items()
    }
    diagnostic = score_direct(probes, responses["diagnostic"])
    diagnostic_metrics = diagnostic_summary(diagnostic)
    metrics = {key: cohort_summary(rows) for key, rows in compared.items()}
    checks = advancement_checks(metrics, diagnostic_metrics)
    if checks.keys() != experiment["advancement_checks"].keys():
        raise ValueError("Evaluation checks differ from the frozen experiment")
    replayed = [row for key in ARCHIVED for row in compared[key]]
    archived_score_matches = sum(
        previous["context_verified"] == row["v2_verified"]
        for previous, row in zip(archived_rows, replayed, strict=True)
    )
    archived_trace_matches = sum(
        previous["verifier"] == row["v2_verifier"]
        for previous, row in zip(archived_rows, replayed, strict=True)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    scored = args.output / "paired-scores.jsonl"
    probes_path = args.output / "verifier-probes.jsonl"
    write_rows(scored, (
        {"cohort": key, "sample_id": row["pilot"]["sample_id"], **row}
        for key, rows in compared.items() for row in rows
    ))
    write_rows(probes_path, diagnostic)
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path),
        "runner_sha256": sha256(Path(__file__)),
        "role_verifier_sha256": sha256(Path(role_verifier.__file__)),
        "router_sha256": sha256(Path(router.__file__)),
        "context_protocol_sha256": sha256(context_protocol),
        "v2_verifier_protocol_sha256": sha256(v2_protocol),
        "v2_verifier_runner_sha256": sha256(Path(v2_verifier.__file__)),
        "prior_comparison_sha256": sha256(prior_path),
        "archived_paired_scores_sha256": archive_digest,
        "cohort_labels_sha256": label_hashes,
        "pilot_training_labels_sha256": sha256(training_labels),
        "pilot_training_report_sha256": pilot_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"],
        "archived_pilot_exact_scores": len(expected_rows),
        "archived_v2_exact_triggers": len(archived_rows),
        "archived_v2_exact_scores": archived_score_matches,
        "archived_v2_exact_verifier_traces": archived_trace_matches,
        "quantization": protocol["quantization"],
        "pilot_decoding": decoding,
        "verifier_decoding": decoding,
        "verifier_sequence_budgets": budgets,
        "operational_batch_groups": {key: len(group) for key, group in operational.items()},
        "gpu": torch.cuda.get_device_name(0),
        "paired_scores_sha256": sha256(scored),
        "verifier_probes_sha256": sha256(probes_path),
        "generation_seconds": durations,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "measurements": operational_measurements([row for rows in compared.values() for row in rows]),
        "cohorts": metrics,
        "direct_diagnostic": diagnostic_metrics,
        "advancement_checks": checks,
        "advance_role_verified": all(checks.values()),
    }
    write_json(args.output / "role-summary.json", report)
    print(json.dumps({"measurements": report["measurements"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
