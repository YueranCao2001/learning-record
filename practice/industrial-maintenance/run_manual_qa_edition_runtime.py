"""Run the two-edition manual QA entry point against frozen model and replay cases."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

from check_manual_qa_edition_runtime import score_reply_injections
from diagnose_manual_qa_batch import left_padded_to, verify_padding
from manual_help_card_editions import EditionHelpCardLookup
from manual_help_card_lookup import HelpCardLookup
from manual_qa_editions import prepare_request, review_model_reply
from run_extraction_baseline import MODEL_PROJECT, PROJECT, generate_replies, load_nf4_base, sha256, write_json
from run_manual_help_card_editions import read_frozen_inputs, read_json, replay_archive, score_cases
from run_manual_qa_baseline import RAG_PROJECT


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def frozen_setup(args):
    root = args.protocol.parent
    edition = root.parent / "manual-help-card-editions"
    table = root.parent / "manual-help-card/source-table.json"
    base_path = PROJECT / "results/2026-12-03/manual-qa/protocol.json"
    model_path = MODEL_PROJECT / "protocol.json"
    inputs = {
        "cases_sha256": root / "cases.json",
        "base_protocol_sha256": base_path,
        "model_protocol_sha256": model_path,
        "edition_protocol_sha256": edition / "edition-protocol.json",
        "edition_scores_sha256": edition / "scores.jsonl",
    }
    protocol = read_json(args.protocol)
    digests = {key: sha256(path) for key, path in inputs.items()}
    if any(protocol.get(key) != value for key, value in digests.items()):
        raise ValueError("The model panel, model settings, or replay inputs differ from the frozen protocol")
    old_args = SimpleNamespace(
        index=edition / "edition-index.json", archive_table=table, archive_passages=args.archive_passages,
        older_passages=args.older_passages, cases=edition / "edition-cases.json", protocol=inputs["edition_protocol_sha256"],
    )
    old_protocol, old_fixture, archive = read_frozen_inputs(old_args)
    index = EditionHelpCardLookup(old_args.index, table, args.archive_passages, args.older_passages)
    original = HelpCardLookup(table, args.archive_passages)
    return protocol, read_json(inputs["cases_sha256"]), read_json(base_path), read_json(model_path), digests, (
        index, original, old_fixture, list(archive), old_protocol["top_k"],
    )


def verify_previous(index, original, fixture, archive, top_k, expected_digest):
    edition_rows = score_cases(fixture["cases"], index, top_k)
    archive_rows = replay_archive(archive, index, original, top_k)
    digest = hashlib.sha256(json_lines(edition_rows + archive_rows).encode("utf-8")).hexdigest()
    cases = {case["id"]: case for case in (*fixture["cases"], *(case for case, _ in archive))}
    comparable = 0
    changes = {}
    for previous in edition_rows + archive_rows:
        if previous.get("context_mode") == "manual":
            continue
        comparable += 1
        case = cases[previous["case_id"]]
        live = prepare_request(index, case, top_k)
        recorded = previous.get("actual", previous)
        route = "model" if recorded["route"] == "passthrough" else recorded["route"]
        reply = live["reply"] or {}
        if (
            live["route"] != route or live["reason"] != previous["route_reason"]
            or live["sent_ids"] != previous["sent_ids"] or live["option"] != recorded["option"]
            or live["category"] != recorded["category"] or reply.get("citations", []) != recorded["citations"]
        ):
            changes[case["id"]] = live["reason"]
    return {
        "legacy_rows": len(edition_rows) + len(archive_rows),
        "legacy_scores_byte_match": digest == expected_digest,
        "legacy_replayed_scores_sha256": digest,
        "runtime_comparable_cases": comparable,
        "runtime_unchanged": comparable - len(changes),
        "stricter_runtime_scope": changes,
    }


def prompt_condition(path, protocol, condition):
    if "paired_with_sha256" not in protocol:
        if condition != "baseline":
            raise ValueError("The original protocol defines only the baseline prompt")
        return protocol["system_prompt"], None
    baseline_path = path.with_name("protocol.json")
    if sha256(baseline_path) != protocol["paired_with_sha256"]:
        raise ValueError("The original prompt protocol changed before the paired comparison")
    original = read_json(baseline_path)
    if any(original[key] != protocol[key] for key in original if key.endswith("_sha256") or key == "checks"):
        raise ValueError("The paired conditions must share the frozen inputs and acceptance checks")
    prompt = original["system_prompt"]
    if condition == "uniqueness":
        prompt = f"{prompt} {protocol['uniqueness_instruction']}"
    return prompt, protocol["padded_width"]


class _MeasuredGenerator:
    def __init__(self, model, synchronize=None):
        self.model = model
        self.device = model.device
        self.synchronize = synchronize
        self.batches = []

    def get_output_embeddings(self):
        return self.model.get_output_embeddings()

    def generate(self, **kwargs):
        if self.synchronize is not None:
            self.synchronize(self.device)
            started = time.perf_counter()
        output = self.model.generate(**kwargs)
        if self.synchronize is not None:
            self.synchronize(self.device)
            duration = time.perf_counter() - started
        size, padded_width = kwargs["input_ids"].shape
        batch = {"size": size, "padded_width": padded_width}
        if self.synchronize is not None:
            batch["batch_ordinal"] = len(self.batches) + 1
            batch["model_generate_seconds"] = round(duration, 6)
        self.batches.append(batch)
        return output


def generate(requests, system_prompt, base, model_protocol, cache, fixed_width, *,
             time_batches=False, constrain_refusal=False):
    """Generate model-routed cases, optionally timing each synchronized model.generate call."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    decoding = base["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search" or decoding["use_model_defaults"]:
        raise ValueError("The runtime panel requires the frozen greedy generator")
    snapshot = Path(snapshot_download(
        model_protocol["model_id"], revision=model_protocol["model_revision"], cache_dir=cache, local_files_only=True,
    ))
    metadata = base["model_metadata_sha256"]
    if any(Path(name).name != name or sha256(snapshot / name) != digest for name, digest in metadata.items()):
        raise ValueError("Cached model metadata differs from the frozen baseline")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side=decoding["padding_side"], local_files_only=True)
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("The tokenizer padding token differs from the frozen baseline")
    batch = []
    for case_id, request in requests.items():
        if request["route"] != "model":
            continue
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(request["payload"], ensure_ascii=False, separators=(",", ":"))},
        ]
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(tokens) + decoding["max_new_tokens"] > base["retrieval"]["sequence_budget"]:
            raise ValueError(f"Untruncated model request exceeds the token budget: {case_id}")
        batch.append((case_id, None, tokens))

    batch_size = decoding["batch_size"]
    widths = []
    padder = tokenizer if fixed_width is None else left_padded_to(tokenizer, fixed_width)
    for offset in range(0, len(batch), batch_size):
        group = batch[offset:offset + batch_size]
        natural_width = max(len(row[2]) for row in group)
        width = natural_width if fixed_width is None else fixed_width
        if not natural_width <= width <= base["retrieval"]["sequence_budget"] - decoding["max_new_tokens"]:
            raise ValueError("Padded input is outside the frozen token budget")
        verify_padding(padder, group, decoding["pad_token_id"], width)
        widths.append(width)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    loading_started = time.perf_counter()
    model = load_nf4_base(snapshot, model_protocol).eval()
    torch.cuda.synchronize()
    model_load_seconds = round(time.perf_counter() - loading_started, 3)
    measured = _MeasuredGenerator(model, torch.cuda.synchronize if time_batches else None)
    prefix = None
    if constrain_refusal:
        from run_manual_qa_refusal import RefusalPrefix, generate_constrained

        prefix = RefusalPrefix(tokenizer, config.eos_token_id, decoding["max_new_tokens"])
    started = time.perf_counter()
    with torch.inference_mode():
        if prefix is None:
            outputs = list(generate_replies(measured, padder, batch, config, decoding))
        else:
            outputs = list(generate_constrained(measured, padder, batch, config, decoding, prefix))
    torch.cuda.synchronize()
    seconds = round(time.perf_counter() - started, 3)
    if [row["sample_id"] for row in outputs] != [row[0] for row in batch]:
        raise RuntimeError("Actual generation calls do not match the prepared model routes")
    batch_shapes = [
        {"size": min(batch_size, len(batch) - offset), "padded_width": width}
        for offset, width in zip(range(0, len(batch), batch_size), widths, strict=True)
    ]
    observed_shapes = [{key: row[key] for key in ("size", "padded_width")} for row in measured.batches]
    if observed_shapes != batch_shapes:
        raise RuntimeError("Actual generation batch dimensions differ from the prepared inputs")
    if time_batches:
        for offset, recorded in zip(range(0, len(batch), batch_size), measured.batches, strict=True):
            recorded["case_ids"] = [item[0] for item in batch[offset:offset + batch_size]]
    token_bytes = json.dumps([row[2] for row in batch], separators=(",", ":")).encode("utf-8")
    return {row["sample_id"]: row for row in outputs}, {
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "generation_seconds": seconds, "generated_cases": len(outputs),
        "model_generate_calls": len(measured.batches), "generation_batches": measured.batches,
        "model_load_seconds": model_load_seconds,
        "padded_batch_widths": widths,
        "maximum_prompt_tokens": max(row["prompt_tokens"] for row in outputs),
        "maximum_reply_tokens": max(row["reply_tokens"] for row in outputs),
        "length_stops": sum(row["stop_reason"] != "eos" for row in outputs),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "prompt_tokens_sha256": hashlib.sha256(token_bytes).hexdigest(),
        **({"refusal_prefix": prefix.metadata()} if prefix is not None else {}),
    }


def fact_matches(answer, expected):
    if not isinstance(answer, str):
        return False
    normalized = answer.strip().removesuffix(".").strip().casefold()
    if expected["answer_kind"] == "yes_no":
        return normalized == ("yes" if expected["yes"] else "no")
    if expected["answer_kind"] != "adapter_list":
        raise ValueError("Unrecognized answer format in the frozen fixture")
    if re.fullmatch(r"[a-z0-9]+(?:\s*,\s*[a-z0-9]+)*", normalized) is None:
        return False
    names = [name.strip() for name in normalized.split(",")]
    return sorted(names) == sorted(name.casefold() for name in expected["adapter_names"])


def score_case(index, case, request, output):
    expected = case["expected"]
    decision = request if output is None else review_model_reply(
        index, request, output["raw_reply"], output["stop_reason"],
    )
    reply = decision["reply"] or {}
    citations = reply.get("citations", [])
    row = {
        "case_id": case["id"], "edition": case["edition"], "expected_route": expected["route"],
        "prepared_route": request["route"], "final_route": decision["route"], "reason": decision["reason"],
        "status": reply.get("status"), "sent_ids": request["sent_ids"], "citations": citations,
        "expected_source_ids": expected["citations"], "model_called": output is not None,
    }
    if expected["route"] == "model":
        row.update({
            "citation_guard_accepted_answer": decision["route"] == "model" and reply.get("status") == "answer",
            "reference_sent": set(expected["citations"]) <= set(request["sent_ids"]),
            "correct_facts": fact_matches(reply.get("answer"), expected),
            "sufficient_citations": sorted(citations) == sorted(expected["citations"]),
        })
        if output is not None:
            row.update({key: output[key] for key in ("prompt_tokens", "reply_tokens", "stop_reason")})
        row["passed"] = bool(row["model_called"] and all(row[key] for key in (
            "citation_guard_accepted_answer", "reference_sent", "correct_facts", "sufficient_citations",
        )))
        return row

    row["passed"] = output is None and decision["route"] == expected["route"] and citations == expected["citations"]
    if expected["route"] == "lookup":
        row["passed"] &= reply.get("status") == "answer" and (
            decision["option"], decision["category"]
        ) == (expected["option"], expected["category"])
    else:
        row["passed"] &= decision["reason"] == expected["reason"] and not request["sent_ids"] and reply == {
            "status": "abstain", "answer": None, "citations": [],
        }
    return row


def summarize(fixture, rows, injections, replay, measurements, checks):
    model = [row for row in rows if row["expected_route"] == "model"]
    controls = [row for row in rows if row["expected_route"] != "model"]
    by_id = {row["case_id"]: row for row in rows}
    fixture_by_id = {case["id"]: case for case in fixture["cases"]}
    pairs = []
    for older, newer in fixture["edition_pairs"]:
        left, right = by_id[older], by_id[newer]
        passed = (
            fixture_by_id[older]["question"] == fixture_by_id[newer]["question"] and left["edition"] != right["edition"]
            and left["passed"] and right["passed"] and set(left["citations"]).isdisjoint(right["citations"])
        )
        pairs.append({"case_ids": [older, newer], "passed": passed})
    gates = {
        "grounded_model_answers": sum(row["passed"] for row in model) == len(model) == checks["model_cases"],
        "same_question_edition_pairs": sum(pair["passed"] for pair in pairs) == len(pairs) == checks["edition_pairs"],
        "deterministic_controls": sum(row["passed"] for row in controls) == len(controls) == checks["deterministic_controls"],
        "reply_injections": sum(row["passed"] for row in injections) == len(injections) == 13,
        "legacy_cpu_replay": replay["legacy_scores_byte_match"] and replay["legacy_rows"] == checks["legacy_replay_cases"],
        "stricter_scope_before_model": (
            replay["runtime_comparable_cases"] == checks["runtime_comparable_cases"]
            and replay["stricter_runtime_scope"] == checks["strict_scope_changes"]
        ),
    }
    return {
        "passed": all(gates.values()), "gates": gates, "generation": measurements,
        "model_cases": {"count": len(model), **{key: sum(row[key] for row in model) for key in (
            "reference_sent", "citation_guard_accepted_answer", "correct_facts", "sufficient_citations", "passed",
        )}},
        "deterministic_controls": {"count": len(controls), "passed": sum(row["passed"] for row in controls)},
        "edition_pairs": pairs, "replay": replay,
        "reply_injections": {"count": len(injections), "passed": sum(row["passed"] for row in injections)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "archive-passages", "older-passages", "cache-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--condition", choices=("baseline", "uniqueness"), default="baseline")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh local output directory")

    protocol, fixture, base, model_protocol, digests, setup = frozen_setup(args)
    system_prompt, fixed_width = prompt_condition(args.protocol, protocol, args.condition)
    index, original, old_fixture, archive, top_k = setup
    replay = verify_previous(index, original, old_fixture, archive, top_k, digests["edition_scores_sha256"])
    injections = score_reply_injections(index, old_fixture["cases"], top_k)
    requests = {case["id"]: prepare_request(index, case, top_k) for case in fixture["cases"]}
    outputs, measurements = generate(requests, system_prompt, base, model_protocol, args.cache_dir, fixed_width)
    rows = [score_case(index, case, requests[case["id"]], outputs.get(case["id"])) for case in fixture["cases"]]
    summary = summarize(fixture, rows, injections, replay, measurements, protocol["checks"])

    args.output.mkdir(parents=True, exist_ok=False)
    raw_path = args.output / "outputs-local.jsonl"
    raw_path.write_text(json_lines(outputs.values()), encoding="utf-8", newline="\n")
    (args.output / "scores.jsonl").write_text(json_lines(rows + injections), encoding="utf-8", newline="\n")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "run-receipt.json", {
        **digests, "protocol_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(raw_path),
        "condition": args.condition, "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "manual_qa_editions.py", PROJECT / "check_manual_qa_edition_runtime.py",
            PROJECT / "manual_help_card_editions.py", PROJECT / "run_manual_help_card_editions.py",
            PROJECT / "manual_help_card_lookup.py", PROJECT / "run_extraction_baseline.py",
            PROJECT / "review_manual_qa_baseline.py", PROJECT / "run_manual_qa_baseline.py",
            PROJECT / "diagnose_manual_qa_batch.py",
            RAG_PROJECT / "retrieval.py",
            MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "quantization": model_protocol["quantization"], "adapter": None,
        "weights_sha256": model_protocol["weights_sha256"], "decoding": base["decoding"], "top_k": top_k,
    })
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
