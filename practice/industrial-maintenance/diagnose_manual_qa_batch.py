"""Replay the same m12 prompt under four documented batch shapes."""

import argparse
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from types import SimpleNamespace

from review_manual_qa_baseline import parse_response
from run_extraction_baseline import MODEL_PROJECT, generate_replies, load_nf4_base, sha256, write_json
from run_manual_qa_baseline import prepare_batches, read_frozen_inputs


CASE_ID = "m12"
REPEATS = 3
BATCH_CASE_IDS = tuple(f"m{number:02d}" for number in range(9, 17))
ARCHIVED_RETRIEVAL_WIDTH = 732


def read_archived_m12(protocol_path, digests):
    archive = protocol_path.parent
    scores = archive / "scores.jsonl"
    summary = archive / "summary.json"
    receipt = archive / "run-receipt.json"
    summary_data = json.loads(summary.read_bytes())
    if (
        any(summary_data.get(key) != value for key, value in digests.items())
        or summary_data["experiment_sha256"] != sha256(protocol_path)
        or summary_data["scores_sha256"] != sha256(scores)
        or summary_data["run_receipt_sha256"] != sha256(receipt)
    ):
        raise ValueError("Archived baseline does not match the frozen input fingerprints")
    fields = ("condition", "actual_status", "format_ok", "format_error", "prompt_tokens",
              "reply_tokens", "stop_reason", "finish_token_id")
    rows = [json.loads(line) for line in scores.read_text(encoding="utf-8").splitlines()]
    subject = [row for row in rows if row["case_id"] == CASE_ID]
    if (
        [row["condition"] for row in subject] != ["no_retrieval", "retrieval"]
        or any(row["sent_ids"] or row["prompt_tokens"] != 214 for row in subject)
    ):
        raise ValueError("Expected the two archived observations of the same m12 prompt")
    return [{key: row[key] for key in fields} for row in subject], sha256(summary), sha256(scores)


def left_padded_to(tokenizer, width):
    # The shared generation helper uses only pad and decode on its tokenizer argument.
    return SimpleNamespace(
        pad=partial(tokenizer.pad, padding="max_length", max_length=width),
        decode=tokenizer.decode,
    )


def verify_padding(tokenizer, batch, pad_token_id, width):
    encoded = tokenizer.pad([
        {"input_ids": list(tokens), "attention_mask": [1] * len(tokens)}
        for _, _, tokens in batch
    ])
    for (_, _, tokens), ids, mask in zip(batch, encoded["input_ids"], encoded["attention_mask"], strict=True):
        count = width - len(tokens)
        if ids != [pad_token_id] * count + list(tokens) or mask != [0] * count + [1] * len(tokens):
            raise ValueError("Expected original token IDs and only left-padding zeros in the mask")


def prepare_conditions(tokenizer, cases, passages, protocol):
    decoding = protocol["decoding"]
    if decoding["batch_size"] != len(BATCH_CASE_IDS) or tokenizer.padding_side != "left":
        raise ValueError("The archived diagnostic requires left-padded batches of size eight")
    batches, manifests = prepare_batches(tokenizer, cases, passages, protocol)
    batch_size = decoding["batch_size"]
    no_retrieval = batches["no_retrieval"][batch_size:batch_size * 2]
    retrieval = batches["retrieval"][batch_size:batch_size * 2]
    if any(tuple(row[0] for row in batch) != BATCH_CASE_IDS for batch in (no_retrieval, retrieval)):
        raise ValueError("The m12 comparison requires the original second batch order")
    index = BATCH_CASE_IDS.index(CASE_ID)
    subject = no_retrieval[index]
    if subject != retrieval[index] or len(subject[2]) != 214:
        raise ValueError("m12 must have precisely the same 214 prompt token IDs in both original conditions")
    if any(manifest[CASE_ID]["sent_ids"] for manifest in manifests.values()):
        raise ValueError("The m12 input must have no passages")
    natural_width = max(len(row[2]) for row in no_retrieval)
    retrieval_width = max(len(row[2]) for row in retrieval)
    if natural_width != 238 or retrieval_width != ARCHIVED_RETRIEVAL_WIDTH:
        raise ValueError("Batch widths differ from the archived diagnostic")
    if ARCHIVED_RETRIEVAL_WIDTH + decoding["max_new_tokens"] > protocol["retrieval"]["sequence_budget"]:
        raise ValueError("Forced padding exceeds the frozen total token budget")
    conditions = {
        "singleton": ([subject], tokenizer, len(subject[2])),
        "matched_natural": (no_retrieval, tokenizer, natural_width),
        "matched_732": (no_retrieval, left_padded_to(tokenizer, ARCHIVED_RETRIEVAL_WIDTH), ARCHIVED_RETRIEVAL_WIDTH),
        "archived_retrieval": (retrieval, tokenizer, retrieval_width),
    }
    for rows, padder, width in conditions.values():
        verify_padding(padder, rows, decoding["pad_token_id"], width)
    return conditions, subject[2]


def observation(output, elapsed, repeat):
    reply, error = parse_response(output["raw_reply"], output["stop_reason"])
    return {
        "repeat": repeat,
        "elapsed_seconds": round(elapsed, 4),
        "schema_valid": reply is not None,
        "status": reply["status"] if reply is not None else "invalid",
        "format_error": error,
        **{field: output[field] for field in ("prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")},
        "reply_sha256": hashlib.sha256(output["raw_reply"].encode("utf-8")).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("protocol", "cases", "passages", "cache-dir", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    model_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_path.read_bytes())
    protocol, cases, passages, digests = read_frozen_inputs(args.protocol, args.cases, args.passages, model_path)
    archived, summary_digest, scores_digest = read_archived_m12(args.protocol, digests)
    decoding = protocol["decoding"]
    if decoding != {**model_protocol["decoding"], "max_new_tokens": 160}:
        raise ValueError("The original decoder and 160-token response budget are required")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search" or decoding["use_model_defaults"]:
        raise ValueError("Expected the frozen greedy decoder")
    snapshot = Path(snapshot_download(
        model_protocol["model_id"], revision=model_protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    if any(Path(name).name != name or sha256(snapshot / name) != digest
           for name, digest in protocol["model_metadata_sha256"].items()):
        raise ValueError("Cached model metadata does not match the archived protocol")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer does not match the archived padding token")
    batches, subject_tokens = prepare_conditions(tokenizer, cases, passages, protocol)

    torch.cuda.reset_peak_memory_stats()
    model = load_nf4_base(snapshot, model_protocol).eval()
    measured = {
        name: {"case_ids": [row[0] for row in batch], "padded_width": width,
               "prompt_token_lengths": [len(row[2]) for row in batch], "observations": []}
        for name, (batch, _, width) in batches.items()
    }
    local = []
    with torch.inference_mode():
        for repeat in range(1, REPEATS + 1):
            for name, (batch, padder, _) in batches.items():
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = list(generate_replies(model, padder, batch, config, decoding))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if [row["sample_id"] for row in outputs] != measured[name]["case_ids"]:
                    raise RuntimeError("Generated case IDs differ from the original batch order")
                subject = next(row for row in outputs if row["sample_id"] == CASE_ID)
                measured[name]["observations"].append(observation(subject, elapsed, repeat))
                local.append({"condition": name, "repeat": repeat, **subject})

    args.output.mkdir(parents=True, exist_ok=False)
    raw_path = args.output / "batch-outputs-local.jsonl"
    with raw_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in local:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {
        **digests,
        "experiment_sha256": sha256(args.protocol),
        "archived_summary_sha256": summary_digest,
        "archived_scores_sha256": scores_digest,
        "diagnostic_sha256": sha256(Path(__file__)),
        "raw_subject_outputs_sha256": sha256(raw_path),
        "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"],
        "decoding": decoding,
        "subject_case_id": CASE_ID,
        "subject_prompt_tokens": len(subject_tokens),
        "subject_prompt_token_ids_sha256": hashlib.sha256(json.dumps(subject_tokens).encode("ascii")).hexdigest(),
        "subject_sent_passages": 0,
        "repeats_per_condition": REPEATS,
        "generated_rows": REPEATS * sum(len(batch) for batch, _, _ in batches.values()),
        "archived_observations": archived,
        "runtime": {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub",
            )},
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        },
        "conditions": measured,
    }
    write_json(args.output / "batch-diagnostic.json", result)
    print(json.dumps({
        name: [run["status"] for run in item["observations"]] for name, item in measured.items()
    }), flush=True)


if __name__ == "__main__":
    main()
