"""Compare a bare Qwen3-4B base with and without scoped manual retrieval."""

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

from run_extraction_baseline import MODEL_PROJECT, PROJECT, generate_replies, load_nf4_base, sha256, write_json

RAG_PROJECT = PROJECT.parent / "rag-baseline"
sys.path.append(str(RAG_PROJECT))
from retrieval import Doc, rank, spans


CONDITIONS = ("no_retrieval", "retrieval")
QUESTION_FIELDS = ("question", "model", "edition")
PASSAGE_FIELDS = ("id", "page", "printed_page", "section", "text")
STOP_WORDS = frozenset(
    "a an and are as at be by can could do does for from how in is it of on or the their this to was were what "
    "when where which who will with would".split()
)


def lexical_terms(text):
    return [term for term in spans(text) if term not in STOP_WORDS]


def read_frozen_inputs(protocol_path, cases_path, passages_path, model_protocol_path):
    protocol = json.loads(protocol_path.read_bytes())
    paths = {
        "cases_sha256": cases_path,
        "passages_sha256": passages_path,
        "model_protocol_sha256": model_protocol_path,
    }
    digests = {key: sha256(path) for key, path in paths.items()}
    if any(protocol.get(key) != digest for key, digest in digests.items()):
        raise ValueError("Manual QA input differs from the frozen protocol")
    if not isinstance(protocol["source"], dict) or not protocol["source"]:
        raise ValueError("Expected manual source metadata")
    retrieval = protocol["retrieval"]
    if any(type(retrieval[key]) is not int or retrieval[key] <= 0
           for key in ("top_k", "max_passage_chars", "sequence_budget")):
        raise ValueError("Retrieval constraints must be positive integers")
    cases = json.loads(cases_path.read_bytes())["cases"]
    passages = json.loads(passages_path.read_bytes())["passages"]
    for name, rows, fields in (
        ("case", cases, ("id", *QUESTION_FIELDS)),
        ("passage", passages, ("id", "model", "edition", "section", "text")),
    ):
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Expected distinct nonempty {name} IDs")
        if any(not isinstance(row[key], str) or not row[key].strip() for row in rows for key in fields):
            raise ValueError(f"Expected nonblank string fields for each {name}")
    if any(type(row["page"]) is not int or row["page"] < 1 or "printed_page" not in row
           or len(row["text"]) > retrieval["max_passage_chars"] for row in passages):
        raise ValueError("Expected a one-based page and passage text within the frozen character budget")
    return protocol, cases, passages, digests


def retrieve(case, passages, top_k):
    scoped = {row["id"]: row for row in passages
              if (row["model"], row["edition"]) == (case["model"], case["edition"])}
    docs = [Doc(row["id"], f"{row['section']}\n{row['text']}", frozenset({"manual-qa"}))
            for row in scoped.values()]
    hits = rank(docs, case["question"], "manual-qa", lexical_terms, "bm25", k=top_k)
    return hits, [scoped[hit["id"]] for hit in hits]


def prepare_batches(tokenizer, cases, passages, protocol):
    batches = {}
    manifests = {}
    retrieval = protocol["retrieval"]
    response_budget = protocol["decoding"]["max_new_tokens"]
    for condition in CONDITIONS:
        batch = []
        supplied = {}
        for case in cases:
            hits, selected = ((), [])
            if condition == "retrieval":
                hits, selected = retrieve(case, passages, retrieval["top_k"])
            payload = {
                **{key: case[key] for key in QUESTION_FIELDS},
                "passages": [{key: row[key] for key in PASSAGE_FIELDS} for row in selected],
            }
            messages = [
                {"role": "system", "content": protocol["system_prompt"]},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
            ]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if len(tokens) + response_budget > retrieval["sequence_budget"]:
                raise ValueError(f"Untruncated sequence exceeds the token budget: {condition}/{case['id']}")
            batch.append((case["id"], None, tokens))
            supplied[case["id"]] = {"sent_ids": [row["id"] for row in selected], "retrieval_hits": list(hits)}
        batches[condition] = batch
        manifests[condition] = supplied
    return batches, manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("protocol", "cases", "passages", "cache-dir", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    model_protocol_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_protocol_path.read_bytes())
    protocol, cases, passages, digests = read_frozen_inputs(
        args.protocol, args.cases, args.passages, model_protocol_path,
    )
    decoding = protocol["decoding"]
    if decoding != {**model_protocol["decoding"], "max_new_tokens": 160}:
        raise ValueError("Manual QA must retain the frozen decoder with a 160-token response budget")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search" or decoding["use_model_defaults"]:
        raise ValueError("Manual QA requires greedy decoding with model defaults disabled")
    snapshot = Path(snapshot_download(
        model_protocol["model_id"], revision=model_protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    pinned_metadata = protocol.get("model_metadata_sha256", {})
    if any(Path(name).name != name or sha256(snapshot / name) != digest for name, digest in pinned_metadata.items()):
        raise ValueError("Cached model metadata differs from the frozen manual QA protocol")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the frozen model protocol")
    batches, manifests = prepare_batches(tokenizer, cases, passages, protocol)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = load_nf4_base(snapshot, model_protocol).eval()
    torch.cuda.synchronize()
    model_load_seconds = round(time.perf_counter() - started, 3)
    rows = []
    measurements = {}
    with torch.inference_mode():
        for condition, batch in batches.items():
            torch.cuda.synchronize()
            started = time.perf_counter()
            outputs = list(generate_replies(model, tokenizer, batch, config, decoding))
            torch.cuda.synchronize()
            duration = round(time.perf_counter() - started, 3)
            if [row["sample_id"] for row in outputs] != [row[0] for row in batch]:
                raise RuntimeError("Generated case IDs differ from the frozen input order")
            for output in outputs:
                case_id = output["sample_id"]
                rows.append({
                    "case_id": case_id, "condition": condition, **manifests[condition][case_id],
                    **{key: output[key] for key in (
                        "raw_reply", "prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id",
                    )},
                })
            measurements[condition] = {
                "cases": len(outputs),
                "generation_seconds": duration,
                "prompt_tokens_total": sum(row["prompt_tokens"] for row in outputs),
                "prompt_tokens_max": max(row["prompt_tokens"] for row in outputs),
                "reply_tokens_total": sum(row["reply_tokens"] for row in outputs),
                "length_stops": sum(row["stop_reason"] == "length" for row in outputs),
                "cases_with_passages": sum(bool(row["sent_ids"]) for row in manifests[condition].values()),
            }

    args.output.mkdir(parents=True, exist_ok=False)
    output_path = args.output / "outputs-local.jsonl"
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        **digests,
        "experiment_sha256": sha256(args.protocol),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "run_extraction_baseline.py", RAG_PROJECT / "retrieval.py",
            MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
        "raw_outputs_sha256": sha256(output_path),
        "source": protocol["source"],
        "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"],
        "model_metadata_sha256": pinned_metadata,
        "weights_sha256": model_protocol["weights_sha256"],
        "adapter": None,
        "quantization": model_protocol["quantization"],
        "decoding": decoding,
        "retrieval": {
            **protocol["retrieval"], "method": "bm25", "scope": "exact_model_and_edition",
            "index_fields": ["section", "text"], "tie_break": "passage_id_ascending",
            "passage_count": len(passages),
        },
        "runtime": {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub",
            )},
            "model_load_seconds": model_load_seconds,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        },
        "measurements": measurements,
    }
    write_json(args.output / "run-receipt.json", receipt)
    print(json.dumps(measurements), flush=True)


if __name__ == "__main__":
    main()
