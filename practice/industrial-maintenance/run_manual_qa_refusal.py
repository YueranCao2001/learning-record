"""Compare prompt guidance and an abstention-only completion constraint."""

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

from review_manual_qa_baseline import validate_references
from run_extraction_baseline import MODEL_PROJECT, PROJECT, generate_replies, load_nf4_base, sha256, write_json
from run_manual_qa_baseline import RAG_PROJECT, prepare_batches, read_frozen_inputs


CONDITIONS = ("original", "template", "constrained")
PANELS = ("archived", "fresh")
ANSWER_START = '{"status":"answer","'
ABSTENTION = '{"status":"abstain","answer":null,"citations":[]}'
STATUS_START = '{"status":"'
TRACE_FIELDS = ("raw_reply", "prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")


def generation_files():
    return (
        PROJECT / "run_extraction_baseline.py", RAG_PROJECT / "retrieval.py",
        MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py",
    )


def check_base_run(base_path, baseline, model_protocol):
    receipt_path = base_path.with_name("run-receipt.json")
    receipt = json.loads(receipt_path.read_bytes())
    code = {path.name: sha256(path) for path in (
        PROJECT / "run_manual_qa_baseline.py", *generation_files(),
    )}
    if (
        baseline["decoding"] != {**model_protocol["decoding"], "max_new_tokens": 160}
        or receipt["decoding"] != baseline["decoding"]
        or receipt["experiment_sha256"] != sha256(base_path)
        or receipt["code_sha256"] != code
        or receipt["model_revision"] != model_protocol["model_revision"]
        or receipt["weights_sha256"] != model_protocol["weights_sha256"]
        or receipt["adapter"] is not None
    ):
        raise ValueError("Base protocol, generation code, or model differs from the archived run")
    return receipt_path


def frozen_experiment(args, model_path, model_protocol):
    baseline, archived, passages, original_digests = read_frozen_inputs(
        args.base_protocol, args.cases, args.passages, model_path,
    )
    base_receipt = check_base_run(args.base_protocol, baseline, model_protocol)
    protocol = json.loads(args.protocol.read_bytes())
    digests = {
        "base_protocol_sha256": sha256(args.base_protocol),
        "base_cases_sha256": original_digests["cases_sha256"],
        "fresh_cases_sha256": sha256(args.fresh),
        "passages_sha256": original_digests["passages_sha256"],
    }
    if any(protocol.get(key) != digest for key, digest in digests.items()):
        raise ValueError("Refusal experiment input differs from the frozen protocol")
    receipt_digest = sha256(base_receipt)
    if protocol["prior_run_receipt_sha256"] != receipt_digest:
        raise ValueError("Base run receipt differs from the frozen protocol")
    fresh = json.loads(args.fresh.read_bytes())["cases"]
    all_cases = archived + fresh
    if not fresh or len({row["id"] for row in all_cases}) != len(all_cases):
        raise ValueError("Expected nonempty panels and distinct case IDs")
    if protocol["panels"] != {"archived": len(archived), "fresh": len(fresh)}:
        raise ValueError("Case counts differ from the frozen panels")
    validate_references(all_cases, passages)
    suffix = protocol["template_suffix"]
    if not isinstance(suffix, str) or not suffix.strip():
        raise ValueError("Expected nonempty template suffix")
    return (
        baseline, {"archived": archived, "fresh": fresh}, passages, suffix,
        {**digests, "prior_run_receipt_sha256": receipt_digest,
         "model_protocol_sha256": original_digests["model_protocol_sha256"]},
    )


def prepare_comparison(tokenizer, panels, passages, baseline, suffix):
    template = {**baseline, "system_prompt": f"{baseline['system_prompt']}\n{suffix}"}
    prepared = {}
    manifests = {}
    for panel in PANELS:
        original, original_manifest = prepare_batches(tokenizer, panels[panel], passages, baseline)
        revised, revised_manifest = prepare_batches(tokenizer, panels[panel], passages, template)
        if original_manifest["retrieval"] != revised_manifest["retrieval"]:
            raise RuntimeError("Retrieval changed across conditions")
        prepared[panel] = {
            "original": original["retrieval"], "template": revised["retrieval"],
            "constrained": original["retrieval"],
        }
        manifests[panel] = original_manifest["retrieval"]
    return prepared, manifests


class RefusalPrefix:
    """Restrict the status tokens, then enforce JSON only on the abstention path."""

    def __init__(self, tokenizer, eos_ids, max_new_tokens):
        def encode_exact(text):
            tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
            if tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != text:
                raise ValueError("Tokenizer does not round-trip the refusal grammar")
            if set(tokens) & set(eos_ids):
                raise ValueError("Refusal grammar includes a premature EOS")
            return tokens

        self.answer = encode_exact(ANSWER_START)
        self.abstain = encode_exact(ABSTENTION)
        shared = encode_exact(STATUS_START)
        answer_next = self.answer[len(shared):]
        abstain_next = self.abstain[len(shared):]
        if (
            self.answer[:len(shared)] != shared or self.abstain[:len(shared)] != shared
            or not answer_next or not abstain_next or answer_next[0] == abstain_next[0]
            or len(self.abstain) + 1 > max_new_tokens
        ):
            raise ValueError("Expected two distinct, satisfiable status branches")
        self.transitions = {}
        self.eos = [eos_ids[0]]
        self.shared_count = len(shared)
        for branch in (self.answer, self.abstain):
            for offset, token in enumerate(branch):
                choices = self.transitions.setdefault(branch[:offset], [])
                if token not in choices:
                    choices.append(token)

    def allowed(self, generated, free_tokens):
        if generated[:len(self.answer)] == self.answer:
            return free_tokens
        if generated[:len(self.abstain)] == self.abstain:
            return self.eos
        if generated not in self.transitions:
            raise RuntimeError("Generated tokens diverged from the status grammar")
        return self.transitions[generated]

    def callback(self, prompt_width, free_tokens):
        def allowed_tokens(_batch_id, input_ids):
            # Inspect only as many generated tokens as this prefix grammar can use.
            prefix = tuple(input_ids[prompt_width:prompt_width + len(self.abstain)].tolist())
            return self.allowed(prefix, free_tokens)
        return allowed_tokens

    def metadata(self):
        return {
            "shared_status_prefix_tokens": self.shared_count,
            "unrestricted_answer_after_tokens": len(self.answer),
            "forced_abstention_tokens_before_eos": len(self.abstain),
            "forced_abstention_finish_token_id": self.eos[0],
        }


def generate_constrained(model, tokenizer, inputs, config, decoding, prefix):
    import torch

    # Transformers indexes its mask with this sequence. Reuse a device tensor so
    # free answer steps do not convert a full vocabulary list on every callback.
    vocab_size = model.get_output_embeddings().weight.shape[0]
    free_tokens = torch.arange(vocab_size, device=model.device)
    eos_ids = set(config.eos_token_id)
    batch_size = decoding["batch_size"]
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        encoded = tokenizer.pad(
            [{"input_ids": prompt, "attention_mask": [1] * len(prompt)} for _, _, prompt in batch],
            return_tensors="pt",
        ).to(model.device)
        width = encoded["input_ids"].shape[1]
        sequences = model.generate(
            **encoded, generation_config=config, use_model_defaults=decoding["use_model_defaults"],
            prefix_allowed_tokens_fn=prefix.callback(width, free_tokens),
        )[:, width:].tolist()
        for (case_id, _, prompt), sequence in zip(batch, sequences, strict=True):
            end = next((index for index, token in enumerate(sequence) if token in eos_ids), len(sequence))
            complete = end < len(sequence)
            raw = tokenizer.decode(
                sequence[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False,
            )
            finish = sequence[end] if complete else None
            if tuple(sequence[:len(prefix.answer)]) != prefix.answer and (
                raw != ABSTENTION or finish != prefix.eos[0]
            ):
                raise RuntimeError("Abstention branch did not complete with its canonical EOS")
            yield {
                "sample_id": case_id, "raw_reply": raw, "prompt_tokens": len(prompt), "reply_tokens": end,
                "stop_reason": "eos" if complete else "length", "finish_token_id": finish,
            }


def measure(outputs, manifest, seconds):
    return {
        "cases": len(outputs), "generation_seconds": seconds,
        "prompt_tokens_total": sum(row["prompt_tokens"] for row in outputs),
        "prompt_tokens_max": max(row["prompt_tokens"] for row in outputs),
        "reply_tokens_total": sum(row["reply_tokens"] for row in outputs),
        "length_stops": sum(row["stop_reason"] == "length" for row in outputs),
        "cases_with_passages": sum(bool(row["sent_ids"]) for row in manifest.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base-protocol", "cases", "fresh", "passages", "protocol", "cache-dir", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    model_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_path.read_bytes())
    baseline, panels, passages, suffix, digests = frozen_experiment(args, model_path, model_protocol)
    decoding = baseline["decoding"]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search":
        raise ValueError("Refusal grammar must run under the frozen greedy decoder")
    snapshot = Path(snapshot_download(
        model_protocol["model_id"], revision=model_protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    metadata = baseline["model_metadata_sha256"]
    if any(Path(name).name != name or sha256(snapshot / name) != digest for name, digest in metadata.items()):
        raise ValueError("Cached model metadata differs from the frozen context")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Tokenizer pad token differs from the frozen context")
    prefix = RefusalPrefix(tokenizer, config.eos_token_id, decoding["max_new_tokens"])
    batches, manifests = prepare_comparison(tokenizer, panels, passages, baseline, suffix)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = load_nf4_base(snapshot, model_protocol).eval()
    torch.cuda.synchronize()
    model_load_seconds = round(time.perf_counter() - started, 3)
    rows = []
    measurements = {condition: {} for condition in CONDITIONS}
    with torch.inference_mode():
        for condition in CONDITIONS:
            for panel in PANELS:
                batch = batches[panel][condition]
                torch.cuda.synchronize()
                started = time.perf_counter()
                outputs = list(
                    generate_constrained(model, tokenizer, batch, config, decoding, prefix)
                    if condition == "constrained" else generate_replies(model, tokenizer, batch, config, decoding)
                )
                torch.cuda.synchronize()
                duration = round(time.perf_counter() - started, 3)
                if [row["sample_id"] for row in outputs] != [row[0] for row in batch]:
                    raise RuntimeError("Generated case IDs differ from the frozen batch order")
                manifest = manifests[panel]
                for output in outputs:
                    case_id = output["sample_id"]
                    rows.append({
                        "case_id": case_id, "condition": condition, "panel": panel, **manifest[case_id],
                        **{key: output[key] for key in TRACE_FIELDS},
                    })
                measurements[condition][panel] = measure(outputs, manifest, duration)

    args.output.mkdir(parents=True, exist_ok=False)
    output_path = args.output / "outputs-local.jsonl"
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        **digests, "experiment_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(output_path),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "run_manual_qa_baseline.py", *generation_files(),
        )},
        "source": baseline["source"], "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"], "model_metadata_sha256": metadata,
        "weights_sha256": model_protocol["weights_sha256"], "adapter": None,
        "quantization": model_protocol["quantization"], "decoding": decoding,
        "retrieval": baseline["retrieval"], "constrained_prefix": prefix.metadata(),
        "runtime": {
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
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
