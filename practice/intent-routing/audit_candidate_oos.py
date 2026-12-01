"""Recheck validation OOS flips under matched compact and spaced answer prefixes."""

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, load_samples, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs

BASELINE = PROJECT / "results" / "2026-11-30" / "baseline-dev.jsonl"
CANDIDATE_ARCHIVE = PROJECT / "results" / "2026-12-01" / "candidate"
OOS = "out_of_scope"


def format_kind(row):
    answer = {"intent": row["predicted_intent"]}
    if row["format_valid"] and row["raw_reply"] == json.dumps(answer, separators=(",", ":")):
        return "compact"
    if row["format_valid"] and row["raw_reply"] == json.dumps(answer):
        return "spaced"
    return "other"


def describe_validation(baseline, candidate, validation):
    expected = [(sample_id, intent) for sample_id, _, intent in validation]
    for records in (baseline, candidate):
        if [(row["sample_id"], row["expected_intent"]) for row in records] != expected:
            raise ValueError("Validation IDs and references do not match the locked manifest")
    comparisons = list(zip(baseline, candidate, strict=True))
    cases = []
    for before, after in comparisons:
        if after["expected_intent"] != OOS or not after["format_valid"] or after["task_correct"]:
            continue
        if before["task_correct"]:
            kind = "new_false_accept"
        elif before["predicted_intent"] == after["predicted_intent"]:
            kind = "persistent_false_accept"
        else:
            continue
        cases.append({
            "sample_id": after["sample_id"], "kind": kind,
            "baseline_intent": before["predicted_intent"], "candidate_intent": after["predicted_intent"],
        })
    return cases, {
        "rows": len(expected),
        "baseline_formats": dict(Counter(map(format_kind, baseline))),
        "candidate_formats": dict(Counter(map(format_kind, candidate))),
        "raw_reply_changes": sum(a["raw_reply"] != b["raw_reply"] for a, b in comparisons),
        "parsed_label_changes": sum(a["predicted_intent"] != b["predicted_intent"] for a, b in comparisons),
    }


def matched_prefix(tokenizer, system_prompt, query, named_intent, style, eos):
    dialog = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    prompt = tokenizer.apply_chat_template(dialog, tokenize=True, add_generation_prompt=True)
    alternatives = {"oos": OOS, "named": named_intent}
    ids = {}
    for role, intent in alternatives.items():
        answer = {"intent": intent}
        text = json.dumps(answer, separators=(",", ":")) if style == "compact" else json.dumps(answer)
        completion = tokenizer(text, add_special_tokens=False).input_ids
        full = tokenizer.apply_chat_template(
            [*dialog, {"role": "assistant", "content": text}], tokenize=True,
            add_generation_prompt=False,
        )
        if full[:len(prompt) + len(completion) + 1] != prompt + completion + [eos]:
            raise ValueError("The answer surface does not align with the frozen chat template")
        ids[role] = completion
    index = next(i for i, (a, b) in enumerate(zip(ids["oos"], ids["named"])) if a != b)
    common = ids["oos"][:index]
    return prompt + common, {
        "text": tokenizer.decode(common, clean_up_tokenization_spaces=False),
        "branch_token_index": index,
        "oos_token_id": ids["oos"][index], "named_token_id": ids["named"][index],
        "oos_token": tokenizer.decode([ids["oos"][index]], clean_up_tokenization_spaces=False),
        "named_token": tokenizer.decode([ids["named"][index]], clean_up_tokenization_spaces=False),
    }


def compare_prefixes(model, tokenizer, protocol, validation, cases):
    import torch

    queries = {sample_id: query for sample_id, query, _ in validation}
    prepared = []
    for case in cases:
        case["surfaces"] = {}
        for style in ("compact", "spaced"):
            ids, prefix = matched_prefix(
                tokenizer, protocol["system_prompt"], queries[case["sample_id"]],
                case["candidate_intent"], style, protocol["decoding"]["eos_token_id"][0],
            )
            prefix["conditions"] = {}
            case["surfaces"][style] = prefix
            prepared.append((ids, prefix))

    for enabled in (False, True):
        with nullcontext() if enabled else model.disable_adapter():
            if model.get_model_status().enabled is not enabled:
                raise RuntimeError("Adapter state does not match the comparison condition")
            with torch.inference_mode():
                for ids, prefix in prepared:
                    input_ids = torch.tensor([ids], device=model.device)
                    output = model(
                        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        use_cache=False, logits_to_keep=1,
                    ).logits[0, 0].float()
                    oos_logit = output[prefix["oos_token_id"]]
                    named_logit = output[prefix["named_token_id"]]
                    if not torch.isfinite(torch.stack([oos_logit, named_logit])).all():
                        raise RuntimeError("An compared branch logit is non-finite")
                    prefix["conditions"]["candidate" if enabled else "base"] = {
                        "named_minus_oos_logit": float((named_logit - oos_logit).item()),
                        "oos_token_rank": 1 + int((output > oos_logit).sum().item()),
                        "named_token_rank": 1 + int((output > named_logit).sum().item()),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    summary_file = CANDIDATE_ARCHIVE / "candidate-dev-summary.json"
    summary = json.loads(summary_file.read_bytes())
    candidate_file = CANDIDATE_ARCHIVE / "candidate-dev.jsonl"
    if summary["split"] != "validation" or (
        sha256(candidate_file) != summary["candidate_predictions_sha256"]
        or sha256(BASELINE) != summary["baseline_predictions_sha256"]
    ):
        raise ValueError("The frozen validation pair does not match its fingerprints")
    adapter_hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
    if adapter_hashes != summary["adapter_sha256"]:
        raise ValueError("The selected adapter differs from the evaluated candidate")
    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    if (sha256(PROJECT / "protocol.json"), sha256(PROJECT / "data_manifest.json")) != (
        summary["protocol_sha256"], summary["manifest_sha256"],
    ):
        raise ValueError("The validation protocol or manifest changed after evaluation")
    validation = list(load_samples(manifest["splits"], source, "validation"))
    baseline, candidate = [
        [json.loads(line) for line in file.read_bytes().splitlines()]
        for file in (BASELINE, candidate_file)
    ]
    cases, formats = describe_validation(baseline, candidate, validation)
    if not cases:
        raise ValueError("No comparable validation OOS cases")

    from peft import PeftModel

    model = PeftModel.from_pretrained(
        load_nf4_base(snapshot, protocol), args.adapter, local_files_only=True, is_trainable=False,
    ).eval()
    status = model.get_model_status()
    if model.training or status.enabled is not True or status.merged_adapters:
        raise RuntimeError("Expected an unmerged candidate in evaluation mode")
    compare_prefixes(model, tokenizer, protocol, validation, cases)
    write_json(args.output, {
        "split": "validation",
        "candidate_summary_sha256": sha256(summary_file),
        "audit_code_sha256": sha256(Path(__file__).resolve()),
        "adapter_sha256": adapter_hashes,
        "format_check": formats,
        "branch_score": "named first token logit minus out_of_scope first token logit",
        "cases": cases,
    })
    print(f"audited {len(cases)} validation OOS examples", flush=True)


if __name__ == "__main__":
    main()
