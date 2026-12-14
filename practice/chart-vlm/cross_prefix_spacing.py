"""Post hoc 2 x 2 check of JSON layout and colon space on every unlabelled point probe."""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import platform

from format_chart_output import format_chart_output
from prefix_metrics import first_digit
from run_prefix_dev import (FREE, MODELS, PLAN, PREFIXES, check, check_hash, generate, load_json,
                            prepare, prompt_inputs, read_cases, references, sha256)
from score_difference_v2 import parse_output
from score_prefix_dev import PLAN_SHA256, TOKEN_IDS, verify_run


# The compact and multiline cells come from the initial experiment. Add only the two missing cells.
ADDITIONAL = {"compact_space": PREFIXES["compact"] + " ", "multiline_tight": PREFIXES["multiline"][:-1]}
TOKENS = {"compact_space": TOKEN_IDS["compact"] + [220], "multiline_tight": TOKEN_IDS["multiline"][:-1]}
ORDER = ("compact", "compact_space", "multiline_tight", "multiline")


def panel():
    check_hash(PLAN, PLAN_SHA256)
    _, probes, weights = references()
    subset = {k: r for k, r in probes.items() if r["value_labels"] is False}
    check(len(subset) == 32 and len({r["scene_id"] for r in subset.values()}) == 4, "wrong subset")
    return subset, weights


def inference(args):
    import PIL
    import peft
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    check(args.reference and args.data and args.model_snapshot, "missing inference inputs")
    subset, weights = panel()
    dest = args.root / "space"
    charts, _, prior = prepare(argparse.Namespace(**(vars(args) | {"root": dest})))
    charts = [(k, q, image) for k, q, image in charts if k in subset]
    check([k for k, _, _ in charts] == list(subset), "wrong input order")
    versions = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(versions == prior["software"] and peft.__version__ == load_json(PLAN)["peft"], "changed stack")
    snapshot = args.model_snapshot.resolve()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    for mode, text in ADDITIONAL.items():
        check(processor.tokenizer.encode(text, add_special_tokens=False) == TOKENS[mode], "unexpected tokens")
    for model in MODELS:
        free = read_cases(FREE[model] / "predictions.jsonl")
        for mode in ("compact", "multiline"):
            verify_run(args.root / model / mode, model, mode, free, weights)
    dest.mkdir()
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        verified = 0
        if name != "base":
            directory = args.reference / "train" / name / "adapter"
            model = PeftModel.from_pretrained(model, directory, local_files_only=True).eval()
            expected = load_file(directory / "adapter_model.safetensors")
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            check(actual.keys() == expected.keys() and len(actual) == 224, "wrong adapter keys")
            for k, v in actual.items():
                check(v.dtype == expected[k].dtype and torch.equal(v.cpu(), expected[k]), "wrong adapter value")
                verified += 1
            del actual, expected, v
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = prior["generation"]["max_new_tokens"]
        for mode, ids in TOKENS.items():
            folder = dest / name / mode
            folder.mkdir(parents=True, exist_ok=False)
            output = folder / "predictions.jsonl"
            with torch.inference_mode(), output.open("x", encoding="utf-8", newline="\n") as stream:
                for key, question, image in charts:
                    inputs = prompt_inputs(processor, question, image, prior["generation"]["system_prompt"])
                    row = generate(model, inputs.to("cuda:0"), config, processor.tokenizer, ids, key)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
            receipt = dict(model=name, prefix=ADDITIONAL[mode], prefix_ids=ids, exact_loaded_tensors=verified,
                           adapter_sha256=weights.get(name), weight_sha256=prior["weight_sha256"],
                           source_manifest_sha256=prior["manifest_sha256"], cases=len(subset), software=versions,
                           peft=peft.__version__, runner_sha256=sha256(Path(__file__)), protocol_sha256=PLAN_SHA256,
                           generation=prior["generation"], predictions_sha256=sha256(output))
            (folder / "run-receipt.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
            print(name, mode, len(charts), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def read_panel(root, model, mode, free, weights, subset):
    if mode not in ADDITIONAL:
        all_rows = verify_run(root / model / mode, model, mode, free, weights)
        return {k: all_rows[k] for k in subset}
    folder = root / "space" / model / mode
    receipt = load_json(folder / "run-receipt.json")
    reference = load_json(FREE[model] / "run-receipt.json")
    expected = dict(model=model, prefix=ADDITIONAL[mode], prefix_ids=TOKENS[mode],
                    exact_loaded_tensors=0 if model == "base" else 224, cases=len(subset),
                    adapter_sha256=weights.get(model), weight_sha256=reference["weight_sha256"],
                    source_manifest_sha256=reference["manifest_sha256"], software=reference["software"],
                    peft=load_json(PLAN)["peft"], runner_sha256=sha256(Path(__file__)), protocol_sha256=PLAN_SHA256,
                    generation=reference["generation"])
    check(all(receipt[k] == v for k, v in expected.items()), "receipt mismatch")
    path = folder / "predictions.jsonl"
    check_hash(path, receipt["predictions_sha256"])
    rows = read_cases(path)
    check(list(rows) == list(subset), "subset mismatch")
    for k, row in rows.items():
        check(row["output"].startswith(ADDITIONAL[mode] + row["first_token"])
              and row["input_tokens"] == free[k]["input_tokens"] + len(TOKENS[mode])
              and row["image_grid_thw"] == free[k]["image_grid_thw"]
              and 0 < row["generated_tokens"] <= receipt["generation"]["max_new_tokens"] - len(TOKENS[mode]),
              f"invalid output: {k}")
    return rows

def score_cell(row, case):
    text = row["output"]
    try:
        normalized = format_chart_output(text)
    except (ValueError, RecursionError):
        normalized = ""
    parsed = parse_output(case, normalized)
    raw = parse_output(case, text)
    return dict(digit_next=row["first_token"] in tuple("0123456789"),
                first_right=first_digit(text) == int(str(case["expected"])[0]),
                valid=not raw["status"].startswith("invalid_"), answer=parsed["observed"],
                unit=parsed["observed_unit"], strict=parsed["status"] == "correct")


def score(root):
    subset, weights = panel()
    report = {
        "scope": "Post hoc. Four layouts on high/low probes from the four unlabelled development scenes.",
        "script_sha256": sha256(Path(__file__)), "modes": ORDER, "models": {},
    }
    paired_rows = {k: {} for k in subset}
    for name in MODELS:
        free = read_cases(FREE[name] / "predictions.jsonl")
        cells = {}
        counts = {}
        for mode in ORDER:
            rows = read_panel(root, name, mode, free, weights, subset)
            cells[mode] = {k: score_cell(row, subset[k]) for k, row in rows.items()}
            counts[mode] = {key: sum(r[key] for r in cells[mode].values())
                            for key in ("digit_next", "first_right", "valid", "strict")}
            counts[mode]["no_eos"] = sum(not r["ends_with_eos"] for r in rows.values())
        comparisons = {}
        for a, b in (("compact", "compact_space"), ("multiline_tight", "multiline"),
                     ("compact", "multiline_tight"), ("compact_space", "multiline")):
            comparisons[f"{a}_to_{b}"] = {
                "gains": [k for k in subset if not cells[a][k]["strict"] and cells[b][k]["strict"]],
                "losses": [k for k in subset if cells[a][k]["strict"] and not cells[b][k]["strict"]],
            }
        report["models"][name] = {"counts": counts, "strict_changes": comparisons}
        for k in subset:
            paired_rows[k][name] = {m: cells[m][k] for m in ORDER}
    lines = [json.dumps(dict(case_id=k, expected=subset[k]["expected"], outputs=paired_rows[k]),
                        ensure_ascii=False, separators=(",", ":")) + "\n" for k in subset]
    paired = "".join(lines).encode("utf-8")
    report["paired_sha256"] = hashlib.sha256(paired).hexdigest()
    return {"paired.jsonl": paired, "summary.json": (json.dumps(report, indent=2) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    for flag in ("model-snapshot", "data", "reference"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        inference(args)
    for name, data in score(args.root).items():
        path = args.root / "space" / name
        if args.replay:
            check(path.read_bytes() == data, f"space replay mismatch: {name}")
        else:
            path.write_bytes(data)
    print("Verified the crossed spacing diagnostic.")


if __name__ == "__main__":
    main()
