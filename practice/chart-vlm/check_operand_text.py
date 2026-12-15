"""Post hoc no-image control: keep every word, group duplicate requests, recheck two visual pairs."""

import argparse
from collections import defaultdict
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from operand_inputs import BASELINE, MODELS, PROTOCOL, verify_protocol
from run_operand_dev import request_hash
from run_prefix_dev import PLAN, check, check_hash, generate, load_json, prepare, prompt_inputs, read_cases, sha256
from score_operand_dev import PLAN_HASH, scored, verify


REPEAT = tuple("point-dev-" + k for k in ("03-01", "03-00", "01-11", "01-10"))


def pairs(cases, prompts):
    by_text = defaultdict(list)
    for k in cases:
        by_text[prompts[k]["given"]].append(k)
    check(len(by_text) == 16, "expected 16 distinct texts")
    groups = {}
    for text, keys in by_text.items():
        check(len(keys) == 2, "ambiguous text group")
        a, b = (cases[k] for k in keys)
        check(a["scene_id"] == b["scene_id"] and a["operands"] == b["operands"]
              and a["expected"] == b["expected"] and a["labels"] == b["labels"]
              and a["distractor_label"] == b["distractor_label"]
              and a["distractor_label"] not in a["operand_labels"], "mismatched text pair")
        moved = [label for label, va, vb in zip(a["labels"], a["values"], b["values"], strict=True) if va != vb]
        check(moved == [a["distractor_label"]], "expected one unasked point to move")
        groups[keys[0]] = (keys, text)
    return groups


def text_response(model, processor, config, key, text, system):
    messages = [{"role": role, "content": [{"type": "text", "text": body}]}
                for role, body in (("system", system), ("user", text))]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], return_tensors="pt").to("cuda:0")
    check(set(batch) == {"input_ids", "attention_mask"}, "unexpected visual inputs")
    size = batch.input_ids.shape[1]
    seq = model.generate(**batch, generation_config=config, use_model_defaults=False)
    ids = seq[0, size:].tolist()
    text = processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(case_id=key, input_tokens=size, generated_tokens=len(ids),
                ends_with_eos=ids[-1] == processor.tokenizer.eos_token_id, output=text)


def run(args):
    import PIL
    import peft
    import torch
    import torchvision
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cases, expected_weights, baseline, prompts = verify_protocol(args.manifest)
    charts, weights, prior = prepare(args)
    images = {k: image for k, _, image in charts if k in cases}
    check(list(images) == list(cases) and expected_weights == weights, "wrong panel")
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == prior["software"] and peft.__version__ == load_json(PLAN)["peft"], "unexpected software")
    snapshot = args.model_snapshot.resolve()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    system = prior["generation"]["system_prompt"]
    check(prior["model_config"] == dict(dtype="bfloat16", attention="sdpa", batch_size=1)
          and prior["generation"] == dict(system_prompt=system, do_sample=False, use_model_defaults=False,
                                         max_new_tokens=64), "different decoding setup")
    print("Verified model, charts, generation settings and software.", flush=True)
    groups = pairs(cases, prompts)
    args.root.mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        count = 0
        if name in weights:
            adapter = args.reference / "train" / name / "adapter"
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
            expected = load_file(adapter / "adapter_model.safetensors")
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            check(expected.keys() == actual.keys() and len(expected) == 224, "wrong adapter")
            for k, v in actual.items():
                check(v.dtype == expected[k].dtype and torch.equal(v.cpu(), expected[k]), k)
                count += 1
            del actual, expected, v
        reference = verify(args.root.parent / "run" / name / "given", name, "given", False,
                           prompts, baseline[name], weights)
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = prior["generation"]["max_new_tokens"]
        target = args.root / name
        target.mkdir()
        with torch.inference_mode():
            rows = [text_response(model, processor, config, k, text, system) for k, (_, text) in groups.items()]
            repeats = []
            for k in REPEAT:
                inputs = prompt_inputs(processor, prompts[k]["given"], images[k], system).to("cuda:0")
                row = generate(model, inputs, config, processor.tokenizer, [], k)
                check(row == reference[k], "visual recheck changed: " + k)
                repeats.append(row)
        for filename, data in (("text.jsonl", rows), ("visual.jsonl", repeats)):
            (target / filename).write_bytes(b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode()
                                                      for r in data))
        receipt = dict(model=name, exact_loaded_tensors=count, adapter_sha256=weights.get(name),
                       weight_sha256=prior["weight_sha256"], software=software, generation=prior["generation"],
                       prompt_hash=request_hash({k: text for k, (_, text) in groups.items()}),
                       text_sha256=sha256(target / "text.jsonl"), visual_sha256=sha256(target / "visual.jsonl"),
                       source_sha256=sha256(Path(__file__)), protocol_sha256=sha256(PROTOCOL))
        (target / "run-receipt.json").write_bytes((json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode())
        print(name, len(rows), "text prompts,", len(repeats), "visual repeats", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def analyze(folder, manifest):
    check_hash(PROTOCOL, PLAN_HASH)
    cases, weights, baseline, prompts = verify_protocol(manifest)
    groups = pairs(cases, prompts)
    report = dict(scope="Post hoc. Sixteen distinct supplied prompts without an image. Retain references to the "
                        "chart and the original system instructions. Do not count duplicate pictures as text runs.",
                  models={})
    for name in MODELS:
        source = folder.parent / "run" / name / "given"
        visual = verify(source, name, "given", False, prompts, baseline[name], weights)
        prior = load_json(BASELINE / "run" / name / "original" / "run-receipt.json")
        directory = folder / name
        receipt = load_json(directory / "run-receipt.json")
        expected = dict(model=name, exact_loaded_tensors=0 if name == "base" else 224,
                        adapter_sha256=weights.get(name), weight_sha256=prior["weight_sha256"],
                        software=prior["software"], generation=prior["generation"],
                        prompt_hash=request_hash({k: text for k, (_, text) in groups.items()}),
                        text_sha256=sha256(directory / "text.jsonl"), visual_sha256=sha256(directory / "visual.jsonl"),
                        source_sha256=sha256(Path(__file__)), protocol_sha256=PLAN_HASH)
        check(receipt == expected, "unexpected text control receipt")
        again = read_cases(directory / "visual.jsonl")
        check(tuple(again) == REPEAT and all(again[k] == visual[k] for k in REPEAT), "visual repeat mismatch")
        texts = read_cases(directory / "text.jsonl")
        check(list(texts) == list(groups), "wrong or missing text prompts")
        rows = []
        for k, (keys, _) in groups.items():
            t = texts[k]
            check(0 < t["input_tokens"] < visual[k]["input_tokens"]
                  and 0 < t["generated_tokens"] <= prior["generation"]["max_new_tokens"]
                  and t["ends_with_eos"] is True, "unexpected text length")
            answer = scored(t, cases[k])
            responses = [scored(visual[key], cases[key]) for key in keys]
            rows.append(dict(ids=keys, labelled=cases[k]["value_labels"], expected=cases[k]["expected"],
                             visual=[r["answer"] for r in responses], visual_status=[r["strict"] for r in responses],
                             text_answer=answer["answer"], text_status=answer["strict"]))
        report["models"][name] = dict(
            visual_repeats=len(again), unique_texts=len(rows),
            text_correct=sum(r["text_status"] == "correct" for r in rows),
            text_axis_correct=sum(not r["labelled"] and r["text_status"] == "correct" for r in rows),
            different_visual_answers=[r["ids"] for r in rows if r["visual"][0] != r["visual"][1]], rows=rows)
    return (json.dumps(report, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "data", "manifest", "reference", "model-snapshot"):
        parser.add_argument("--" + flag, type=Path, required=flag in ("root", "manifest"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        if not all((args.data, args.reference, args.model_snapshot)):
            parser.error("supply the chart panel, model snapshot and training folder")
        check_hash(PROTOCOL, PLAN_HASH)
        run(args)
    content = analyze(args.root, args.manifest)
    path = args.root / "summary.json"
    if args.replay:
        check(path.read_bytes() == content, "different no-image analysis")
    else:
        path.write_bytes(content)
    print("Verified matched text-only results and visual repeats.")
