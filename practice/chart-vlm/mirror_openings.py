"""Exploratory replay of two observed answer openings. No answer digits are supplied."""
import argparse
import gc
from copy import deepcopy
from pathlib import Path

from build_mirror import PREVIOUS
from build_offset import PROJECT, check, check_hash, encode, lines, load_json, sha256
from score_small_fit import read
from small_rain import charts

START = '\x60\x60\x60json\n{\n  "answer": '
HEADERS = {"integer": START, "string": START + '"'}
NAMES = ("base", "A_e4", "B_e4")


def inputs(root):
    cases, meta = charts(saved=load_json(PREVIOUS / "rain/inputs.json"))
    selected = {k: v for k, v in cases.items() if v["values"][3] in (51, 69)}
    check(len(selected) == 12 and all(k in selected for k in meta["anchors"]), "wrong rain selection")
    refs, free = {}, {}
    for name, source in zip(NAMES, (PREVIOUS / "rain/base", PREVIOUS / "rain/e4", root / "rain/e4"), strict=True):
        refs[name] = load_json(source / "run-receipt.json")
        check(refs[name]["manifest_sha256"] == meta["manifest_sha256"], "wrong rain data")
        free[name] = {r["case_id"]: r["output"] for r in read(source / "predictions.jsonl")}
    return selected, refs, free


def provenance(refs):
    return dict(headers=HEADERS, scripts={k: sha256(PROJECT / k) for k in
                ("mirror_openings.py", "run_digit_shift.py", "run_prefix_dev.py")},
                weights=refs["base"]["weight_sha256"],
                adapters={k: refs[k]["adapter_sha256"] for k in NAMES[1:]})


def replay(model, prompt, tokenizer, paths, index, mode, limit):
    import torch
    from run_digit_shift import ForcePrefix

    class OpeningOnly(ForcePrefix):
        # The original helper stopped after one unconstrained token.
        # Here every token following the opening must remain unconstrained.
        def __call__(self, input_ids, scores):
            if input_ids.shape[1] - self.start >= len(self.forced):
                return scores
            return super().__call__(input_ids, scores)

    prefix = paths[mode]
    length = prompt.input_ids.shape[1]
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = config.top_k = config.top_p = None
    config.return_dict_in_generate = config.output_logits = True
    config.max_new_tokens = limit
    out = model.generate(**prompt, generation_config=config, use_model_defaults=False,
                         logits_processor=[OpeningOnly(length, prefix)])
    actual = out.sequences[0, length:].tolist()
    check(actual[:len(prefix)] == prefix, "prefix drift")
    raw = torch.cat(out.logits).float()
    check(torch.isfinite(raw).all().item() and raw.argmax(-1)[len(prefix):].tolist() == actual[len(prefix):],
          "unexpected decoding")
    text = tokenizer.decode(actual, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    check(text.startswith(HEADERS[mode]), "output text drift")
    return dict(text=text, branch={k: raw[index, v[index]].item() for k, v in paths.items()},
                top=raw[index].argmax().item())


def run(snapshot, previous, root):
    import torch
    from transformers import AutoProcessor
    from run_baseline import SYSTEM_PROMPT, MODEL_REVISION, WEIGHTS_SHA256
    from run_digit_shift import load_model
    from run_prefix_dev import prompt_inputs
    from build_mirror import frozen

    selected, refs, _ = inputs(root)
    check(snapshot.name == MODEL_REVISION, "wrong revision")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    for file, expected in frozen()[-1]["processor_files_sha256"].items():
        check_hash(snapshot / file, expected)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tokenizer = processor.tokenizer
    paths = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in HEADERS.items()}
    check(all(tokenizer.encode(h + str(d), add_special_tokens=False) == paths[k] + [15+d]
              for k, h in HEADERS.items() for d in range(10)), "number boundary")
    index = next(i for i, (x, y) in enumerate(zip(*paths.values())) if x != y)
    check(all(len(p) == index + 1 for p in paths.values()), "more than one token changed")
    records = []
    for name in NAMES:
        directory = previous if name != "B_e4" else root
        model = load_model(snapshot, directory / "train/e4/adapter", refs[name])
        for k, case in selected.items():
            path = previous / "rain/data" / case["image_path"]
            check_hash(path, case["image_sha256"])
            prompt = prompt_inputs(processor, case["question"], path, SYSTEM_PROMPT).to("cuda:0")
            with torch.inference_mode():
                pair = {mode: replay(model, prompt, tokenizer, paths, index, mode,
                                     refs[name]["generation"]["max_new_tokens"]) for mode in HEADERS}
            check(pair["integer"]["branch"] == pair["string"]["branch"], "branch scores drift")
            records.append(dict(model=name, case_id=k, **pair))
        print(name, len(records), "pairs total", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with (root / "openings.jsonl").open("xb") as f:
        f.write(lines(records))
    with (root / "openings-receipt.json").open("xb") as f:
        f.write(encode(dict(provenance(refs), paths=paths, raw_sha256=sha256(root / "openings.jsonl"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-snapshot", "source", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.model_snapshot.resolve(), args.source, args.root)
