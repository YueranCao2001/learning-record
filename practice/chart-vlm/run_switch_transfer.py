"""Run the same four layouts on the remaining unlabelled offset training scenes."""
import argparse
import gc
import hashlib
from copy import deepcopy
from pathlib import Path

from build_offset import OUT, PROJECT, check, check_hash, encode, lines, sha256
from run_live_switch import FROM, LAYOUTS, NAMES, TO, Switch, frozen, layout
from train_offset import prepare_offset

SCENES = tuple("train-point-%02d" % i for i in (4, 8, 10, 14))


def inputs():
    _, original, refs, _, pf = frozen()
    pool = prepare_offset(OUT / "inputs.json")[3]
    seen = {r["scene_id"] for r in original.values()}
    rows = {k: r for k, r in pool.items() if not r["value_labels"] and r["task"] == "read"
            and r["scene_id"] not in seen}
    check(len(rows) == 32 and {r["scene_id"] for r in rows.values()} == set(SCENES) and
          len({r["image_sha256"] for r in rows.values()}) == 16 and
          all(r["split"] == "train" for r in rows.values()), "wrong supplement")
    for field in ("source_group", "image_sha256", "question"):
        check(not {r[field] for r in original.values()} & {r[field] for r in rows.values()},
              "overlap: " + field)
    for sid in SCENES:
        for d in "01":
            a, b = (pool[sid + "-" + x + d] for x in "01")
            j = int(a["target_role"] == "low")
            check(abs(a["operands"][j] - b["operands"][j]) == 1 and
                  a["operands"][1-j] == b["operands"][1-j], "wrong movement")
    return rows, refs, pf


def receipt(name, cases, ref):
    return dict(model=name, cases_sha256=hashlib.sha256(lines(cases.values())).hexdigest(),
                script_sha256=sha256(Path(__file__)), switch_sha256=sha256(PROJECT / "run_live_switch.py"),
                generation=ref["generation"], base=ref["weight_sha256"], adapter=ref.get("adapter_sha256"),
                n=len(cases), scenes=list(SCENES))


def decode(model, tokenizer, prompt, config, enabled):
    import torch

    length = prompt.input_ids.shape[1]
    hook = Switch(length, True)
    with torch.inference_mode():
        reply = model.generate(**prompt, generation_config=config, use_model_defaults=False,
                               logits_processor=[hook] if enabled else [])
    ids = reply.sequences[0, length:].tolist()
    raw = torch.cat(reply.logits).float()
    check(torch.isfinite(raw).all().item(), "nonfinite logits")
    greedy = raw.argmax(-1).tolist()
    check([i+1 for i, (a, b) in enumerate(zip(ids, greedy, strict=True)) if a != b] == hook.edited,
          "unplanned edit")
    tag = layout(ids)
    pos = len(LAYOUTS[tag]) if tag else None
    scores = [raw[pos, TO].item(), raw[pos, FROM].item()] if tag and pos < len(ids) else None
    return dict(output=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                ids=ids, greedy=greedy, scores=scores)


def run(args):
    import torch
    import transformers
    from run_baseline import SYSTEM_PROMPT, MODEL_REVISION, WEIGHTS_SHA256
    from run_digit_shift import load_model
    from run_prefix_dev import prompt_inputs

    cases, refs, pf = inputs()
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == MODEL_REVISION and SYSTEM_PROMPT == refs["base"]["generation"]["system_prompt"],
          "model or prompt")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    check_hash(args.data / "inputs.json", sha256(OUT / "inputs.json"))
    for name, h in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, h)
    for c in cases.values():
        check_hash(args.data / c["image_path"], c["image_sha256"])
    check(str(torch.__version__) == refs["base"]["software"]["torch"] and
          transformers.__version__ == refs["base"]["software"]["transformers"], "software")
    processor = transformers.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    dest = args.root / "transfer"
    dest.mkdir(exist_ok=True)
    for name in args.models:
        ref = refs[name]
        path = dest / (name + ".jsonl")
        check(not path.exists(), "choose a fresh output")
        source = args.mirror if name == "B_e4" else args.source
        model = load_model(snapshot, source / "train/e4/adapter", ref)
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_k = config.top_p = None
        config.max_new_tokens = ref["generation"]["max_new_tokens"]
        config.return_dict_in_generate = config.output_logits = True
        records = []
        for k, c in cases.items():
            prompt = prompt_inputs(processor, c["question"], args.data / c["image_path"], SYSTEM_PROMPT).to("cuda:0")
            pair = {mode: decode(model, processor.tokenizer, prompt, config, mode == "extended")
                    for mode in ("free", "extended")}
            records.append(dict(case_id=k, **pair))
            if len(records) % 8 == 0:
                print(name, "paired", len(records), "/", len(cases), flush=True)
        with path.open("xb") as f:
            f.write(lines(records))
        with path.with_suffix(".json").open("xb") as f:
            f.write(encode(dict(receipt(name, cases, ref), rows_sha256=sha256(path))))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("model-snapshot", "source", "mirror", "root", "data"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    run(cli.parse_args())
