"""Greedy numeric decoding with one optional edit, without supplying an answer prefix."""
import argparse
import gc
from copy import deepcopy
from pathlib import Path

from build_offset import PROJECT, check, check_hash, encode, lines, load_json, sha256
from run_openings import MIRROR, NAMES, PATHS, STEM, checked, read

OLD = MIRROR.parent / "openings"
PLAN = PROJECT / "live-switch-protocol.json"
PEACH = ["train-point-02-01-low", "train-point-02-11-low"]
FROM, TO = PATHS["string"][-1], PATHS["integer"][-1]
# Histories end at the colon. The alternate layouts were observed before this run.
LAYOUTS = {"fenced_lines": STEM, "plain_lines": [515, 220, 330, 9217, 788],
           "plain_compact": [4913, 9217, 788], "fenced_compact": [73594, 2236, 198, 4913, 9217, 788]}
PARTS = ("all", "repeat", "alternate")


def layout(ids):
    return next((name for name, stem in LAYOUTS.items() if ids[:len(stem)] == stem), None)


def plan_inputs():
    old, cases, refs, free, pf = checked()
    sources = {name: sha256(PROJECT / name) for name in (
        "run_live_switch.py", "run_openings.py", "score_openings.py", "simulate_opening.py",
        "opening_motion.py", "run_prefix_dev.py", "run_digit_shift.py", "openings-protocol.json")}
    alternate = {}
    for name in NAMES:
        path = OLD / "all" / (name + ".jsonl")
        sources[path.relative_to(PROJECT).as_posix()] = sha256(path)
        rows = read(path)
        check([r["case_id"] for r in rows] == list(cases), "opening coverage")
        alternate[name] = [r["case_id"] for r in rows if r["free_ids"] not in PATHS.values()]
    estimate = OLD / "scores/route.json"
    sources[estimate.relative_to(PROJECT).as_posix()] = sha256(estimate)
    meta = dict(sources=sources, models=list(NAMES), manifest=old["manifest"],
                primary=dict(stem=STEM, position=9, before=FROM, after=TO, no_prefix_forcing=True),
                repeat=old["repeat"] + PEACH, exploratory=dict(layouts=LAYOUTS, only_outside=alternate),
                evaluation=dict(exclude_scene="train-point-09", by_chart=["bar", "line"],
                    check_exact_match_to_offline=True, require_gain_each_chart=True,
                    max_new_invalid=0, max_new_fixed_changes=0,
                    reject_shared_rule_if_added_fixed_change=True,
                    exploratory_cannot_rescue_primary=True, release_candidate=False))
    return meta, cases, refs, free, pf


def frozen():
    inputs = plan_inputs()
    check(inputs[0] == load_json(PLAN), "switch protocol drift")
    return inputs


def keys_for(plan, cases, part, name):
    check(part in PARTS and name in NAMES, "bad panel")
    if part == "alternate":
        return plan["exploratory"]["only_outside"][name]
    return plan["repeat"] if part == "repeat" else list(cases)


def decide(history, winner, alternate=False):
    allowed = LAYOUTS.values() if alternate else (STEM,)
    return TO if winner == FROM and history in allowed else winner


class Switch:
    """Only the generated history and the current scores reach this hook."""
    def __init__(self, prompt_size, alternate):
        self.start = prompt_size
        self.alternate = alternate
        self.lengths = {len(s) for s in LAYOUTS.values()} if alternate else {len(STEM)}
        self.edited = []

    def __call__(self, input_ids, scores):
        n = input_ids.shape[1] - self.start
        if n not in self.lengths:
            return scores
        check(input_ids.shape[0] == scores.shape[0] == 1, "single sample required")
        winner = int(scores[0].argmax().item())
        choice = decide(input_ids[0, self.start:].tolist(), winner, self.alternate)
        if choice == winner:
            return scores
        check(not self.edited, "more than one edit")
        self.edited.append(n+1)
        updated = scores.new_full(scores.shape, float("-inf"))
        updated[0, choice] = 0
        return updated


def generate(model, processor, prompt, limit, alternate):
    import torch

    size = prompt.input_ids.shape[1]
    hook = Switch(size, alternate)
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = config.top_k = config.top_p = None
    config.max_new_tokens = limit
    config.return_dict_in_generate = config.output_logits = True
    with torch.inference_mode():
        reply = model.generate(**prompt, generation_config=config, use_model_defaults=False,
                               logits_processor=[hook])
    ids = reply.sequences[0, size:].tolist()
    raw = torch.cat(reply.logits).float()
    check(len(ids) == len(raw) and torch.isfinite(raw).all().item(), "bad generation")
    greedy = raw.argmax(-1).tolist()
    changed = [i+1 for i, (x, y) in enumerate(zip(greedy, ids, strict=True)) if x != y]
    check(changed == hook.edited, "unexpected token intervention")
    opening = layout(ids)
    if alternate:
        check(opening is not None, "unknown exploratory path")
    index = len(LAYOUTS[opening]) if alternate else len(STEM)
    check(len(ids) > index, "generation ended before the decision")
    text = processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(output=text, generated_ids=ids, raw_argmax=greedy, before=greedy[index],
                position=index+1, layout=opening, triggered=bool(changed),
                scores=dict(integer=raw[index, TO].item(), string=raw[index, FROM].item()),
                top_score=raw[index, greedy[index]].item())


def run(args):
    import torch
    import transformers
    from run_baseline import SYSTEM_PROMPT, MODEL_REVISION, WEIGHTS_SHA256
    from run_digit_shift import load_model
    from run_prefix_dev import prompt_inputs

    plan, cases, refs, free, pf = frozen()
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == MODEL_REVISION and refs["base"]["generation"]["system_prompt"] == SYSTEM_PROMPT,
          "wrong model or prompt")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    check_hash(args.source / "data/combined.jsonl", plan["manifest"])
    for filename, expected in pf["processor_files_sha256"].items():
        check_hash(snapshot / filename, expected)
    for c in cases.values():
        check_hash(args.source / "data" / c["image_path"], c["image_sha256"])
    processor = transformers.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    versions = dict(torch=str(torch.__version__), transformers=transformers.__version__)
    check(all(refs["base"]["software"][k] == v for k, v in versions.items()), "software drift")
    for stem in LAYOUTS.values():
        for token, ending in ((FROM, '": "'), (TO, '": ')):
            text = processor.tokenizer.decode(stem+[token], clean_up_tokenization_spaces=False)
            check(text.endswith(ending) and processor.tokenizer.encode(text, add_special_tokens=False) ==
                  stem+[token], "layout does not round-trip")
    for name in args.models:
        origin = args.mirror if name == "B_e4" else args.source
        ref = refs[name]
        model = load_model(snapshot, origin / "train/e4/adapter", ref)
        for part in args.parts:
            dest = args.root / part
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / (name + ".jsonl")
            check(not path.exists(), "choose fresh output for " + part + "/" + name)
            keys = keys_for(plan, cases, part, name)
            records = []
            for k in keys:
                case = cases[k]
                image = args.source / "data" / case["image_path"]
                prompt = prompt_inputs(processor, case["question"], image, SYSTEM_PROMPT).to("cuda:0")
                check(prompt.input_ids.shape[1] == free[name][k]["input_tokens"] and
                      prompt.image_grid_thw.tolist() == [free[name][k]["image_grid_thw"]], "prompt shape")
                row = generate(model, processor, prompt, ref["generation"]["max_new_tokens"], part == "alternate")
                records.append(dict(case_id=k, **row))
                if len(records) % 8 == 0 or len(records) == len(keys):
                    print(name, part, len(records), "/", len(keys), flush=True)
            with path.open("xb") as file:
                file.write(lines(records))
            receipt = dict(model=name, part=part, count=len(keys), protocol=sha256(PLAN),
                           base=ref["weight_sha256"], adapter=ref.get("adapter_sha256"),
                           generation=ref["generation"], manifest=plan["manifest"], software=versions,
                           rows_sha256=sha256(path))
            with path.with_suffix(".json").open("xb") as file:
                file.write(encode(receipt))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("model-snapshot", "source", "mirror", "root"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--models", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--parts", choices=PARTS, nargs="+", default=["all"])
    run(parser.parse_args())
