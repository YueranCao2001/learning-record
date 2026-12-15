"""Run the two fixed opening tokens on the same 64 questions in three frozen models."""
import argparse
import gc
from pathlib import Path

from build_mirror import PREVIOUS, frozen
from build_offset import PROJECT, check, check_hash, encode, lines, load_json, sha256
from mirror_openings import HEADERS, NAMES, replay
from score_small_fit import read

MIRROR = PREVIOUS.parent / "mirror"
FREE = dict(zip(NAMES, (PREVIOUS / "run/base", PREVIOUS / "run/e4", MIRROR / "run/e4"), strict=True))
PLAN = PROJECT / "openings-protocol.json"
STEM = [73594, 2236, 198, 515, 220, 330, 9217, 788]
PATHS = {"integer": STEM + [220], "string": STEM + [330]}
PARTS = ("all", "repeat")


def route(text):
    if text.startswith(HEADERS["string"]):
        return "string"
    if text.startswith(HEADERS["integer"]):
        return "integer"
    return "outside"


def inputs():
    meta, _, cases, _, _, pf = frozen()
    refs, free, sources = {}, {}, {}
    for name, folder in FREE.items():
        refs[name] = load_json(folder / "run-receipt.json")
        check(refs[name]["manifest_sha256"] == meta["manifest_sha256"]["combined.jsonl"] and
              refs[name]["cases"] == 64 and all(refs[name][field] == refs["base"][field] for field in
                  ("model_id", "revision", "weight_sha256", "model_config", "generation", "runner_sha256",
                   "software")), "different free generation settings")
        if name == "base":
            check("adapter_sha256" not in refs[name], "baseline has adapter")
        else:
            receipt = load_json(folder.parents[1] / "train/train-receipt.json")
            check(refs[name]["adapter_sha256"] == receipt["checkpoints"]["e4"]["artifact_sha256"],
                  "not the fourth checkpoint")
        rows = read(folder / "predictions.jsonl")
        check([r["case_id"] for r in rows] == list(cases), "free answer coverage")
        free[name] = {r["case_id"]: r for r in rows}
        for filename in ("predictions.jsonl", "run-receipt.json"):
            path = folder / filename
            sources[path.relative_to(PROJECT).as_posix()] = sha256(path)
    for filename in ("run_openings.py", "mirror_openings.py", "build_mirror.py", "mirror-protocol.json",
                     "run_baseline.py", "run_digit_shift.py", "run_prefix_dev.py", "small_fit_metrics.py",
                     "score_mirror.py", "score_operand_labels.py", "score_difference_v2.py"):
        sources[filename] = sha256(PROJECT / filename)
    for path in (MIRROR / "openings.jsonl", PREVIOUS / "rain/inputs.json"):
        sources[path.relative_to(PROJECT).as_posix()] = sha256(path)
    repeat = [k for k, r in cases.items() if r["variant"] == "00" and k.endswith("-" + r["target_role"])]
    check(len(repeat) == 8 and len({cases[k]["scene_id"] for k in repeat}) == 8, "repeat")
    groups = {"rain": [], "bar": [], "line": []}
    for k, r in cases.items():
        groups["rain" if r["scene_id"] == "train-point-09" else r["chart_type"]].append(k)
    check([len(g) for g in groups.values()] == [8, 32, 24], "stratum sizes")
    plan = dict(files=sources, manifest=meta["manifest_sha256"]["combined.jsonl"], headers=HEADERS,
                paths=PATHS, arms=list(NAMES), groups=groups, repeat=repeat,
                decision=dict(exclude="rain", strata=["bar", "line"], unit="per_model",
                              primary="integer_vs_string", practical="integer_vs_free",
                              per_stratum="strict exact gain and zero newly invalid normalized answers",
                              separate_free_outside=True, diagnostic_only=True, release=False))
    return plan, cases, refs, free, pf


def checked():
    values = inputs()
    check(values[0] == load_json(PLAN), "opening protocol drift")
    return values


def run(args):
    import torch
    import transformers
    from run_baseline import SYSTEM_PROMPT, MODEL_REVISION, WEIGHTS_SHA256
    from run_digit_shift import load_model
    from run_prefix_dev import prompt_inputs

    plan, cases, refs, free, pf = checked()
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == MODEL_REVISION and refs["base"]["generation"]["system_prompt"] == SYSTEM_PROMPT,
          "wrong model or prompt")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    for filename, expected in pf["processor_files_sha256"].items():
        check_hash(snapshot / filename, expected)
    check_hash(args.source / "data/combined.jsonl", plan["manifest"])
    processor = transformers.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tokenizer = processor.tokenizer
    for mode, header in HEADERS.items():
        check(tokenizer.encode(header, add_special_tokens=False) == PATHS[mode] and
              all(tokenizer.encode(header + str(d), add_special_tokens=False) == PATHS[mode]+[15+d]
                  for d in range(10)), "unexpected token boundary")
    keys = list(cases) if args.part == "all" else plan["repeat"]
    for key in keys:
        check_hash(args.source / "data" / cases[key]["image_path"], cases[key]["image_sha256"])
    version = dict(torch=str(torch.__version__), transformers=transformers.__version__)
    check(all(refs["base"]["software"][k] == v for k, v in version.items()), "inference versions")
    dest = args.root / args.part
    dest.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        ref = refs[name]
        path = dest / (name + ".jsonl")
        check(not path.exists(), "output already exists: " + name)
        origin = args.mirror if name == "B_e4" else args.source
        model = load_model(snapshot, origin / "train/e4/adapter", ref)
        result = []
        for key in keys:
            case, previous = cases[key], free[name][key]
            prompt = prompt_inputs(processor, case["question"], args.source / "data" / case["image_path"],
                                   SYSTEM_PROMPT).to("cuda:0")
            check(prompt.input_ids.shape[1] == previous["input_tokens"] and
                  prompt.image_grid_thw.tolist() == [previous["image_grid_thw"]], "wrong prompt shape")
            tokens = tokenizer.encode(previous["output"], add_special_tokens=False)[:len(STEM)+1]
            actual = next((mode for mode, path_ids in PATHS.items() if path_ids == tokens), "outside")
            check(actual == route(previous["output"]), "ambiguous free prefix")
            with torch.inference_mode():
                pair = {mode: replay(model, prompt, tokenizer, PATHS, len(STEM), mode,
                                     ref["generation"]["max_new_tokens"]) for mode in HEADERS}
            check(pair["integer"]["branch"] == pair["string"]["branch"] and
                  pair["integer"]["top"] == pair["string"]["top"], "divergent shared history")
            if actual != "outside":
                check(pair[actual]["text"] == previous["output"], "free path changed: " + key)
            result.append(dict(case_id=key, free_ids=tokens, **pair))
            if len(result) % 8 == 0:
                print(name, args.part, len(result), "/", len(keys), flush=True)
        with path.open("xb") as f:
            f.write(lines(result))
        receipt = dict(protocol_sha256=sha256(PLAN), model=name, part=args.part, n=len(result),
                       base=ref["weight_sha256"], adapter=ref.get("adapter_sha256"), software=version,
                       rows_sha256=sha256(path))
        with (dest / (name + ".json")).open("xb") as f:
            f.write(encode(receipt))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-snapshot", "source", "mirror", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--models", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--part", choices=PARTS, default="all")
    run(parser.parse_args())
