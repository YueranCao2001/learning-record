"""Free generation of paired chart answers. No development values in any prompt."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from audit_unit_pixels import PLAN, digest, prompt_inputs
from build_unit_shift import PROJECT, ROOT, lines
from prepare_operand_labels import manifests
from run_digit_shift import ARMS, check, check_hash, load_json, load_model, sha256

PROTOCOL = PROJECT / "joint-answer-protocol.json"
PIN = "96156aeeae1ea1b4363c7a96d7c2bbeb8ff78b4f30cfc8b7bc737c5b32e42add"
LABELS = ROOT.parent / "operand-labels"
ORDERS = ("reads_first", "answer_first")


def design():
    from run_digit_shift import sources

    check_hash(PROTOCOL, PIN)
    study = load_json(PROTOCOL)
    for f, value in study["files"].items():
        check_hash(PROJECT / f, value)
    prompts = study["systems"]
    check(tuple(prompts) == ORDERS and tuple(study["arms"]) == ARMS, "protocol arms")
    images = load_json(LABELS / "data/labels.json")
    cases, refs, old, _ = manifests(images)
    panel = sources()[1]
    system = refs["base"]["generation"]["system_prompt"]
    jobs = {}
    for k, case in cases.items():
        check(case["operands"][0] > case["operands"][1] and
              case["question"].index(case["operand_labels"][0]) < case["question"].index(case["operand_labels"][1]),
              "question order")
        for condition in ("plain", "both"):
            is_plain = condition == "plain"
            image = case["image_path"] if is_plain else ("both/" + k + ".png")
            value = images["images"][k]["original" if is_plain else "both"]
            for task in ORDERS if is_plain else (*ORDERS, "high", "low"):
                key = k if task in ORDERS else k + "-" + task
                question = panel[key]["question"]
                if task not in ORDERS:
                    check(panel[key]["read_label"] == case["operand_labels"][int(task == "low")], key)
                jobs[k + "/" + condition + "/" + task] = dict(
                    case=k, condition=condition, task=task, image=image, sha256=value,
                    system=prompts.get(task, system), question=question)
    check(len(jobs) == 144, "question count")
    return cases, jobs, refs, old


def predict(model, proc, batch, config, key):
    n = batch.input_ids.shape[1]
    output = model.generate(**batch, generation_config=config, use_model_defaults=False)
    tokens = output[0, n:].tolist()
    return dict(id=key, input_tokens=n, tokens=tokens, grid=batch.image_grid_thw[0].tolist(),
                ended=tokens[-1] == proc.tokenizer.eos_token_id,
                output=proc.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False))


def run(args):
    import PIL
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor

    cases, jobs, refs, old = design()
    ref = refs["base"]
    check_hash(args.data / "combined.jsonl", ref["manifest_sha256"])
    check_hash(args.labels / "labels.json", sha256(LABELS / "data/labels.json"))
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == ref["revision"], "snapshot")
    check_hash(snapshot / "model.safetensors", ref["weight_sha256"])
    for f, value in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / f, value)
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == ref["software"], "environment")
    proc = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    pixel_ref = load_json(ROOT / "pixels.json")["pixels"]
    receipt = dict(protocol=PIN, runner=sha256(Path(__file__)), software=software, gpu=torch.cuda.get_device_name(),
                   reverse=args.reverse, files={}, pixels={}, eos=proc.tokenizer.eos_token_id)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    for arm in (reversed(ARMS) if args.reverse else ARMS):
        model = load_model(snapshot, args.adapter, refs[arm])
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = ref["generation"]["max_new_tokens"]
        check(config.max_new_tokens == 64, "length limit")
        rows = {}
        with torch.inference_mode():
            for key in (reversed(jobs) if args.reverse else jobs):
                job = jobs[key]
                original = job["condition"] == "plain"
                path = (args.data if original else args.labels) / job["image"]
                check_hash(path, job["sha256"])
                batch = prompt_inputs(proc, job["question"], path, job["system"])
                value = digest(batch.pixel_values)
                k = job["case"]
                check((value == pixel_ref[k]) == original, "wrong processor input")
                check(receipt["pixels"].setdefault(job["image"], value) == value, "pixel drift")
                check(batch.image_grid_thw.tolist() == [old[arm][k]["image_grid_thw"]], "grid")
                if job["task"] not in ORDERS:
                    check(batch.input_ids.shape[1] == old[arm][k + "-" + job["task"]]["input_tokens"], "length")
                rows[key] = predict(model, proc, batch.to("cuda:0"), config, key)
                if len(rows) % 24 == 0:
                    print(arm, len(rows), flush=True)
        path = args.output / (arm + ".jsonl")
        path.write_bytes(lines(rows[k] for k in jobs))
        receipt["files"][path.name] = sha256(path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    check(len(receipt["pixels"]) == 48, "input count")
    (args.output / "receipt.json").write_bytes((json.dumps(receipt, sort_keys=True, indent=1) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "labels", "model-snapshot", "adapter", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--reverse", action="store_true")
    run(cli.parse_args())
