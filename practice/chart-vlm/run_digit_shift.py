"""Trace next-digit logits at matched histories on the frozen one-unit development panel."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from audit_unit_pixels import PLAN, digest, prompt_inputs
from build_unit_shift import PROJECT, ROOT, lines
from train_unit_shift import check, check_hash, load_json, prepare, sha256

PROTOCOL = PROJECT / "digit-shift-protocol.json"
PIN = "4407d324be860e43d65de8e86acbbeff82e0b918909d3de167f19f8cfe054dd7"
ARMS = ("base", "unit")


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def sources():
    check_hash(PROTOCOL, PIN)
    plan = load_json(PROTOCOL)
    for name, value in plan["files"].items():
        check_hash(PROJECT / name, value)
    cases = prepare()[2]["micro"]
    check(tuple(plan["arms"]) == ARMS and len(cases) == plan["questions_per_arm"], "case count")
    check(all(v["split"] == "dev" and str(v["expected"]).isdigit() for v in cases.values()), "data")
    refs, free = {}, {}
    for arm in ARMS:
        folder = ROOT / "micro" / arm
        ref = refs[arm] = load_json(folder / "run-receipt.json")
        rows = read_rows(folder / "predictions.jsonl")
        check([r["case_id"] for r in rows] == list(cases), "free order")
        check(all(ref[k] == refs["base"][k] for k in
                  ("software", "weight_sha256", "revision", "manifest_sha256", "generation")), "arm drift")
        free[arm] = {r["case_id"]: r for r in rows}
    return plan, cases, refs, free


def load_model(snapshot, adapter, ref):
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    if "adapter_sha256" in ref:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        for filename, value in ref["adapter_sha256"].items():
            check_hash(adapter / filename, value)
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
        stored = load_file(adapter / "adapter_model.safetensors")
        active = get_peft_model_state_dict(model, save_embedding_layers=False)
        check(len(active) == 224 and active.keys() == stored.keys() and
              all(t.dtype == stored[k].dtype and torch.equal(t.cpu(), stored[k]) for k, t in active.items()),
              "loaded adapter mismatch")
    return model


class ForcePrefix:
    """Replace scores on a copy. Never modify the raw next-token logits."""
    def __init__(self, prompt_size, forced):
        self.start = prompt_size
        self.forced = forced

    def __call__(self, input_ids, scores):
        index = input_ids.shape[1] - self.start
        if index == len(self.forced):
            return scores
        selected = scores.new_full(scores.shape, float("-inf"))
        selected[:, self.forced[index]] = 0
        return selected


def trace(model, prompt, tokenizer, header, truth, free):
    import torch

    length = prompt.input_ids.shape[1]
    check(length == free["input_tokens"] and prompt.image_grid_thw.tolist() == [free["image_grid_thw"]],
          "input size")
    prefix = tokenizer.encode(header, add_special_tokens=False)
    path = prefix + [15 + int(c) for c in truth]
    check(tokenizer.encode(header + truth, add_special_tokens=False) == path, "retokenized digits")
    forced = path[:-1]
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    config.max_new_tokens = len(path)
    config.return_dict_in_generate = config.output_logits = True
    out = model.generate(**prompt, generation_config=config, use_model_defaults=False,
                         logits_processor=[ForcePrefix(length, forced)])
    emitted = out.sequences[0, length:].tolist()
    check(emitted[:-1] == forced and len(out.logits) == len(path), "prefix not enforced")
    scores = torch.cat(out.logits).float()
    check(torch.isfinite(scores).all().item(), "nonfinite logits")
    top = scores.argmax(-1).tolist()
    check(emitted[-1] == top[-1], "non-greedy last digit")
    digits = scores[len(prefix):]
    raw = digits[:, 15:25].tolist()
    maxima = digits.amax(-1)
    ties = (digits == maxima[:, None]).sum(-1).tolist()
    # Reference text is kept separately. Compare token ids only while histories agree.
    ref_ids = tokenizer.encode(free["output"], add_special_tokens=False)
    result = []
    for i in range(len(truth)):
        n = len(prefix) + i
        on_path = ref_ids[:n] == path[:n]
        if on_path:
            check(len(ref_ids) > n and top[:n + 1] == ref_ids[:n + 1], "greedy path mismatch")
        result.append(dict(logits=raw[i], top=top[n], peak=maxima[i].item(), ties=ties[i],
                           on_path=on_path))
    return dict(case_id=free["case_id"], digits=result)


def run(args):
    import PIL
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor

    protocol, cases, refs, free = sources()
    ref = refs["base"]
    check_hash(args.data / "combined.jsonl", ref["manifest_sha256"])
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == ref["revision"], "revision")
    check_hash(snapshot / "model.safetensors", ref["weight_sha256"])
    for f, value in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / f, value)
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == ref["software"], "environment")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tok = processor.tokenizer
    check(tok.encode(protocol["digits"], add_special_tokens=False) == list(range(15, 25)), "digit vocabulary")
    pixels = load_json(ROOT / "pixels.json")["pixels"]
    receipt = dict(protocol=PIN, runner=sha256(Path(__file__)), software=software, gpu=torch.cuda.get_device_name(),
                   reverse=args.reverse, files={})
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    for arm in (reversed(ARMS) if args.reverse else ARMS):
        model = load_model(snapshot, args.adapter, refs[arm])
        rows = {}
        with torch.inference_mode():
            for key in (reversed(cases) if args.reverse else cases):
                case = cases[key]
                path = args.data / case["image_path"]
                check_hash(path, case["image_sha256"])
                inputs = prompt_inputs(processor, case["question"], path, ref["generation"]["system_prompt"])
                check(digest(inputs.pixel_values) == pixels[path.stem], "image tensor mismatch")
                rows[key] = trace(model, inputs.to("cuda:0"), tok, protocol["prefix"],
                                  str(case["expected"]), free[arm][key])
                if len(rows) % 48 == 0:
                    print(arm, len(rows), flush=True)
        path = args.output / (arm + ".jsonl")
        path.write_bytes(lines(rows[k] for k in cases))
        receipt["files"][path.name] = sha256(path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (args.output / "receipt.json").write_bytes((json.dumps(receipt, indent=1) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "adapter", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--reverse", action="store_true")
    run(cli.parse_args())
