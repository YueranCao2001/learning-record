"""Train the one-unit arm with the same space template, initialization and example order."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from build_unit_shift import PROJECT, ROOT, build, check, check_hash, load_json, reference_data, sha256
from train_numeric_context import train

CONTROL = ROOT.parent / "numeric/train/space/train-receipt.json"
INPUT_SHA = "a65f1521d8cfb6a71a472f75c9e317defbd22e6a57fb007ba4c1042ffa966bbd"
CONTROL_SHA = "f32fd317d81d3131ba7ba7674de6783f48f1450f95291be829980621de1ef973"


def prepare():
    check_hash(ROOT / "inputs.json", INPUT_SHA)
    check_hash(CONTROL, CONTROL_SHA)
    meta = load_json(ROOT / "inputs.json")
    records = build(receipt=meta)
    check_hash(PROJECT / "train_numeric_context.py", load_json(CONTROL)["wrapper_sha256"])
    ref, pf, previous = reference_data()
    cases = records["train"]
    check(list(previous) == list(cases), "train order")
    # Only the number of decimal digit tokens may change in the compact preflight.
    # The original wrapper checks the decoded answer, every digit and the inserted space.
    for k, case in cases.items():
        old = previous[k]
        check(case["question"] == old["question"] and case["unit"] == old["unit"], "prompt mismatch")
        delta = len(str(case["expected"])) - len(str(old["expected"]))
        for field in ("input_tokens_by_case", "supervised_tokens_by_case"):
            pf[field][k] += delta
    return ref, pf, records, meta["train"]["files"]["combined.jsonl"]


def details():
    return dict(unit_input_sha256=INPUT_SHA, control_sha256=CONTROL_SHA, unit_trainer_sha256=sha256(Path(__file__)),
                wrapper_sha256=sha256(PROJECT / "train_numeric_context.py"),
                arm="unit", mask_policy="full_assistant_including_eos", response_format=load_json(CONTROL)["response_format"])


def audit(run, pf, cases, manifest):
    control = load_json(CONTROL)
    for key in ("model_id", "revision", "weight_sha256", "trainer_sha256", "seed", "training_cases",
                "steps", "optimizer", "lora", "execution", "trainable_parameters", "parameter_sha256_before"):
        check(run[key] == control[key], f"changed training parameter: {key}")
    check(all(run[k] == v for k, v in details().items()) and run["manifest_sha256"] == manifest,
          "wrong unit training run")
    for step, previous in zip(run["step_logs"], control["step_logs"], strict=True):
        key = previous["case_id"]
        check(step["case_id"] == key and step["step"] == previous["step"], "changed sample order")
        check(step["supervised_tokens"] == pf["supervised_tokens_by_case"][key] + 1, f"changed mask: {key}")
    check(len(cases) == 192 and run["supervised_tokens"] == 2294, "token count")
    check(run["artifact_sha256"]["adapter_model.safetensors"] != control["artifact_sha256"]["adapter_model.safetensors"],
          "duplicate weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("model-snapshot", "manifest", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    ref, pf, records, digest = prepare()
    check_hash(args.manifest, digest)
    check(not args.output.exists(), "use new output")
    for name, value in pf["processor_files_sha256"].items():
        check_hash(args.model_snapshot / name, value)
    import train_lora

    config = SimpleNamespace(**vars(args), steps=192, seed=608, lr=5e-7, arm="space")
    train(train_lora, config, ref, pf, records["train"])
    path = args.output / "train-receipt.json"
    receipt = load_json(path)
    receipt.update(details())
    audit(receipt, pf, records["train"], digest)
    path.write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    print("Matched starting weights and all 192 steps. Supervised tokens:", receipt["supervised_tokens"])
