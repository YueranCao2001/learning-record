"""Verify that all four visual versions have identical non-pixel model inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from run_context_dev import TREATMENTS, check, check_hash, frozen, load_json, prompt_inputs, sha256
from run_prefix_dev import FREE, PLAN


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def audit(data, fixtures, snapshot):
    import torch
    from transformers import AutoProcessor

    for path, h in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / path, h)
    prior = load_json(FREE["base"] / "run-receipt.json")
    check(snapshot.resolve().name == prior["revision"], "wrong snapshot")
    system = prior["generation"]["system_prompt"]
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    cases, groups, _, meta = frozen(fixtures / "images.json")
    rows = {}
    for k, (ids, question) in groups.items():
        scene = cases[k]["scene_id"]
        paths = {key: data / cases[key]["image_path"] for key in ids}
        for key in ids:
            check_hash(paths[key], cases[key]["image_sha256"])
        for mode in TREATMENTS:
            paths[mode] = fixtures / mode / f"{scene}.png"
            check_hash(paths[mode], meta["scenes"][scene][mode])
        variants = {key: prompt_inputs(processor, question, path, system) for key, path in paths.items()}
        reference = variants[k]
        check(set(reference) == {"input_ids", "attention_mask", "image_grid_thw", "pixel_values"},
              "unexpected processor outputs")
        for item in variants.values():
            check(set(item) == set(reference) and all(torch.equal(reference[key], item[key])
                  for key in reference if key != "pixel_values"), "text or grid changed")
        pixels = {key: digest(item["pixel_values"]) for key, item in variants.items()}
        check(len(set(pixels.values())) == 4, "image intervention disappeared after processing")
        rows[k] = dict(tokens=reference.input_ids.shape[-1], grid=reference.image_grid_thw.tolist()[0],
                       shared_inputs={key: digest(tensor) for key, tensor in reference.items()
                                      if key != "pixel_values"}, pixels=pixels)
    return (json.dumps(dict(source_sha256=sha256(Path(__file__)), rows=rows), indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "fixtures", "model-snapshot", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    content = audit(args.data, args.fixtures, args.model_snapshot)
    with args.output.open("xb") as stream:
        stream.write(content)
    print("Matched input_ids, attention_mask and grid. Four distinct pixel tensors per question.")
