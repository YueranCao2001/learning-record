"""Bundle verified local chart inputs and responses into an offline, read-only case viewer."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

from run_tick_dev import (MODELS, MODES, PROJECT, check, check_fixture_paths, load_json, read_cases,
                          references, validate_inputs)
from score_tick_dev import score


def render(archive, fixtures, *, focus=None):
    for name, data in score(archive).items():
        check((archive / "scores" / name).read_bytes() == data, f"stale scores: {name}")
    files = validate_inputs(archive / "images.json")
    check_fixture_paths(fixtures, files)
    cases, _, _ = references()
    responses = {m: read_cases(archive / "scores" / f"{m}-charts.jsonl") for m in MODELS}
    record = load_json(PROJECT / "results/2026-12-14/v3-points/data/data-receipt.json")
    titles = {scene["scene_id"]: scene["source"]["title"] for scene in record["scenes"]}
    keys = list(cases) if focus is None else list(focus)
    check(keys and len(set(keys)) == len(keys) and set(keys) <= cases.keys(), "bad case selection")
    payload = {}
    for k in keys:
        case = cases[k]
        images = {}
        for mode in MODES:
            png = (fixtures / mode / files[k][0]).read_bytes()
            images[mode] = "data:image/png;base64," + b64encode(png).decode("ascii")
        payload[k] = dict(title=k.removeprefix("point-dev-") + " · " + titles[case["scene_id"]],
                          question=case["question"], labels=case["operand_labels"], images=images,
                          truth=case["operands"] + [case["expected"]],
                          outputs={m: responses[m][k]["outputs"] for m in MODELS})
    template = (PROJECT / "tick_view.html").read_text("utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    check(template.count("__CHART_DATA__") == 1, "bad template")
    return template.replace("__CHART_DATA__", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    page = render(args.root, args.fixtures)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    print("Saved the offline chart viewer.")
