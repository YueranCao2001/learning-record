"""Test global PEFT scaling only. Keep the weights, greedy runner and all gates fixed."""
import argparse
from pathlib import Path
from shutil import copyfile

from build_offset import check, encode, load_json, sha256
from score_short_contrast import (ARCHIVE, P, PLAN, V3, exact_reload, paired_panel, rank_candidates,
                                  select)

CONFIG = P/"strength-plan.json"
SOURCE = "halves"
WEIGHTS = "adapter_model.safetensors"
META = "adapter_config.json"


def prepare(root, source, save=False, replay=False):
    spec = load_json(CONFIG)
    plan = load_json(PLAN)
    check(sha256(PLAN) == spec["protocol"] and sha256(Path(__file__)) == spec["script"] and
          sha256(P/"score_short_contrast.py") == spec["scorer"], "protocol drift")
    primary, _ = select(source, replay)
    check(primary["selected"] is None and primary["rerun_target"] == SOURCE, "first study")
    expected = primary["training"][SOURCE]["adapter"]
    check(expected == spec["adapter"], "unknown source")
    original = source/"train"/SOURCE/"adapter"
    config_path = original/META if not replay else root/"original.json"
    check(sha256(config_path) == expected[META], "adapter config changed")
    base = load_json(config_path)
    check((base["r"], base["lora_alpha"], base["use_rslora"], base["alpha_pattern"]) ==
          (8, 16, False, {}), "scale")
    if save:
        root.mkdir(parents=True, exist_ok=False)
        copyfile(original/META, root/"original.json")
    hashes = {}
    for name, alpha in spec["alphas"].items():
        folder = root/"variants"/name
        config = encode(dict(base, lora_alpha=alpha))
        if save:
            folder.mkdir(parents=True, exist_ok=False)
            (folder/META).write_bytes(config)
            copyfile(original/WEIGHTS, folder/WEIGHTS)
        check((folder/META).read_bytes() == config, "other adapter settings changed")
        if not replay:
            check(sha256(folder/WEIGHTS) == expected[WEIGHTS], "weight drift")
        hashes[name] = {META: sha256(folder/META), WEIGHTS: expected[WEIGHTS]}
    return plan, hashes


def evaluate(root, source, replay=False):
    plan, adapters = prepare(root, source, replay=replay)
    folders = {"base": V3/"dev/base", **{n: root/"dev"/n for n in adapters}}
    metrics, report, paired = paired_panel(folders, adapters, plan["dev"])
    result = rank_candidates(metrics, list(adapters), load_json(P/"difference-protocol-v2.json"))
    selected = result["selected"]
    summary = dict(study_sha256=sha256(CONFIG), **result, adapters=adapters, panel=report)
    return summary, paired


def score(root, source, replay):
    result, dev = evaluate(root, source, replay)
    files = {"dev.jsonl": dev, "selection.json": encode(result)}
    name = result["selected"]
    if name is not None:
        adapter = result["adapters"][name]
        check_reload = exact_reload(root/"dev"/name, root/"repeat", adapter)
        _, extra, fresh = paired_panel({"base": ARCHIVE/"fresh/base", name: root/"fresh"}, {name: adapter},
                                       load_json(PLAN)["diagnostic"], fresh=True)
        files.update({"fresh.jsonl": fresh, "diagnostics.json": encode(dict(target=name, repeat=check_reload,
                                                                            regression=extra))})
    out = root/"scores"
    if not replay:
        out.mkdir(exist_ok=False)
    for filename, content in files.items():
        if replay:
            check((out/filename).read_bytes() == content, filename)
        else:
            (out/filename).write_bytes(content)
    for arm, stats in result["checks"].items():
        print(arm, sum(x["passed"] for x in stats["changes"].values()), "/7", stats["rank"])
    print("Selected:", name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    for flag in ("prepare", "target", "replay"):
        mode.add_argument("--" + flag, action="store_true")
    args = cli.parse_args()
    if args.prepare:
        prepare(args.root, args.source, save=True)
    elif args.target:
        print(evaluate(args.root, args.source)[0]["selected"] or "none")
    else:
        score(args.root, args.source, args.replay)
