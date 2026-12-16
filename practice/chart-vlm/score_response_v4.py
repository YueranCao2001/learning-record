"""Offline v4 audit. Only v3 development answers can select a candidate."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

from build_balanced_v4 import isolation
from build_offset import encode
from build_short_contrast import check, lines, P, read, sha, V3
from score_difference_v2 import group_cases, read_cases, score_run
from score_short_contrast import paired_panel
from select_difference_v3 import check_training, rank_candidates
from train_response_v4 import TRIALS, LR, SEED

PLAN = P/"response-plan-v4.json"
PIN = "d5f67d7f6baaa5a1322cd944d07087a52fc5c54785c173405305c4ca16b878e2"
DAY = P/"results/2026-12-16"
DATA = DAY/"response-v4/data"
FRESH = DAY/"fresh-v4"
AUDIT = "0e3cb84a5815d0dcb43106bb6a434cd0113f87a99eb3574c0d5007db22d31fb1"


def load(path):
    return json.loads(path.read_bytes())


def shortcut(rows):
    # In-sample majority lookup, deliberately ignoring every plotted value.
    groups = defaultdict(Counter)
    for row in rows:
        key = row["question"][:3], row["color"], row["tick_step"]
        groups[key][row["expected"]] += 1
    return dict(total=len(rows), cells=len(groups),
                correct=sum(max(c.values()) for c in groups.values()),
                distribution=[dict(prefix=k[0], color=k[1], tick=k[2],
                                   gaps={str(i): n for i, n in sorted(c.items())}) for k, c in sorted(groups.items())])


def inputs():
    check(sha(PLAN) == PIN, "plan")
    plan = load(PLAN)
    check(plan["trials"] == {n: list(x) for n, x in TRIALS.items()} and
          (plan["lr"], plan["seed"]) == (LR, SEED), "training plan")
    check(sha(DATA/"audit.json") == AUDIT and sha(FRESH/"input-freeze.json") == plan["fresh"], "data freeze")
    frozen, audit = load(FRESH/"input-freeze.json"), load(DATA/"audit.json")
    for base, paths in ((P, plan["sources"]), (P, frozen["sources_sha256"]),
                        (P, frozen["isolation"]["manifests_sha256"]),
                        (P/"results/2026-12-15", frozen["isolation"]["derived_receipts_sha256"])):
        for key, digest in paths.items():
            check(sha(base/key) == digest, "changed input " + key)
    for key, file in audit["files"].items():
        check(sha(DATA/key) == file["sha256"], key)
    original = V3/"data/train/manifest.jsonl"
    check(sha(original) == plan["original"], "original train")
    full, subset = read(DATA/"manifest.jsonl"), read(DATA/"half.jsonl")
    check(full[:96] == subset[:96] == read(original) and len(full) == 288 and len(subset) == 192, "pool")
    for name, folder in (("dev", V3/"data/dev"), ("v3", V3/"data/holdout"), ("v4", FRESH/"data/holdout")):
        files = [folder/(s+".jsonl") for s in ("manifest", "probes")]
        combined = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
        check(combined == audit["evaluation"][name]["sha256"], "panel drift")
        rows = read(files[0])+read(files[1])
        check(not any(isolation(full, rows).values()), "evaluation contamination")
        if name == "v4":
            pinned = frozen["files_sha256"]
            check(combined == pinned["combined.jsonl"] and all(sha(f) == pinned[f.name] for f in files)
                  and all(r["image_sha256"] == pinned[r["image_path"]] for r in rows), "fresh digest")
            group_cases(*(read_cases(f) for f in files))
    old = DAY/"contrast/data/halves.jsonl"
    check(sha(old) == load(DAY/"contrast/data/data.json")["pools"]["halves"]["sha256"], "old training pool")
    return plan, dict(old=shortcut(read(old)[:144]), half=shortcut(subset[96:]), new=shortcut(full[96:]))


def train_receipts(root, replay):
    reference = load(V3/"train/original/train-receipt.json")
    receipts = {}
    for name, (file, size, style) in TRIALS.items():
        source = V3/"data/train" if size == 96 else DATA
        path = source/file
        conf = dict(steps=size, seed=SEED, lr=LR, manifest_sha256={name: sha(path)})
        run = check_training(root, name, conf, list(read_cases(path)), {"arms": {}}, replay)
        for field in ("parameter_sha256_before", "model_id", "revision", "weight_sha256",
                      "trainable_parameters", "lora", "execution"):
            check(run[field] == reference[field], "training drift: " + field)
        check(run["variant"] == name and run["response_format"] == style and
              run["wrapper_sha256"] == sha(P/"train_response_v4.py"), "trainer mismatch")
        receipts[name] = dict(adapter=run["artifact_sha256"], digest=sha(root/"train"/name/"train-receipt.json"),
                              supervised_tokens=run["supervised_tokens"], seconds=run["load_and_train_seconds"])
    return receipts


def eligibility(ranking, protection):
    return next((arm for arm in ranking["dev_ranking"] if ranking["checks"][arm]["eligible"]
                 and protection[arm]["schema"] >= 23 and
                 protection[arm]["highest"] >= protection["base"]["highest"]), None)


def screen(folders, adapters, plan):
    metrics, report, paired = paired_panel(folders, adapters, plan["dev"])
    cases, probes = [read_cases(V3/"data/dev"/(n+".jsonl")) for n in ("manifest", "probes")]
    _, groups = group_cases(cases, probes)
    protection = {}
    for name, folder in folders.items():
        sc, m = score_run(folder, cases, probes, groups)
        protection[name] = dict(schema=sum(not sc[k]["raw"]["status"].startswith("invalid_") for k in cases),
                                highest=m["formatted"]["highest"]["strict_correct"],
                                raw=m["raw"]["all"]["strict_correct"], raw_status=dict(Counter(
                                    sc[k]["raw"]["status"] for k in cases)),
                                errors=[k for k in cases if sc[k]["formatted"]["status"] != "correct"])
    ranking = rank_candidates(metrics, list(adapters), load(P/"difference-protocol-v2.json"))
    return dict(original=ranking, protection=protection, selected=eligibility(ranking, protection),
                panel=report), paired


def archive(root, files, replay):
    for name, content in files.items():
        path = root/name
        if replay:
            check(path.read_bytes() == content, "replay mismatch: "+name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(content)


def score(root, replay):
    plan, shortcut_stats = inputs()
    receipts = train_receipts(root, replay)
    folders = {"base": V3/"dev/base", **{n: root/"dev"/n for n in TRIALS}}
    result, paired = screen(folders, {n: r["adapter"] for n, r in receipts.items()}, plan)
    result.update(training=receipts, plan=PIN)
    archive(root, {"scores/dev.jsonl": paired, "scores/shortcut.json": encode(shortcut_stats),
                   "scores/selection.json": encode(result)}, replay)
    for arm, row in result["original"]["checks"].items():
        print(arm, sum(v["passed"] for v in row["changes"].values()), "/7",
              row["rank"], "schema", result["protection"][arm]["schema"])
    print("Selected", result["selected"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
