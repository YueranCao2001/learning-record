"""Offline replay for a one-token intervention. Never used for model selection."""
import argparse
from pathlib import Path

from build_offset import check, check_hash, encode
from opening_motion import EVENTS, result
from run_openings import NAMES, PATHS, PLAN, checked
from score_mirror import motion
from score_openings import PIN, verify_model


def choose(free_ids, free_text, integer_text):
    # Gate on generated tokens only. Neither ground truth nor score is available.
    if free_ids == PATHS["string"]:
        return integer_text, True
    return free_text, False


def policy(root):
    from score_small_fit import read
    from small_fit_metrics import observe

    check_hash(PLAN, PIN)
    plan, cases, refs, free, _ = checked()
    report = {}
    groups = dict(plan["groups"], other=plan["groups"]["bar"] + plan["groups"]["line"], all=list(cases))
    for name in NAMES:
        checked_rows = verify_model(root, name, plan, cases, refs[name], free[name])
        paths = read(root / "all" / (name + ".jsonl"))
        selected, values, original, misses = [], {}, {}, []
        for row, trace in zip(checked_rows, paths, strict=True):
            key = row["case_id"]
            text, applied = choose(trace["free_ids"], free[name][key]["output"], trace["integer"]["text"])
            if applied:
                selected.append(key)
            v = observe(cases[key], text)
            values[key] = v["value"]
            original[key] = row["values"]["free"]
            if row["route"] == "outside" and values[key] != row["values"]["integer"]:
                misses.append(key)
        paired = motion(cases, values)
        summary = {}
        for group, keys in groups.items():
            gained = [k for k in keys if original[k] != cases[k]["expected"] == values[k]]
            lost = [k for k in keys if original[k] == cases[k]["expected"] != values[k]]
            subset = [result(r) for r in paired if r["moving_ids"][0] in keys]
            summary[group] = dict(n=len(keys), switches=sum(k in selected for k in keys),
                changed=sum(original[k] != values[k] for k in keys),
                correct=sum(cases[k]["expected"] == values[k] for k in keys),
                invalid=sum(values[k] is None for k in keys), gained=gained, lost=lost,
                motion=dict(n=len(subset), **{field: sum(r[field] for r in subset) for field in EVENTS}))
        report[name] = dict(groups=summary, switched_ids=selected, outside_different=misses)
    return dict(kind="offline_replay_only", paths=PATHS, by_model=report)


def save(root, replay):
    data = policy(root)
    path = root / "scores/route.json"
    if replay:
        check(path.read_bytes() == encode(data), "route score drift")
    else:
        with path.open("xb") as stream:
            stream.write(encode(data))
    for name, item in data["by_model"].items():
        print(name, "offline only", {k: (x["switches"], x["correct"]) for k, x in item["groups"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    save(args.root, args.replay)
