"""Compare two real decodes per question on four additional training scenes."""
import argparse
import math
from collections import Counter
from pathlib import Path

from build_offset import check, encode, load_json, sha256
from opening_motion import result
from probe_integer_prompt import style
from run_live_switch import FROM, LAYOUTS, NAMES, TO, layout, read
from run_switch_transfer import SCENES, inputs, receipt
from score_live_switch import assess
from score_mirror import SIDES
from small_fit_metrics import observe

MODES = ("free", "extended")


def compare(free, edited):
    for entry in (free, edited):
        ids, greedy = entry["ids"], entry["greedy"]
        check(0 < len(ids) == len(greedy) <= 64 and
              all(type(i) is int and i >= 0 for i in ids + greedy), "bad token stream")
    head = free["ids"]
    check(free["greedy"] == head, "free path not greedy")
    tag = layout(head)
    pos = len(LAYOUTS[tag]) if tag else None
    known = tag is not None and pos < len(head)
    scores = free["scores"]
    if known:
        check(len(scores) == 2 and all(math.isfinite(s) for s in scores), "invalid scores")
        if head[pos] == FROM:
            check(scores[1] > scores[0], "string choice")
        if head[pos] == TO:
            check(scores[0] >= scores[1], "integer choice")
    else:
        check(scores is None, "unexpected scores")
    fire = known and head[pos] == FROM
    if fire:
        check(edited["scores"] == scores and edited["greedy"][:pos+1] == head[:pos+1],
              "shared history drift")
        expected = edited["greedy"].copy()
        expected[pos] = TO
        check(edited["ids"] == expected and edited["output"] != free["output"], "wrong edit")
    else:
        check(free == edited, "untriggered answer drift")
    return tag or "unknown", fire


def movements(cases, values):
    pairs = []
    for sid in SCENES:
        for d, side in enumerate(SIDES):
            base = [f"{sid}-{t}{d}-" for t in (0, 1)]
            moving = cases[base[0]+"high"]["target_role"]
            fixed = "high" if moving == "low" else "low"
            mids, fids = [[k+role for k in base] for role in (moving, fixed)]
            truth, anchor = [[cases[k]["expected"] for k in ids] for ids in (mids, fids)]
            check(abs(truth[0]-truth[1]) == 1 and anchor[0] == anchor[1], "motion drift")
            pair = dict(scene=sid, side=side, moving_ids=mids, fixed_ids=fids,
                        expected=truth, fixed_truth=anchor)
            for mode in MODES:
                x, y = [[values[mode][k] for k in ids] for ids in (mids, fids)]
                pair[mode] = result(dict(observed=x, fixed_values=y, expected=truth,
                                         moving_both=x == truth, fixed_both=y == anchor,
                                         fixed_changed=None not in y and y[0] != y[1],
                                         invalid=None in x+y, all_four=x == truth and y == anchor))
            pairs.append(pair)
    check(sorted(k for p in pairs for k in p["moving_ids"] + p["fixed_ids"]) == sorted(cases),
          "every question must appear in exactly one pair")
    return pairs


def analyze(root, name, cases, ref):
    path = root / "transfer" / (name + ".jsonl")
    check(load_json(path.with_suffix(".json")) == dict(receipt(name, cases, ref), rows_sha256=sha256(path)),
          "transfer receipt")
    rows = read(path)
    check([r["case_id"] for r in rows] == list(cases), "transfer coverage")
    values, flags = ({mode: {} for mode in MODES} for _ in range(2))
    layouts, integers, raw, changes = Counter(), Counter(), Counter(), []
    for row in rows:
        k = row["case_id"]
        tag, fire = compare(row["free"], row["extended"])
        layouts[tag] += 1
        flags["free"][k], flags["extended"][k] = False, fire
        for mode in MODES:
            output = row[mode]["output"]
            parsed = observe(cases[k], output)
            values[mode][k] = parsed["value"]
            integers[mode] += style(output)["kind"] == "integer"
            raw[mode] += parsed["raw"] in ("correct", "wrong_numeric")
        if values["free"][k] != values["extended"][k]:
            changes.append(dict(case_id=k, expected=cases[k]["expected"], layout=tag,
                                **{mode: values[mode][k] for mode in MODES}))
    pairs = movements(cases, values)
    groups = {}
    for group in ("all", "bar", "line"):
        keys = [k for k, c in cases.items() if group in ("all", c["chart_type"])]
        groups[group] = {mode: assess(cases, keys, values, flags, pairs, mode) for mode in MODES}
    return dict(groups=groups, integer_type=dict(integers), raw_valid=dict(raw), layouts=dict(layouts),
                changes=changes, pairs=pairs)


def score(root, replay):
    cases, refs, _ = inputs()
    models = {name: analyze(root, name, cases, refs[name]) for name in NAMES}
    path = root / "scores/transfer.json"
    data = encode(dict(exploratory=True, split="train", models=models))
    if replay:
        check(path.read_bytes() == data, "transfer summary drift")
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    for name, arm in models.items():
        print(name, "free, extended", {g: [r[m]["correct"] for m in MODES] for g, r in arm["groups"].items()})
    return models


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
