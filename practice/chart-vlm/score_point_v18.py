"""Score paired unlabelled interventions at offsets 1 and 5 without composing predictions."""
import argparse
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from build_ratio_v14 import check, encode, lines, load, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive

MODELS = ("local", "difference", "point")
ROLES = ("diff", "high", "low")
SCENES = range(1, 17)
OFFSETS = (0, 1, 5)
FIELDS = ("moving", "stationary", "direct")


def groups(rows):
    """Join by scene metadata, never by prediction order."""
    check(len(rows) == len({r["case_id"] for r in rows}) == 144, "probe coverage")
    check(len({r["image_sha256"] for r in rows}) == 48, "image coverage")
    check(len({tuple(r["values"]) for r in rows}) == 48, "series coverage")
    index = {}
    for r in rows:
        check(all(type(r[k]) is int for k in ("scene", "offset", "expected", "gap")) and
              r["value_labels"] is False and r["moving"] in ("high", "low") and
              r["tick_step"] == 20 and r["top_tick"] == 160, "invalid scene fields")
        index[r["scene"], r["offset"], r["role"]] = r
    check(set(index) == set(product(SCENES, OFFSETS, ROLES)), "incomplete probe")
    blocks = {}
    for scene in SCENES:
        origin = index[scene, 0, "diff"]
        indices = origin["indices"]
        check(len(origin["values"]) == 5 and len(indices) == 2 and
              all(type(j) is int and 0 <= j < 5 for j in indices) and indices[0] != indices[1],
              "invalid indices")
        high, low = indices
        for offset in OFFSETS:
            values = origin["values"].copy()
            if origin["moving"] == "high":
                values[high] += offset
            else:
                values[low] -= offset
            triple = {role: index[scene, offset, role] for role in ROLES}
            diff = triple["diff"]
            for role, row in triple.items():
                check(row["task"] == ("difference" if role == "diff" else "read") and
                      row["question"] == index[scene, 0, role]["question"], "changed question")
                check(row["values"] == values and row["image_sha256"] == diff["image_sha256"] and
                      row["gap"] == origin["gap"] + offset and
                      all(row[k] == origin[k] for k in ("moving", "chart_type", "unit", "color",
                                                        "source_group")), "unmatched intervention")
            check(diff["indices"] == indices and diff["operand_labels"] == origin["operand_labels"] ==
                  [triple["high"]["read_label"], triple["low"]["read_label"]] and
                  diff["operands"] == [values[high], values[low]] ==
                  [triple["high"]["expected"], triple["low"]["expected"]] and
                  diff["expected"] == diff["gap"] == values[high] - values[low] > 0, "wrong target")
            blocks[scene, offset] = triple
    return blocks


def question(triple, field):
    moving = triple["diff"]["moving"]
    role = {"direct": "diff", "moving": moving, "stationary": "low" if moving == "high" else "high"}
    return triple[role[field]]


def results(blocks, arm, mode):
    def output(q):
        return q["outputs"][arm][mode]

    def strict(q):
        return output(q)["status"] == "correct"

    def numeric(q):
        score = output(q)
        return score["unit_correct"] and type(score["observed"]) is int

    flags = {}

    def register(key, values):
        flags[key] = values
        return dict(n=len(values), count=sum(values.values()), ids=[i for i, ok in values.items() if ok])

    summary = {"offsets": {}}
    for offset in OFFSETS:
        table = {}
        for field in FIELDS:
            items = {i: question(blocks[i, offset], field) for i in SCENES}
            counts = register(f"offset{offset}_{field}", {i: strict(q) for i, q in items.items()})
            errors = [output(q)["observed"] - q["expected"] for q in items.values() if numeric(q)]
            table[field] = dict(n=counts["n"], correct=counts["count"], ids=counts["ids"],
                                 usable=len(errors), mae=mean(map(abs, errors)) if errors else None,
                                 bias=mean(errors) if errors else None)
        reads = {i: strict(blocks[i, offset]["high"]) and strict(blocks[i, offset]["low"]) for i in SCENES}
        table["both_reads"] = register(f"offset{offset}_both_reads", reads)
        table["direct_wrong_both_reads"] = [i for i in SCENES if reads[i] and not strict(blocks[i, offset]["diff"])]
        summary["offsets"][str(offset)] = table

    for offset in OFFSETS[1:]:
        key = "step" + str(offset)
        view = {}
        for field in FIELDS:
            exact, delta, direction, changed, invalid = {}, {}, {}, {}, []
            for i in SCENES:
                x, y = (question(blocks[i, k], field) for k in (0, offset))
                target = y["expected"] - x["expected"]
                step = None
                if numeric(x) and numeric(y):
                    step = output(y)["observed"] - output(x)["observed"]
                else:
                    invalid.append(i)
                exact[i] = strict(x) and strict(y)
                delta[i] = step == target
                direction[i] = step is not None and (step * target > 0 if target else step == 0)
                changed[i] = step is not None and step != 0
                check(not exact[i] or delta[i], "exact levels without correct change")
            prefix = key + "_" + field + "_"
            view[field] = dict(exact=register(prefix+"exact", exact), delta=register(prefix+"delta", delta),
                               direction=register(prefix+"direction", direction),
                               changed=register(prefix+"changed", changed), invalid_ids=invalid,
                               delta_only_ids=[i for i in SCENES if delta[i] and not exact[i]])
        for label, fields in (("both_reads", FIELDS[:2]), ("joint", FIELDS)):
            view[label] = register(key+"_"+label, {
                i: all(flags[f"{key}_{f}_exact"][i] for f in fields) for i in SCENES})
        summary[key] = view
    return summary, flags


def summarize(rows):
    blocks = groups(rows)
    arms = {arm: {} for arm in MODELS}
    comparisons = {a+"_to_"+b: {} for a, b in combinations(MODELS, 2)}
    for mode in ("raw", "formatted"):
        flags = {}
        for arm in MODELS:
            arms[arm][mode], flags[arm] = results(blocks, arm, mode)
        for a, b in combinations(MODELS, 2):
            diff = {}
            for key, before in flags[a].items():
                after = flags[b][key]
                change = changes(before, after)
                change["net"] = change["gained"] - change["lost"]
                check(change["net"] == sum(after.values()) - sum(before.values()), "change accounting")
                diff[key] = change
            comparisons[a+"_to_"+b][mode] = diff
    return dict(arms=arms, comparisons=comparisons)


def score(root, replay=False):
    from build_point_v18 import verify
    from train_point_v18 import development
    dev = development(root, True)
    data = root / "data"
    arms, _ = verify(data, images=not replay)
    adapters = dev["adapters"]
    check(len({adapters[k]["adapter_model.safetensors"] for k in MODELS}) == 3, "duplicate adapters")
    check(sha(REFERENCE) == REF_SHA, "reference drift")
    manifest = data / "probe.jsonl"
    ref = load(REFERENCE)
    cases = {r["case_id"]: r for r in arms["probe"]}
    check(len(cases) == len(arms["probe"]) == 144, "missing or duplicate ID")
    scores, layouts, runs = {}, {}, {}
    for name in MODELS:
        scores[name], layouts[name], runs[name] = read_run(root / "probe" / name, cases, ref,
                                                           adapters[name], manifest)
        check(layouts[name] == layouts["local"], "input tokens changed")
    rows = [dict(q, outputs={a: scores[a][key] for a in MODELS}) for key, q in cases.items()]
    report = dict(scope="Diagnostic only. IDs are scenes. Primary: difference_to_point.raw.step1_moving_exact. "
                        "Exact means both levels correct. Delta is the signed amount. Direction for a stationary "
                        "point means unchanged. Changes and errors require integer answers with correct units. "
                        "Bias is mean observed minus expected. Invalid observations never count as successes.",
                  dev=sha(root / "scores/dev.json"), manifest=sha(manifest), runs=runs, **summarize(rows))
    archive(root / "scores", {"probe.json": encode(report), "probe.jsonl": lines(rows)}, replay)
    for arm, result in report["arms"].items():
        print(arm, "raw moving exact", [result["raw"][s]["moving"]["exact"]["count"]
                                       for s in ("step1", "step5")])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
