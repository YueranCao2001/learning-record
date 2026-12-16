"""Matched gap 9/10 interventions. Report movement and exact answers independently."""
import argparse
from itertools import combinations, product
from pathlib import Path

from build_ratio_v14 import check, encode, lines, load, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive

MODELS = ("local", "repeat", "paired")
VIEWS = {"axis": False, "labels": True}
ROLES = ("diff", "high", "low")
SCENES = range(1, 13)
GAPS = (9, 10)


def groups(rows):
    """Join by metadata, independently of the order of charts or prompts."""
    check(len(rows) == len({r["case_id"] for r in rows}) == 144, "probe coverage")
    check(len({r["image_sha256"] for r in rows}) == 48, "image coverage")
    check(len({tuple(r["values"]) for r in rows}) == 24, "series coverage")
    index = {}
    for r in rows:
        check(type(r["scene"]) is int and type(r["gap"]) is int and
              type(r["value_labels"]) is bool and type(r["expected"]) is int and
              r["moving"] in ("high", "low"), "invalid scene fields")
        index[r["scene"], r["value_labels"], r["gap"], r["role"]] = r
    check(set(index) == set(product(SCENES, VIEWS.values(), GAPS, ROLES)), "incomplete probe")
    blocks = {}
    for scene in SCENES:
        origin = index[scene, False, 9, "diff"]
        indices = origin["indices"]
        check(len(indices) == 2 and all(type(k) is int and 0 <= k < len(origin["values"])
                                        for k in indices), "invalid indices")
        i, j = indices
        for flag, gap in product(VIEWS.values(), GAPS):
            expected = origin["values"].copy()
            if origin["moving"] == "high":
                expected[i] += gap - 9
            else:
                expected[j] -= gap - 9
            triple = {role: index[scene, flag, gap, role] for role in ROLES}
            diff = triple["diff"]
            for role, row in triple.items():
                check(row["task"] == ("difference" if role == "diff" else "read") and
                      row["question"] == index[scene, False, 9, role]["question"], "changed question")
                check(row["values"] == expected and row["image_sha256"] == diff["image_sha256"] and
                      all(row.get(k) == origin.get(k) for k in
                          ("moving", "chart_type", "tick_step", "top_tick", "unit", "color", "source_group")),
                      "unmatched intervention")
            check(diff["indices"] == indices and
                  diff["operand_labels"] == origin["operand_labels"] ==
                  [triple["high"]["read_label"], triple["low"]["read_label"]] and
                  diff["operands"] == [expected[i], expected[j]] ==
                  [triple["high"]["expected"], triple["low"]["expected"]] and
                  diff["expected"] == expected[i] - expected[j] == gap, "wrong target")
            blocks[scene, flag, gap] = triple
    return blocks


def results(blocks, arm, mode):
    def out(row):
        return row["outputs"][arm][mode]

    def strict(row):
        return out(row)["status"] == "correct"

    def delta(before, after):
        a, b = out(before), out(after)
        if not (a["unit_correct"] and b["unit_correct"]):
            return None
        return b["observed"] - a["observed"]

    flags = {}

    def register(key, values):
        flags[key] = values
        return dict(n=len(values), count=sum(values.values()), ids=[i for i, ok in values.items() if ok])

    summary = {}
    for name, flag in VIEWS.items():
        pairs = {i: (blocks[i, flag, 9], blocks[i, flag, 10]) for i in SCENES}
        triples = [t for pair in pairs.values() for t in pair]
        direct = [t["diff"] for t in triples]
        endpoint = [t[k] for t in triples for k in ("high", "low")]
        joint = [t["diff"] for t in triples if strict(t["high"]) and strict(t["low"])]
        view = dict(both_reads=len(joint),
                    direct_wrong_both_reads=[q["case_id"] for q in joint if not strict(q)])
        for field, items in (("diff", direct), ("read", endpoint)):
            scores = [out(q) for q in items]
            flags[name + "_" + field] = {q["case_id"]: strict(q) for q in items}
            view[field] = dict(n=len(items), correct=sum(strict(q) for q in items),
                               unit=sum(s["unit_correct"] for s in scores),
                               answer=sum(s["answer_correct"] for s in scores),
                               valid=sum(not s["status"].startswith("invalid_") for s in scores))
        for gap in GAPS:
            key = "gap" + str(gap)
            view[key] = register(name + "_" + key, {i: strict(blocks[i, flag, gap]["diff"]) for i in SCENES})

        for field in ("direct", "moving", "stationary"):
            exact, follows, invalid = {}, {}, []
            for i, (a, b) in pairs.items():
                moving = a["diff"]["moving"]
                role = {"direct": "diff", "moving": moving,
                        "stationary": "low" if moving == "high" else "high"}[field]
                x, y = a[role], b[role]
                step = delta(x, y)
                if step is None:
                    invalid.append(i)
                exact[i] = strict(x) and strict(y)
                follows[i] = step == y["expected"] - x["expected"]
                check(not exact[i] or follows[i], "exact values must follow the intervention")
            view[field] = dict(
                exact=register(name + "_" + field + "_exact", exact),
                delta=register(name + "_" + field + "_delta", follows),
                delta_only_ids=[i for i in SCENES if follows[i] and not exact[i]],
                invalid_ids=invalid)
        summary[name] = view

    summary["all_four"] = register("all_four", {
        i: all(flags[v + "_direct_exact"][i] for v in VIEWS) for i in SCENES})
    return summary, flags


def summarize(rows):
    blocks = groups(rows)
    arms = {arm: {} for arm in MODELS}
    comparisons = {a + "_to_" + b: {} for a, b in combinations(MODELS, 2)}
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
            comparisons[a + "_to_" + b][mode] = diff
    return dict(arms=arms, comparisons=comparisons)


def score(root, replay=False):
    from build_step_v17 import verify
    from train_step_v17 import development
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
    report = dict(scope="Diagnostic only. all_four requires four strict direct answers. "
                        "Delta requires valid units and the true signed change, not correct levels. "
                        "IDs refer to scenes unless a case ID is given.",
                  dev=sha(root / "scores/dev.json"), manifest=sha(manifest), runs=runs, **summarize(rows))
    archive(root / "scores", {"probe.json": encode(report), "probe.jsonl": lines(rows)}, replay)
    for arm, result in report["arms"].items():
        print(arm, "raw", result["raw"]["all_four"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
