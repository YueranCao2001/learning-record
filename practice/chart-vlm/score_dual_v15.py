"""v15 held-out scene diagnostics. No model selection, reranking or answer replacement."""
import argparse
from itertools import combinations
from pathlib import Path

from build_ratio_v14 import check, encode, lines, load, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_operand_v9 import transition
from score_prompt_v10 import read_run
from score_response_v4 import archive

MODELS = ("local", "repeat", "dual")
VIEWS = ("raw", "formatted")


def groups(rows):
    """Each block holds q1, q2 on the original chart, then q1, q2 after the swap."""
    check(len(rows) == len({r["case_id"] for r in rows}) == 64, "probe coverage")
    check(len({r["image_sha256"] for r in rows}) == 32, "probe image count")
    blocks = [rows[i:i+4] for i in range(0, 64, 4)]
    check({b[0]["scene"] for b in blocks} == set(range(1, 17)), "scene coverage")
    for block in blocks:
        a, b, c, d = block
        check(all(type(r["scene"]) is int and type(r["series"]) is int and r["task"] == "difference" and
                  type(r["value_labels"]) is bool and r["chart_type"] in ("bar", "line") and
                  type(r["swapped"]) is bool and type(r["expected"]) is int and
                  all(r[k] == a[k] for k in ("scene", "series", "value_labels", "chart_type", "unit"))
                  for r in block), "inconsistent scene")
        check([r["expected"] for r in block] == [9, 10, 10, 9] and
              [r["swapped"] for r in block] == [False, False, True, True], "swap order")
        check(a["image_sha256"] == b["image_sha256"] != c["image_sha256"] == d["image_sha256"] and
              a["values"] == b["values"] and c["values"] == d["values"], "image pair")
        check(a["question"] == c["question"] != b["question"] == d["question"] and
              a["indices"] == c["indices"] and b["indices"] == d["indices"], "prompt pair")
        high, i = a["indices"]
        other, j = b["indices"]
        check(high == other and len({high, i, j}) == 3 and
              all(0 <= k < len(a["values"]) for k in (high, i, j)), "low positions")
        values = a["values"].copy()
        values[i], values[j] = values[j], values[i]
        check(values == c["values"], "only the two low points may change")
        for r in block:
            h, low = (r["values"][k] for k in r["indices"])
            check([h, low] == r["operands"] and h-low == r["expected"], "wrong target")
    for series in range(1, 9):
        twins = [b[0] for b in blocks if b[0]["series"] == series]
        check(len(twins) == 2 and {r["value_labels"] for r in twins} == {True, False} and
              all(twins[0][k] == twins[1][k] for k in ("chart_type", "values")), "unpaired series")
    return dict(all=blocks, axis=[b for b in blocks if not b[0]["value_labels"]],
                labels=[b for b in blocks if b[0]["value_labels"]],
                bar=[b for b in blocks if b[0]["chart_type"] == "bar"],
                line=[b for b in blocks if b[0]["chart_type"] == "line"])


def results(blocks, arm, view):
    """Prompt and image IDs use the first case of the pair. Scene IDs are integers."""
    cases, prompts, images, scenes, series = {}, {}, {}, {}, {}
    pairs = {name: dict(n=0, both=0, same=0, changed=0, invalid=0) for name in ("prompts", "images")}
    outputs = []
    for block in blocks:
        xs = [r["outputs"][arm][view] for r in block]
        ok = [x["status"] == "correct" for x in xs]
        outputs.extend(xs)
        for r, passed in zip(block, ok, strict=True):
            cases[r["case_id"]] = passed
        scenes[block[0]["scene"]] = all(ok)
        key = block[0]["series"]
        series[key] = series.get(key, True) and all(ok)
        for name, flags, indices in (("prompts", prompts, ((0, 2), (1, 3))),
                                     ("images", images, ((0, 1), (2, 3)))):
            stats = pairs[name]
            for i, j in indices:
                both = ok[i] and ok[j]
                flags[block[i]["case_id"]] = both
                stats["n"] += 1
                stats["both"] += both
                # Count answer stability only when both numeric values parsed, even on unit errors.
                x, y = xs[i]["observed"], xs[j]["observed"]
                outcome = "invalid" if None in (x, y) else ("same" if x == y else "changed")
                stats[outcome] += 1
    flags = dict(cases=cases, prompts=prompts, images=images, scenes=scenes, series=series)
    summary = dict(n=len(cases), correct=sum(cases.values()),
                   valid=sum(not x["status"].startswith("invalid_") for x in outputs),
                   answer=sum(x["answer_correct"] for x in outputs), unit=sum(x["unit_correct"] for x in outputs),
                   scenes=dict(n=len(scenes), all_four=sum(scenes.values()), ids=[k for k,v in scenes.items() if v]),
                   series=dict(n=len(series), passed=sum(series.values()), ids=[k for k,v in series.items() if v]),
                   **pairs)
    for label, truth in (("nine", 9), ("ten", 10)):
        subset = [cases[r["case_id"]] for b in blocks for r in b if r["expected"] == truth]
        summary[label] = dict(n=len(subset), correct=sum(subset))
    return summary, flags


def changes(before, after):
    check(before.keys() == after.keys(), "unpaired comparison")
    diff = transition((dict(correct=x), dict(correct=after[k])) for k,x in before.items())
    diff["gained_ids"] = [k for k,v in before.items() if not v and after[k]]
    diff["lost_ids"] = [k for k,v in before.items() if v and not after[k]]
    return diff


def summarize(rows):
    parts = groups(rows)
    arms = {arm:{v:{} for v in VIEWS} for arm in MODELS}
    comparisons = {a+"_to_"+b:{v:{} for v in VIEWS} for a,b in combinations(MODELS, 2)}
    for view in VIEWS:
        for part, blocks in parts.items():
            flags = {}
            for arm in MODELS:
                arms[arm][view][part], flags[arm] = results(blocks, arm, view)
            for a,b in combinations(MODELS, 2):
                comparisons[a+"_to_"+b][view][part] = {
                    key:changes(values, flags[b][key]) for key,values in flags[a].items()}
    return dict(arms=arms, comparisons=comparisons)


def score(root, replay=False):
    from build_dual_v15 import verify
    from train_dual_v15 import development
    dev = development(root, True)
    data = root/"data"
    arms, _ = verify(data, images=not replay)
    adapters = dev["adapters"]
    check(len({adapters[a]["adapter_model.safetensors"] for a in MODELS}) == 3, "duplicate adapters")
    check(sha(REFERENCE) == REF_SHA, "reference drift")
    ref = load(REFERENCE)
    manifest = data/"probe.jsonl"
    cases = {r["case_id"]:r for r in arms["probe"]}
    check(len(cases) == len(arms["probe"]) == 64, "repeated or missing ID")
    runs, layouts, scores = {}, {}, {}
    for arm in MODELS:
        scores[arm], layouts[arm], runs[arm] = read_run(root/"probe"/arm, cases, ref, adapters[arm], manifest)
        check(layouts[arm] == layouts["local"], "input tokens changed")
    rows = []
    for key, case in cases.items():
        row = {k:case[k] for k in ("case_id", "scene", "series", "swapped", "chart_type", "value_labels", "task",
                                   "image_sha256", "values", "indices", "operands", "question", "expected", "unit")}
        row["outputs"] = {arm:scores[arm][key] for arm in MODELS}
        rows.append(row)
    report = dict(scope="Diagnostic only. Prompt and image IDs refer to the first request in each pair.",
                  manifest=sha(manifest), dev=sha(root/"scores/dev.json"), runs=runs, **summarize(rows))
    archive(root/"scores", {"probe.json": encode(report), "probe.jsonl": lines(rows)}, replay)
    for arm,result in report["arms"].items():
        print(arm, "raw", result["raw"]["all"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
