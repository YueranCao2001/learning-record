"""Audit already scored panels. Never use this output to select a checkpoint."""
import argparse
from collections import Counter
from pathlib import Path

from score_sprint_v52 import DAY, V3, ORDER, archive, check, encode, load, read, sha


def subset(rows, task, labels):
    return [q for q in rows if q["task"] == task and q["value_labels"] is labels]


def profile(rows):
    qs = subset(rows, "difference", False)
    numbers = [n for q in qs for n in q["operands"]]
    check(all(q["expected"] == q["operands"][0] - q["operands"][1] > 0 for q in qs),
          "inconsistent subtraction")
    return dict(questions=len(qs), images=len({q["image_sha256"] for q in qs}),
                low=min(numbers), high=max(numbers),
                below_tick=sum(q["expected"] < q["tick_step"] for q in qs))


def answer(q, arm):
    return q["outputs"][arm]["formatted"]


def correct(q, arm):
    return answer(q, arm)["status"] == "correct"


def density(pairs, view):
    def hit(row, key):
        return row[view][key]["formatted"]["status"] == "correct"
    return dict(all_three=sum(row[view]["both_reads"] and hit(row, "direct") for row in pairs),
                right_without_both=sum(not row[view]["both_reads"] and hit(row, "direct") for row in pairs))


def bias(rows, arm):
    marked = subset(rows, "difference", True)
    answers = [answer(q, arm)["observed"] for q in marked]
    groups = {}
    for q in marked:
        groups.setdefault(q["image_sha256"], []).append(q)
    check(len(marked) == 48 and len(groups) == 16 and all(len(g) == 3 for g in groups.values()),
          "missing triangle")
    return dict(truth_four=sum(q["expected"] == 4 for q in marked),
                answered_four=answers.count(4),
                false_four=sum(x == 4 and q["expected"] != 4 for q, x in zip(marked, answers, strict=True)),
                lost_to_four=sum(x == 4 and correct(q, "base") and not correct(q, arm)
                                 for q, x in zip(marked, answers, strict=True)),
                all_three=sum(all(correct(q, arm) for q in g) for g in groups.values()),
                all_same=sum(len({answer(q, arm)["observed"] for q in g}) == 1
                             and answer(g[0], arm)["observed"] is not None for g in groups.values()))


def compare(root):
    arm = root.name.split("-")[0]
    path = root/"scores/transfer.jsonl"
    cases = read(path)
    summary = load(root/"scores/transfer.json")
    report = dict(score_sha256=sha(path), profile=profile(cases))
    check(len({q["case_id"] for q in cases}) == len(cases) == 192, "incomplete answers")
    for key, part in (("axis", subset(cases, "difference", False)),
                      ("labels", subset(cases, "difference", True)),
                      ("probes", [q for q in cases if q["task"] == "read"])):
        totals = {k:sum(correct(q, k) for q in part) for k in ("base", arm)}
        check(totals == summary["metrics"][key]["formatted"]["correct"], "score drift")
    probes = subset(cases, "read", False)
    report["on_tick"] = sum(q["expected"] % q["tick_step"] == 0 for q in probes)
    report["reads"] = {k:dict(plain=sum(correct(q, k) for q in probes),
                              marked=sum(correct(q, k) for q in subset(cases, "read", True)))
                       for k in ("base", arm)}
    report["labelled"] = {k:bias(cases, k) for k in ("base", arm)}
    return report


def common_outputs(left, right):
    """Compare output strings, ignoring timings. The manifest and ordered IDs must match."""
    a, b = (load(folder/"run-receipt.json") for folder in (left,right))
    for key in ("model_id","revision","manifest_sha256","generation","runner_sha256","cases"):
        check(a[key] == b[key], "mismatched comparison: "+key)
    check(a["adapter_sha256"] != b["adapter_sha256"], "expected different adapters")
    xs, ys = (read(folder/"predictions.jsonl") for folder in (left,right))
    check(len(xs) == len(ys) == a["cases"] == len({q["case_id"] for q in xs}),
          "partial or duplicated run")
    changed = []
    for x,y in zip(xs,ys,strict=True):
        check(x["case_id"] == y["case_id"], "misaligned prompts")
        if x["output"] != y["output"]:
            changed.append(x["case_id"])
    return dict(total=len(xs), same=len(xs)-len(changed), changed=changed,
                manifest=a["manifest_sha256"],
                weights=[r["adapter_sha256"]["adapter_model.safetensors"] for r in (a,b)])


def development_answers():
    answers = {}
    expected = {}
    for root in (DAY/name for name in ("mid-v50","recall-v51",*ORDER)):
        result = root/"scores/checkpoints.json"
        if not result.exists():
            continue
        arm = load(result)["selected"]
        if arm is None:
            continue
        qs = subset(read(root/"scores/checkpoints.jsonl"), "difference", False)
        truth = {q["case_id"]:q["expected"] for q in qs}
        check(len(truth) == 6 and (not expected or expected == truth), "changed development problems")
        expected = truth
        answers[root.name] = {q["case_id"]:q["outputs"][arm]["answer"] for q in qs}
    return dict(truth=expected, selected_answers=answers)


def named_errors():
    """A wrong value matching another pair is compatible with misselection, not proof of it."""
    from itertools import combinations
    folder = DAY/"scale-v53"
    inputs = read(folder/"data/manifest.jsonl")
    paired = read(folder/"named/parent/comparison.jsonl")
    check(len(paired) == 32 and len(inputs) == 192, "incomplete named comparisons")
    rows = []
    for i, q in enumerate(paired):
        source = inputs[6*i+2]
        check(q["scene"] == source["scene"] and q["operands"] == source["operands"], "wrong scene")
        if q["five"]["status"] == "correct":
            continue
        observed = q["five"]["observed"]
        candidates = [list(pair) for pair in combinations(source["values"],2)
                      if abs(pair[0]-pair[1]) == observed]
        rows.append(dict(scene=q["scene"],truth=q["difference"],observed=observed,
                         compatible_pairs=candidates,
                         both_charts_wrong=all(q[v]["direct"]["formatted"]["status"]!="correct"
                                               for v in ("coarse","dense"))))
    return dict(misses=len(rows), outside_all_pairs=sum(not r["compatible_pairs"] for r in rows),
                both_charts_wrong=sum(r["both_charts_wrong"] for r in rows), examples=rows)


def build():
    old = DAY.parent/"2026-12-16"
    reference = {name:profile(read(root/"data/holdout/manifest.jsonl"))
                 for name, root in (("v3", V3), ("v4", old/"fresh-v4"), ("v5", old/"fresh-v5"))}
    panels, train = {}, {}
    for name in ["mid-v50", "recall-v51", *ORDER]:
        root = DAY/name
        if name == "final-v54" and not (root/"scores/dev.json").exists():
            break
        dev = load(root/"scores/dev.json")
        if dev["may_check_transfer"]:
            panels[name] = compare(root)
        if name in ORDER:
            qs = subset(read(root/"data/manifest.jsonl"), "difference", False)
            train[name] = dict(sorted(Counter(q["expected"] for q in qs).items()))
    paired = read(DAY/"scale-v53/text/parent/study.jsonl")
    check(len(paired) == len({q["scene"] for q in paired}) == 32, "incomplete pairs")
    diff = Counter()
    for q in paired:
        flags = tuple(q[k]["direct"]["formatted"]["status"] == "correct" for k in ("coarse", "dense"))
        diff[("both" if flags[1] else "coarse_only") if flags[0]
             else ("dense_only" if flags[1] else "neither")] += 1
    aligned = {}
    for panel in ("dev", "regression/v3"):
        left, right = DAY/"scale-v53"/panel, DAY/"final-v54"/panel
        if panel == "dev":
            left, right = left/"scale", right/"final"
        if all((folder/"run-receipt.json").exists() for folder in (left, right)):
            aligned[panel] = common_outputs(left,right)
    return dict(development=development_answers(), aligned=aligned,
                scope="Post-hoc diagnostic only. No checkpoint selection or change to any gate.",
                reference=reference, panels=panels, training_plain_gaps=train,
                direct_pairs=dict(diff), paired={v:density(paired, v) for v in ("coarse", "dense")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = build()
    target = "final-v54" if "final-v54" in report["training_plain_gaps"] else "scale-v53"
    archive(DAY/target/"scores", {"comparison.json":encode(report)}, args.replay)
    print("Verified", len(report["panels"]), "transfer panels")
