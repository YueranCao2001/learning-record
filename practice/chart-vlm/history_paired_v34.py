"""Localize paired v34 changes relative to its v33 parent on attempted regressions only."""
import argparse
from pathlib import Path

from history_borrow_v33 import aligned, summarize
from score_stop_v7 import PANELS
from transfer_layout_v19 import P, archive, check, encode, lines, load, sha


PARENT = P / "results/2026-12-17/borrow-v33"


def transitions(before, after, raw0, raw1):
    changed = []
    for x, y in zip(before, after, strict=True):
        k = x["case_id"]
        check(all(x[f] == y[f] for f in ("case_id", "expected", "expected_unit", "base")) and
              raw0[k]["input_tokens"] == raw1[k]["input_tokens"], "unmatched cases")
        old, new = (v["candidate"]["formatted"] for v in (x, y))
        if raw0[k]["output"] == raw1[k]["output"]:
            check(old == new, "same response scored differently")
            continue
        changed.append(dict(case_id=k, expected=x["expected"], before=old, after=new))
    gains = [q["case_id"] for q in changed if q["before"]["status"] != "correct"
             and q["after"]["status"] == "correct"]
    losses = [q["case_id"] for q in changed if q["before"]["status"] == "correct"
              and q["after"]["status"] != "correct"]
    return dict(unchanged_text=len(before)-len(changed), changed=changed, gained=gains, lost=losses)


def audit(root, replay):
    runs = dict(v33=PARENT, v34=root)
    reg = load(root / "scores/regression.json")["regression"]
    check(reg and list(reg) == list(PANELS)[:len(reg)] and all(list(reg.values())[:-1]) and
          (not list(reg.values())[-1] or len(reg) == len(PANELS)), "regression sequence")
    report = dict(scope="Historical diagnostics on completed panels only. No model selection.",
                  script=sha(Path(__file__)), sources={m:sha(r/"scores/regression.json") for m,r in runs.items()},
                  panels={})
    rows = []
    for name in reg:
        old, a, first = aligned(PARENT, name)
        new, b, second = aligned(root, name)
        block = report["panels"][name] = transitions(old, new, a, b)
        check(list(first) == list(second), "different gap questions")
        part = []
        for k, q in first.items():
            fields = {t:v for t,v in q.items() if t != "candidate"}
            check(fields == {t:v for t,v in second[k].items() if t != "candidate"}, "panel changed")
            part.append(dict(**fields, v33=q["candidate"], v34=second[k]["candidate"]))
        rows.extend(part)
        for labelled, suffix in ((False, "axis"), (True, "labels")):
            group = [r for r in part if r["labelled"] == labelled]
            check(len(group) == 8, "gap coverage")
            block[suffix] = {m:summarize(group, m) for m in ("base", *runs)}
            for m, path in runs.items():
                scores = load(path/"scores"/(name+".json"))["metrics"]
                for ref, arm in (("base","base"), (m,"candidate")):
                    metrics = scores[arm]["formatted"]
                    count = metrics["axis_only_difference"]["strict_correct"]
                    if labelled:
                        count = metrics["difference"]["strict_correct"] - count
                    check(block[suffix][ref]["direct"] == count, "different direct score")
    archive(root/"scores", {"history.json":encode(report), "history.jsonl":lines(rows)}, replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for name, block in audit(args.root, args.replay)["panels"].items():
        print(name, block["unchanged_text"], block["gained"], block["lost"])
