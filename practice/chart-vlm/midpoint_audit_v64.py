"""Post-hoc midpoint checks on training records and already scored regressions.

A midpoint scene has ALL values halfway between two adjacent grid lines.
This is different from a difference of half a tick. Never examines fresh test data.
"""
import json
from collections import Counter
from pathlib import Path

from score_center_v64 import BLOCKS, DAY, P, RULER, check
from trace_optics_v62 import paired_answers, rows


PREV = DAY/"range-v63"
CURRENT = DAY/"center-v64"
V3 = P/"results/2026-12-14/v3/data"
REGRESSION = {name: P/"results/2026-12-16"/("fresh-"+name)/"data/holdout/manifest.jsonl"
              for name in ("v4","v5")}
KNOWN = {"dev": V3/"dev/manifest.jsonl", "v3": V3/"holdout/manifest.jsonl", **REGRESSION}


def midpoint(q):
    tick = q["tick_step"]
    check(tick > 0 and len(q["values"]) == 5, "bad scale")
    return all(2*(x % tick) == tick for x in q["values"])


def unmarked(root):
    return [q for q in rows(root/"data/manifest.jsonl")
            if q["task"] == "difference" and not q["value_labels"]]


def training():
    before, after = map(unmarked, (PREV,CURRENT))
    check(len(before) == len(after) == 32, "incomplete training")
    used = []
    for i,q in enumerate(after):
        old = before[4*BLOCKS[i//4]+i%4]
        check(all(q[k] == old[k] for k in ("chart_type","expected","tick_step")), "unmatched gap")
        if i < 8:
            check(midpoint(q) and not midpoint(old) and q["split"] == "train", "bad intervention")
            used.append(q)
        else:
            check(q == old, "unchanged groups drifted")
    pool = {q["image_sha256"] for q in rows(RULER)
            if q["split"] == "train" and q["task"] == "difference" and not q["value_labels"] and midpoint(q)}
    check(len({q["image_sha256"] for q in used} & pool) == 8, "missing ruler images")
    attributed = {}
    for name,manifest in KNOWN.items():
        panel = rows(manifest)
        attributed[name] = {field: len({str(q[field]) for q in used} & {str(q[field]) for q in panel})
                            for field in ("image_sha256","source_group","values")}
    return dict(available_images=len(pool), roles=dict(Counter(q["role"] for q in used)),
                coverage={d.name:sum(map(midpoint,unmarked(d))) for d in
                          (DAY/"pairs-v49",DAY/"mid-v50",DAY/"optics-v62",PREV,CURRENT)},
                overlap=attributed)


def summary(root, name):
    panel = rows(KNOWN[name])
    answers = rows(root/"scores"/(name+".jsonl"))
    by_id = {a["case_id"]: a for a in answers}
    check(len(panel) == 48 and len(answers) == len(by_id) == 80, "incomplete panel")
    info = {}
    for q in panel:
        key = q["case_id"]
        entry = by_id[key]
        check(q["expected"] == entry["expected"] and q["unit"] == entry["expected_unit"], "key mismatch")
        if q["value_labels"] or q["task"] not in ("read","difference"):
            continue
        bucket = q["task"] + ("_mid" if midpoint(q) else "_other")
        group = info.setdefault(bucket,dict(n=0,base=0,candidate=0,gained=[],lost=[]))
        left, right = (entry[k]["formatted"]["status"] == "correct" for k in ("base","candidate"))
        group["n"] += 1
        group["base"] += left
        group["candidate"] += right
        if left != right:
            group["gained" if right else "lost"].append(key)
    return info


def report():
    output = {"training":training()}
    for root in (PREV,CURRENT):
        item = {}
        for name in ("v3","v4","v5"):
            if (root/"scores"/(name+".jsonl")).is_file():
                item[name] = dict(strata=summary(root,name),versus_v48=paired_answers(root,DAY/"contrast-v48",name))
        output[root.name] = item
    return output


if __name__ == "__main__":
    print(json.dumps(report(),ensure_ascii=False,indent=2))
