"""Two matched curricula on existing v3 training images only."""
from collections import Counter
from pathlib import Path
from random import Random
import argparse
import shutil

from build_ruler_v35 import SOURCE, ORIGINAL, original
from transfer_layout_v19 import archive, check, encode, lines, read, sha

ARMS = ("repeat", "ticks")
SEED = 381218


def examples(src, index, point, other, names, arm):
    values, step = src["values"], src["tick_step"]
    check(arm in ARMS and src["split"] == "train" and not src["value_labels"]
          and point != other and len(values) == len(set(values)) == 5, "source or target drift")
    value, name = values[point], names[point]
    lower = value // step * step
    check(0 <= lower < value < lower + step <= 8*step, "target not inside a tick interval")
    high, low = sorted((point, other), key=values.__getitem__, reverse=True)
    unit = src["unit"]
    fields = ("split","source_group","chart_type","image_path","image_sha256","values",
              "tick_step","color","unit","value_labels")
    shared = dict({k:src[k] for k in fields}, answer_type="integer", point=point,
                  source=src["case_id"], block=index, label=name)
    direct = (f"读图回答，{name}有多少{unit}？", value)
    parts = [(f"图中{name}对应的数值紧邻的下方刻度是多少{unit}？", lower),
             (f"图中{name}的数值比紧邻的下方刻度高多少{unit}？", value-lower)]
    difference = (f"读图计算，{names[high]}比{names[low]}多多少{unit}？", values[high]-values[low])
    tasks = [direct, *(parts if arm=="ticks" else [direct,direct]), difference]
    for j,(prompt,expected) in enumerate(tasks):
        row = dict(shared, case_id=f"ticks-v38-{index:02d}-{j}", role=("direct","lower","offset","gap")[j]
                   if arm=="ticks" else ("direct","copy1","copy2","gap")[j],
                   question=prompt, expected=expected, task="difference" if j==3 else "read")
        if j==3:
            row.update(operands=[values[high],values[low]],indices=[high,low])
        yield row


def design():
    check(sha(SOURCE)==ORIGINAL, "source changed")
    catalog = original.catalog()
    pool = [r for r in read(SOURCE) if not r["value_labels"]]
    check(len(pool)==48 and len({r["image_sha256"] for r in pool})==48, "source size")
    rng = Random(SEED)
    rng.shuffle(pool)
    groups = []
    for n,src in enumerate(pool):
        a,b = n%5, (n+1+n%4)%5
        groups.extend([(src,a,b),(src,b,a)])
    rng.shuffle(groups)
    result = {}
    for arm in ARMS:
        data = []
        for i,(src,point,other) in enumerate(groups,1):
            kind, unit, names = catalog[src["source_group"]]
            check(kind==src["chart_type"] and src["unit"]==(None if src["task"]=="highest" else unit), "labels")
            data.extend(examples(dict(src,unit=unit),i,point,other,names,arm))
        result[arm] = data
    for i,(a,b) in enumerate(zip(*result.values(),strict=True)):
        check(a["case_id"]==b["case_id"] and a["image_sha256"]==b["image_sha256"] and
              (i%4 in (1,2) or a==b), "arms are not matched")
    return result


def build(root, source=None, images=False):
    rows = design()
    data = root/"data"
    if source is not None:
        check(not data.exists() and sha(source)==ORIGINAL, "invalid source or output")
        (data/"images").mkdir(parents=True)
    seen = {}
    for q in rows["ticks"]:
        file = q["image_path"]
        dest = data/file
        check(dest.parent==data/"images" and dest.suffix==".png","invalid image path")
        if file not in seen:
            if source is not None:
                check(sha(source.parent/file)==q["image_sha256"],"image source changed")
                shutil.copyfile(source.parent/file,dest)
            if images or source is not None:
                check(sha(dest)==q["image_sha256"],"image changed")
        check(seen.setdefault(file,q["image_sha256"])==q["image_sha256"],"image mismatch")
    direct = rows["ticks"][::4]
    audit = dict(source=ORIGINAL,seed=SEED,script=sha(Path(__file__)),images=len(seen),
                 points=len(direct), counts={k:len(r) for k,r in rows.items()},
                 unique_prompts={k:len({(q["image_sha256"],q["question"]) for q in r}) for k,r in rows.items()},
                 positions=dict(sorted(Counter(str(q["point"]) for q in direct).items())),
                 offsets=dict(sorted(Counter(str(q["expected"]%q["tick_step"]) for q in direct).items())))
    archive(data, {"audit.json":encode(audit),**{k+".jsonl":lines(r) for k,r in rows.items()}},source is None)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path)
    group.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    build(args.root,args.source)
