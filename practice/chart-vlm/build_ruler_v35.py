"""Re-query original eight-interval TRAIN charts only, no new values or held-out prompts."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from shutil import copyfile

from build_paired_v34 import original
from transfer_layout_v19 import P, archive, check, encode, lines, read, sha

SOURCE = P / "results/2026-12-14/v3/data/train/manifest.jsonl"
ORIGINAL = "b23d861046a7d85f641ee10c6b9b281ae272bcaf33cacf1fbafd1880cad4c815"
SEED = 351208


def label(row, group, target, rng, names):
    bar, unit, captions = names[row["source_group"]]
    vs, step = row["values"], row["tick_step"]
    check(not row["value_labels"] and bar == row["chart_type"] and len(set(vs)) == 5, "invalid source")
    pairs = [(abs(a-b),max(a,b),min(a,b)) for a,b in combinations(vs,2)]
    if target == "near":
        candidates = [q for q in pairs if q[0] == step]
    elif target == "far":
        distance = (2+(group-1)%3)*step
        candidates = [q for q in pairs if q[0] == distance]
    elif target == "fine":
        candidates = [q for q in sorted(pairs) if list(q[1:])!=row.get("operands")][:2]
    else:
        check(target == "point", "unknown role")
        candidates = pairs
    gap, a, b = rng.choice(candidates)
    x, y = captions[vs.index(a)], captions[vs.index(b)]
    result = {k:row[k] for k in ("split","chart_type","source_group","template_family","tick_step",
              "value_labels","values","color","image_path","image_sha256","position")}
    result.update(case_id=f"ruler-v35-{group:02d}-{target}", scene=group, origin=row["case_id"],
                  role=target, unit=unit, answer_type="integer")
    if target == "point":
        a = sorted(vs)[(group-1)%5]
        x = captions[vs.index(a)]
        result.update(task="read",read_label=x,expected=a,question=f"读图回答，{x}有多少{unit}？")
    else:
        result.update(task="difference",operands=[a,b],operand_labels=[x,y],expected=gap,
                      question=f"读图计算，{x}比{y}多多少{unit}？")
    return result


def design():
    check(sha(SOURCE)==ORIGINAL, "training source drift")
    src = read(SOURCE)
    check(len(src)==96 and all(q["split"]=="train" for q in src), "training pool changed")
    mid = [r for r in src if not r["value_labels"] and r["position"]=="midpoint"]
    other = [r for r in src if not r["value_labels"] and r["position"]!="midpoint"]
    labelled = [r for r in src if r["value_labels"] and r["task"]=="difference"]
    check(len(mid)==len(other)==len(labelled)==24, "training strata")
    rng = Random(SEED)
    names, rows = original.catalog(), []
    for pool in (mid,other,labelled):
        rng.shuffle(pool)
    for i,(a,b,c) in enumerate(zip(mid,other,labelled,strict=True),1):
        check(all(v%a["tick_step"]==a["tick_step"]//2 for v in a["values"]), "not midpoints")
        batch = [label(a,i,"near",rng,names),label(a,i,"far",rng,names),
                 label(a,i,"point",rng,names),label(b,i,"fine",rng,names)]
        for item,tag in ((b,"rehearse"),(c,"labels")):
            batch.append(dict(item,scene=i,role=tag,origin=item["case_id"],case_id=f"ruler-v35-{i:02d}-{tag}"))
        rows.extend(batch)
    check(len(set(q["case_id"] for q in rows))==144, "duplicate ids")
    return rows


def build(root, source=None, images=False):
    rows = design()
    folder = root/"data"
    if source is not None:
        check(not folder.exists() and sha(source)==ORIGINAL, "destination or training input")
        (folder/"images").mkdir(parents=True)
    seen = {}
    for q in rows:
        name = q["image_path"]
        target = folder/name
        check(target.parent==folder/"images" and target.suffix==".png","image path")
        if name not in seen and source is not None:
            check(sha(source.parent/name)==q["image_sha256"],"training PNG drift")
            copyfile(source.parent/name,target)
        if name not in seen and (images or source is not None):
            check(sha(target)==q["image_sha256"],"staged image drift")
        check(seen.setdefault(name,q["image_sha256"])==q["image_sha256"],"inconsistent image")
    audit = dict(training_source=ORIGINAL,script=sha(Path(__file__)),seed=SEED,images=len(seen),
                 unique_images=len(set(seen.values())),rows=len(rows),
                 unique_questions=len({(q["image_sha256"],q["question"]) for q in rows}),
                 roles=dict(Counter(q["role"] for q in rows)),tasks=dict(Counter(q["task"] for q in rows)),
                 gaps={k:dict(sorted(Counter(str(q["expected"]) for q in rows if q["role"]==k).items()))
                       for k in ("near","far","fine")})
    archive(folder,{"manifest.jsonl":lines(rows),"audit.json":encode(audit)},source is None)
    return rows


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    arg = cli.add_mutually_exclusive_group(required=True)
    arg.add_argument("--source",type=Path)
    arg.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    print(len(build(args.root,args.source)))
