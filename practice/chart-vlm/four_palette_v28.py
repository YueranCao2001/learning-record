"""Paired diagnostics only. Never open a training gate on follow-up observations."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from alternate_palette_v28 import ALT, PILOT, prepare
from audit_palette_v28 import COLORS, ROLES, answer, counts, pair, pilot
from plot_four_v28 import svg
from transfer_layout_v19 import REFERENCE, archive, check, encode, lines, load, read_cases, read_run, sha


def errors(items):
    delta = Counter()
    d = Counter()
    for scene,q in items:
        y = q["values"]["diff"]
        check(type(y) is int,"missing direct number or unit")
        gap = y - scene["expected"]
        delta[gap] += 1
        d["right" if not gap else ("under" if gap<0 else "over")] += 1
        d["both_reads"] += q["both_reads"]
        d["wrong_despite_reads"] += q["wrong_despite_reads"]
        d["manual"] += q["manual_correct"]
        d["rescued"] += q["manual_correct"] and bool(gap)
        d["lost"] += not q["manual_correct"] and not gap
    return dict(n=len(items),errors={str(k):v for k,v in sorted(delta.items())},**d)


def compare(original,other):
    paired,by_color = [],{}
    for old,new in zip(original,other,strict=True):
        check({k:v for k,v in old.items() if k!="parent"}==
              {k:v for k,v in new.items() if k!="parent"}, "scene mismatch")
        cells = [s["parent"][view] for s in (old,new) for view in COLORS]
        values = [c["values"]["diff"] for c in cells]
        flags = [c["correct"]["diff"] for c in cells]
        paired.append(dict(scene=old["scene"],expected=old["expected"],values=values,hits=sum(flags),
                           changed=len(set(values))>1,flip=len(set(flags))>1,
                           all_reads=all(c["both_reads"] for c in cells)))
    for group,palette in ((original,COLORS),(other,ALT)):
        for view,color in palette.items():
            by_color[color] = errors([(s,s["parent"][view]) for s in group])
    flips = [{"colors":[x,y],"scenes":[r["scene"] for r in paired if
              (r["values"][i]==r["expected"])!=(r["values"][j]==r["expected"])]}
             for (i,x),(j,y) in combinations(enumerate(by_color),2)]
    return dict(order=list(by_color),by_color=by_color,paired=paired,pairwise=flips,
                hit_histogram=[sum(r["hits"]==n for r in paired) for n in range(5)],
                flip_ids=[r["scene"] for r in paired if r["flip"]],
                changed_ids=[r["scene"] for r in paired if r["changed"]])


def score(root,replay):
    items = prepare(root)
    source,_,layout = pilot(root,True)
    manifest = root/"alternate/combined.jsonl"
    check(sha(manifest)=="d646c7c4b49b7de0e330220037d6da7798cd02e753db3909068004da2d253fb7",
          "alternate manifest drift")
    scores,sizes,run = read_run(root/"probe/alternate",read_cases(manifest),load(REFERENCE),
                                source["parent"],manifest)
    check(sizes==layout, "input layout drift")
    rows = [dict(q,outputs={"parent":scores[q["case_id"]]}) for q in items]
    cells = {(r["scene"],r["view"],r["role"]):r for r in rows}
    other = []
    for q in source["scenes"]:
        observed = [answer({k:cells[q["scene"],view,k] for k in ROLES},"parent") for view in ALT]
        other.append(dict(q,parent=pair(*observed)))
    result = dict(scope="Post-screen only. Four repeated views of each scene. No change to may_train.",
                  pilot=PILOT,run=run,script=sha(Path(__file__)),plot=sha(Path(__file__).with_name("plot_four_v28.py")),
                  manifest=sha(manifest),audit=sha(root/"alternate/audit.json"),alternate=counts(other,"parent"),
                  scenes=other,**compare(source["scenes"],other))
    archive(root/"scores",{"four.json":encode(result),"four.jsonl":lines(rows),
                           "four.svg":svg(source["scenes"],other)},replay)
    return result


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    result = score(args.root,args.replay)
    print(result["hit_histogram"],result["flip_ids"],result["changed_ids"])
