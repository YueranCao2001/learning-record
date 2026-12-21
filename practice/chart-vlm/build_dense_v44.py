"""Single-point reading on paired, counterfactual charts. No difference labels."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

from build_adjacent_v41 import SIZE, PLOT, COLORS, PLAN as VISUAL_LAYOUT
from build_evidence_v42 import inputs
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

DAY = P/"results/2026-12-21"
SEED = 441221
SOURCES = (
    ("各馆借阅量","本","流霞馆 青萝馆 月汐馆 桐花馆 池影馆"),
    ("各园参观人数","人","新芒园 听泉园 槐荫园 晓棠园 山岚园"),
    ("各店发货量","件","竹屿店 鹿溪店 银铃店 淞林店 岩松店"),
    ("各区售票量","张","岩鹭区 暮云区 苏荷区 秋谷区 清荷区"),
    ("沿线各站下车人数","人","堤柳站 空青站 沙棠站 翡翠站 海青站"),
    ("各期印制海报数量","张","雀羽期 叶舟期 朱槿期 白露期 鸢尾期"),
    ("各月售出绘本数量","本","寒露月 浅春月 栀子月 霞光月 远山月"),
    ("沿途各仓入库数量","件","石门仓 玉树仓 星河仓 暖阳仓 霜林仓"),
)
HISTORY = ("evidence-v42/data/manifest.jsonl","gap-v43/data/manifest.jsonl",
           "gap-v43/transfer/data/combined.jsonl")
DENSE = (96,116,704,436)


def prior():
    visible, forbidden, names, series, images, history, _ = inputs()
    for name in HISTORY:
        for q in read(DAY/name):
            names.update(q["labels"])
            series.add(tuple(q["values"]))
            images.add(q["image_sha256"])
            visible.update(combinations(sorted(q["values"], reverse=True),2))
    labels = [label for _,_,group in SOURCES for label in group.split()]
    check(len(set(labels))==len(labels)==40 and not names.intersection(labels),
          "label overlap "+str(names.intersection(labels)))
    return series,images,history,visible


def positions(step,count):
    _,top,_,bottom = PLOT if count==8 else DENSE
    height = bottom-top
    maximum = step*count
    ys = {v:bottom-round(v*(height/maximum)) for v in range(maximum+1)}
    freq = Counter(ys.values())
    return [v for v,y in ys.items() if step//2<=v<=maximum-step//2 and freq[y]==1]


def design(series):
    rng = Random(SEED)
    used,seen,rows = set(),set(),[]
    for cells in (8,20):
        for step in (10,20):
            pool = positions(step,cells)
            for kind in ("bar","line"):
                for n in range(8):
                    scene=len(rows)//2+1
                    key=f"dense-v44-{scene:02d}"
                    src=n%4+(4 if kind=="line" else 0)
                    title,unit,names=SOURCES[src]
                    labels=names.split()
                    idx=(scene+n//4)%5
                    for _ in range(10000):
                        values=rng.sample(pool,5)
                        choices=[x for x in pool if x not in values and
                                 step//2<=abs(x-values[idx])<=step*2 and
                                 (x>values[idx])==(n%2==0)]
                        if not choices:
                            continue
                        other=values.copy()
                        other[idx]=rng.choice(choices)
                        points=set(zip(labels,values))|set(zip(labels,other))
                        if points & used or {tuple(values),tuple(other)} & (series|seen):
                            continue
                        break
                    else:
                        raise ValueError("could not place paired reads")
                    seen.update((tuple(values),tuple(other)))
                    used.update(points)
                    for role,vs in (("original",values),("moved",other)):
                        image=key+"-"+role
                        rows.append(dict(scene=scene,case_id=image,image_id=image,role=role,task="read",
                            split="train",source_group=f"dense-source-{src}",title=title,chart_type=kind,
                            tick_step=step,top_tick=step*cells,labels=labels,values=vs,unit=unit,
                            answer_type="integer",color=COLORS[n//4],pair_id=key,pair_kind="value_change",
                            image_path=f"images/{image}.png",value_labels=False,
                            template_family=f"dense-{cells}-{step}",point=idx,read_label=labels[idx],
                            expected=vs[idx],question=f"读图回答，{labels[idx]}有多少{unit}？"))
    check(len(used)==384 and len(seen)==128,"point overlap")
    return rows


def draw(folder,rows,font):
    import PIL
    from build_release_data import Layout, Source, render, get_font
    check(load(VISUAL_LAYOUT)["render"]=={"font":sha(font),"pillow":PIL.__version__},"renderer changed")
    face=get_font(font,17)
    check(all(face.getbbox(str(t))[3]-face.getbbox(str(t))[1]<16 for t in range(0,401,10)),
          "overlapping dense ticks")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows:
        src=Source(q["source_group"],q["title"],q["unit"],tuple(q["labels"]))
        rect=PLOT if q["top_tick"]//q["tick_step"]==8 else DENSE
        layout=Layout(q["template_family"],SIZE,rect,q["tick_step"],q["top_tick"],
                      False,q["tick_step"]==20,"#F9FBFF")
        render(folder/q["image_path"],q["chart_type"],src,layout,q["values"],q["color"],font)


def build(root,font=None,images=False):
    series,old,history,visible=prior()
    data=design(series)
    folder=root/"data"
    if font is not None:
        check(not folder.exists(),"refuse to replace inputs")
        draw(folder,data,font)
        draw(root/"rebuild",data,font)
        digests={q["image_path"]:sha(folder/q["image_path"]) for q in data}
        check(all(sha(root/"rebuild"/k)==v for k,v in digests.items()),"render drift")
    else:
        digests={q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
        if images or (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in digests.items()),"training image changed")
    check(len(digests)==len(set(digests.values()))==128 and not set(digests.values())&old and
          all(re.fullmatch("[0-9a-f]{64}",v) for v in digests.values()),"image coverage")
    rows=[dict(q,image_sha256=digests[q["image_path"]]) for q in data]
    payload=lines(rows)
    pairs={pair for q in rows for pair in combinations(sorted(q["values"],reverse=True),2)}
    report=dict(scope="Training only. Only the queried point moves. No difference questions.",seed=SEED,
                manifest=sha256(payload).hexdigest(),program=sha(Path(__file__)),history=history,
                previous={name:sha(DAY/name) for name in HISTORY},images=128,questions=128,scenes=64,
                new_label_values=384,new_labels=40,series_overlap=0,image_overlap=0,
                visible_pairs=len(pairs),incidental_overlap=len(pairs&visible))
    archive(folder,{"manifest.jsonl":payload,"audit.json":encode(report)},font is None)
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    print("Questions",len(build(args.root,args.font)))
