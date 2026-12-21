"""v43. Mix short and wider differences on disjoint, original-scale training charts."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

from build_adjacent_v41 import SIZE, PLOT, COLORS, PLAN as VISUAL_LAYOUT, inverse, y_at
from build_evidence_v42 import inputs
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

V42 = P/"results/2026-12-21/evidence-v42"
GAPS = (1,2,3,4,5,6,7,8,10,12,14,16,20,25,30,40)
SEED = 431221
# Training-only families. The two endpoint values and all five category/value
# combinations are checked before rendering. Units and chart types vary.
SOURCES = (
    ("各展室借出画册数量", "本", "雪原厅 琴山厅 青溪厅 暮霞厅 望湖厅"),
    ("各分店售出糕点数量", "盒", "初晴店 绿叶店 虹谷店 润泽店 春野店"),
    ("各园区入场人数", "人", "彩林园 江棠园 白榆园 落星园 小葵园"),
    ("各仓库发出的包裹", "件", "梨湾仓 芦溪仓 初云仓 落霞仓 燕归仓"),
    ("沿线各站下车人数", "人", "石笛站 南野站 叠云站 书港站 竹清站"),
    ("各轮次印制的照片", "张", "甲轮次 乙轮次 丙轮次 丁轮次 戊轮次"),
    ("沿途各站收取的包裹", "件", "梦湖站 银杉站 琴溪站 桥湾站 静沙站"),
    ("沿线各馆补充的图书", "本", "奇石馆 飞萤馆 叶脉馆 晴雨馆 晨雾馆"),
)


def prior():
    visible, forbidden, labels, series, images, history, _ = inputs()
    manifest = V42/"data/manifest.jsonl"
    check(sha(manifest) == load(V42/"data/audit.json")["manifest"] ==
          "35d4e81b2d44661a374c1a006b0184431f24c8b9ec8fb559dabc0d28cab3fc78", "v42 drift")
    for q in read(manifest):
        points = set(combinations(sorted(q["values"],reverse=True),2))
        visible.update(points)
        forbidden.update(points)
        labels.update(q["labels"])
        series.add(tuple(q["values"]))
        images.add(q["image_sha256"])
    names = [k for _,_,src in SOURCES for k in src.split()]
    check(len(set(names)) == len(names) == 40 and not set(names)&labels, "training label reuse")
    return visible,forbidden,series,images,history


def allocate(visible, forbidden):
    rng = Random(SEED)
    targets, layout = set(), []
    for step in (10,20):
        for g in GAPS:
            pairs = [(v+g,v) for v in range(step//2,8*step-step//2-g+1)
                     if (v+g,v) not in forbidden|targets]
            check(len(pairs)>=2, "cannot fill the training design")
            rng.shuffle(pairs)
            pairs.sort(key=lambda pair: (pair in visible, min(pair[1],8*step-pair[0]) < step))
            for kind, pair in zip(("bar","line"),pairs[:2],strict=True):
                targets.add(pair)
                layout.append((step,g,kind,pair))
    check(len(targets)==64 and not targets & forbidden, "training pair reuse")
    return layout, targets


def design(visible, forbidden, series):
    layout, targets = allocate(visible,forbidden)
    rng = Random(SEED+1)
    used, seen, data = set(), set(), []
    for i,(step,g,kind,(hi,lo)) in enumerate(layout,1):
        pool = list(range(4)) if kind=="bar" else list(range(4,8))
        rng.shuffle(pool)
        pool.sort(key=lambda n:sum(q["source_group"]==f"gap-source-{n}" for q in data))
        choices = [v for v in range(step//2,8*step-step//2+1)
                   if min(abs(v-hi),abs(v-lo))>=3 and (g>8 or not lo < v < hi)]
        rng.shuffle(choices)
        found = None
        for triple in combinations(choices,3):
            if min(abs(a-b) for a,b in combinations(triple,2))<3:
                continue
            shown = set(combinations(sorted([hi,lo,*triple],reverse=True),2))
            if shown & targets != {(hi,lo)}:
                continue
            for src in pool:
                title,unit,names = SOURCES[src]
                labels = names.split()
                idx = list(range(5))
                rng.shuffle(idx)
                values = [0]*5
                for k,v in zip(idx,[hi,lo,*triple],strict=True):
                    values[k] = v
                points = set(zip(labels,values))
                if not points & used and tuple(values) not in series|seen:
                    found = (src, labels, values, points, idx[:2])
                    break
            if found:
                break
        check(found is not None,"training scene allocation")
        src, labels, values, points, (a,b) = found
        used.update(points)
        seen.add(tuple(values))
        key = f"gap-v43-{i:02d}"
        common = dict(scene=i, split="train", source_group=f"gap-source-{src}", title=title,
                      chart_type=kind, tick_step=step, top_tick=8*step, labels=labels, values=values,
                      unit=unit, answer_type="integer", color=COLORS[(GAPS.index(g)+int(kind=="line"))%2],
                      pair_id=key, pair_kind="annotation_change", band="small" if g<=8 else "large")
        for role in ("plain","marked","high","low"):
            marked = role=="marked"
            image = key+("-marked" if marked else "-plain")
            q = dict(common, case_id=key+"-"+role, role=role, image_id=image,
                     image_path=f"images/{image}.png", value_labels=marked,
                     template_family=f"gap-{step}-"+("labels" if marked else "axis"))
            if role in ("plain","marked"):
                q.update(task="difference",expected=g,indices=[a,b],operands=[hi,lo],
                         operand_labels=[labels[a],labels[b]],
                         question=f"读图计算，{labels[a]}比{labels[b]}多多少{unit}？")
            else:
                j = a if role=="high" else b
                q.update(task="read",point=j,read_label=labels[j],expected=values[j],
                         question=f"读图回答，{labels[j]}有多少{unit}？")
            data.append(q)
    check(len(used)==320 and len(seen)==64, "point or series overlap")
    return data,targets


def draw(folder,rows,font):
    import PIL
    from build_release_data import Layout, Source, render
    check(load(VISUAL_LAYOUT)["render"]=={"font":sha(font),"pillow":PIL.__version__},"renderer changed")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows:
        if q["task"]!="difference":
            continue
        source = Source(q["source_group"],q["title"],q["unit"],tuple(q["labels"]))
        layout = Layout(q["template_family"],SIZE,PLOT,q["tick_step"],q["top_tick"],
                        q["value_labels"],q["tick_step"]==20,"#F9FBFF")
        render(folder/q["image_path"],q["chart_type"],source,layout,q["values"],q["color"],font)


def build(root,font=None,images=False):
    visible,blocked,series,old,history = prior()
    data,targets = design(visible,blocked,series)
    for step in (10,20):
        back = inverse(step)
        check(all(back[y_at(v,step)]==v for q in data if q["tick_step"]==step for v in q["values"]),
              "not integer invertible")
    folder=root/"data"
    if font is not None:
        check(not folder.exists(),"refuse to replace training inputs")
        draw(folder,data,font)
        draw(root/"rebuild",data,font)
        digests={q["image_path"]:sha(folder/q["image_path"]) for q in data if q["task"]=="difference"}
        check(all(sha(root/"rebuild"/k)==v for k,v in digests.items()),"rebuild mismatch")
    else:
        digests={q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
        if images or (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in digests.items()),"training image changed")
    check(len(digests)==len(set(digests.values()))==128 and not set(digests.values())&old and
          all(re.fullmatch("[0-9a-f]{64}",v) for v in digests.values()),"image coverage")
    rows=[dict(q,image_sha256=digests[q["image_path"]]) for q in data]
    payload=lines(rows)
    report=dict(scope="Training only. Both views of a chart share the same pair.",seed=SEED,
                manifest=sha256(payload).hexdigest(),program=sha(Path(__file__)),history=history,
                previous=sha(V42/"data/manifest.jsonl"),images=128,questions=256,unique_targets=64,
                target_overlap=sorted(targets&blocked), earlier_visible=sorted(targets&visible),
                new_label_values=320,new_labels=40,series_overlap=0,image_overlap=0,
                gaps=dict(sorted(Counter(q["expected"] for q in data if q["role"]=="plain").items())))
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
