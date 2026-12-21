"""v53 training-only comparison of axis density at identical point coordinates.

Each graph has two independent reads and one direct subtraction question. A
separate text-only probe gives the operands explicitly. None is a release test.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

import transfer_recall_v51 as v51
from transfer_recall_v51 import DAY, P, XS, SIZE, archive, check, cooccurrences, encode, lines, load, read, sha

SEED = 531221
V51 = DAY/"recall-v51"
V52 = DAY/"mix-v52"
PLOT = (96,106,704,442)
DENSE, COARSE = 24,12
COLORS = ("#184F79","#913D26")
NAMES = "岚溪 绣山 鸣阳 青浦 华洲 冬晴 锦园 枫浦 云舟 海晏 风汀 梧溪 星晴 玉汀 霜溪 古榭 秋汀 清桥 鹭鸣 林堤".split()
SOURCES = (
    ("站","沿途各站乘车人数","人"),
    ("馆","各馆图书借出量","本"),
    ("铺","各铺月饼销量","盒"),
    ("仓","各仓配件出货量","件"),
    ("店","沿街各店画册销量","本"),
    ("场","各场门票售出量","张"),
    ("苑","沿线各苑快递签收量","件"),
    ("区","各区问卷回收量","份"),
)
# Per chart type and step: two exact ticks, two midpoints, mixed, then off-grid controls.
STRATA = (("tick","tick"),("half","half"),("half","tick"),("tick","half"),
          ("half","other"),("other","half"),("tick","other"),("other","tick"))


def inventory():
    check(sha(P/"transfer_recall_v51.py")=="f2c6a9d85b39818646b7e8e9bb58b785bb50939e46e8d25668040152cc96d038",
          "old inventory changed")
    visible,series,images,labels,history,sources = v51.inventory(V51)
    manifest = V51/"transfer/data/combined.jsonl"
    check(sha(manifest)=="ac58e1afe13975fb9392feae40b27f4db9dba4dd84e0f51b613438a85ca7d0fd",
          "v51 panel drift")
    panel = V52/"transfer/data/combined.jsonl"
    check(sha(panel)=="488ca941ef0934e2b0b2f2b3a6a464a0af535b0cb8f09480d5b963848ff20d86",
          "v52 panel drift")
    for path in (manifest,panel):
        rows=read(path)
        check(len(rows)==192 and len({r["image_sha256"] for r in rows})==32,"incomplete previous panel")
        visible.update(cooccurrences(rows))
        series.update(tuple(r["values"]) for r in rows)
        images.update(r["image_sha256"] for r in rows)
        labels.update(name for r in rows for name in r["labels"])
        sources[path.relative_to(DAY).as_posix()]=sha(path)
    check(len(visible)==15948, "missing historical pairs")
    return visible,series,images,labels,dict(sources=sources,history=history["sources_sha256"],
                                            pairs=len(visible),digest=sha256(encode(sorted(visible))).hexdigest())


def location(x,step):
    return "tick" if x%step==0 else "half" if x%step==step//2 else "other"


def domain(step):
    # No values in the original 8-interval evaluation pool, and no values
    # in the new upper tick ranges used to allocate fresh transfer triples.
    lo,hi={10:(161,230),20:(320,454)}[step]
    return sorted(v for v in v51.unique(step,DENSE) if lo<=v<=hi)


def sample(blocked,series):
    rng=Random(SEED)
    targets=set()
    specs=[]
    for step in (10,20):
        values=domain(step)
        for n,(high_kind,low_kind) in enumerate(STRATA):
            pool=[(h,l) for h in values for l in values if h-l>=3 and h>=19*step and
                  location(h,step)==high_kind and location(l,step)==low_kind and
                  (h,l) not in blocked]
            rng.shuffle(pool)
            # Prefer close operands when geometry and historical exclusions allow it.
            pool.sort(key=lambda z:(z[0]-z[1]>step,z[0]-z[1]>2*step))
            check(len(pool)>=2,"insufficient unseen pairs")
            for c,kind in enumerate(("bar","line")):
                pair=pool[c]
                check(pair not in targets,"target reused")
                targets.add(pair)
                specs.append((kind,step,pair,n))
    rng.shuffle(specs)
    series_keys={tuple(sorted(v)) for v in series}
    seen=set()
    for scene,(kind,step,(h,l),n) in enumerate(specs,1):
        pool=[x for x in domain(step) if x not in (h,l) and x%5]
        for _ in range(2000):
            vals=[h,l,*rng.sample(pool,3)]
            key=tuple(sorted(vals))
            pairs=set(combinations(key[::-1],2))
            if (min(b-a for a,b in zip(key,key[1:]))>=3 and key not in series_keys and
                    not pairs & seen and pairs & targets=={(h,l)}):
                seen.update(pairs)
                series_keys.add(key)
                break
        else:
            raise ValueError("no disjoint series")
        rng.shuffle(vals)
        yield scene,kind,step,vals,vals.index(h),vals.index(l),COLORS[(n+(kind=="line"))%2]


def design(blocked,series,old_labels):
    charts=[]
    text=[]
    for scene,kind,step,values,h,l,color in sample(blocked,series):
        # Allocate one distinct set of category names per scene.
        src=(scene-1)%8
        suffix,title,unit=SOURCES[src]
        first=(scene-1)//8*5
        names=[label+suffix for label in NAMES[first:first+5]]
        check(not old_labels.intersection(names),"old source category reused")
        high,low=names[h],names[l]
        a,b=values[h],values[l]
        pair=f"scale-v53-{scene:02d}"
        question=f"读图计算，{high}比{low}多多少{unit}？"
        for view,intervals in (("coarse",COARSE),("dense",DENSE)):
            tick=DENSE*step//intervals
            image=pair+"-"+view
            common=dict(split="train",scene=scene,source_group=pair,view=view,pair_id=pair,
                        chart_type=kind,pair_kind="density_change",title=title,labels=names,
                        template_family=f"scale-v53-{tick}-{view}",color=color,unit=unit,
                        top_tick=DENSE*step,tick_step=tick,intervals=intervals,value_labels=False,
                        values=values,indices=[h,l],answer_type="integer",image_id=image,
                        image_path=f"images/{image}.png")
            for role,i in (("high",h),("low",l)):
                charts.append(dict(common,case_id=image+"-"+role,role=role,task="read",point=i,
                                   read_label=names[i],expected=values[i],
                                   question=f"读图回答，{names[i]}有多少{unit}？"))
            charts.append(dict(common,case_id=image+"-diff",role="diff",task="difference",
                               expected=a-b,operands=[a,b],operand_labels=[high,low],question=question))
        text.append(dict(split="diagnostic",scene=scene,source_group=pair,case_id=pair+"-text",
                         pair_id=pair,task="difference",unit=unit,answer_type="integer",expected=a-b,
                         operands=[a,b],operand_labels=[high,low],
                         question=f"{high}有{a}{unit}，{low}有{b}{unit}。{high}比{low}多多少{unit}？"))
    check(len(charts)==len({r["case_id"] for r in charts})==192 and
          len({name for r in charts for name in r["labels"]})==160 and
          len(text)==len({r["case_id"] for r in text})==32 and
          all(not re.search(r"\d",r["question"]) for r in charts),"question coverage")
    return charts,text


def ordinate(q,v):
    return PLOT[3]-round(v*((PLOT[3]-PLOT[1])/q["top_tick"]))


def render(folder,charts,font):
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette=GEOMETRY["train"]
    check(size==SIZE and set(palette)==set(COLORS) and
          load(V51/"transfer/data/audit.json")["environment"]==dict(pillow=PIL.__version__,font=sha(font)),
          "renderer drift")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    left,top,right,bottom=PLOT
    for q in charts[::3]:
        image=Image.new("RGB",SIZE,bg)
        draw=ImageDraw.Draw(image)
        boxes=[]
        def label(x,y,s,n,anchor):
            face=get_font(font,n)
            box=draw.textbbox((x,y),s,font=face,anchor=anchor)
            check(0<=box[0]<box[2]<=SIZE[0] and 0<=box[1]<box[3]<=SIZE[1] and
                  v51.gap(box,[95,top-7,706,bottom+8])>0 and
                  all(v51.gap(box,old)>0 for old in boxes),"overlapping text")
            boxes.append(box)
            draw.text((x,y),s,font=face,fill=TEXT,anchor=anchor)
        is_left=q["top_tick"]==480
        label(left if is_left else SIZE[0]//2,top-75,q["title"],32,"lm" if is_left else "mm")
        label(left,top-32,"单位："+q["unit"],20,"lm")
        for tick in range(0,q["top_tick"]+1,q["tick_step"]):
            y=ordinate(q,tick)
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            label(left-12,y,str(tick),17,"rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,name in zip(XS,q["labels"],strict=True):
            label(x,465,name,21,"mm")
        points=[(x,ordinate(q,v)) for x,v in zip(XS,q["values"],strict=True)]
        color=q["color"]
        if q["chart_type"]=="bar":
            for x,y in points:
                draw.rectangle((x-32,y,x+32,bottom-1),fill=color)
        else:
            draw.line(points,fill=color,width=5)
            for x,y in points:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=bg,width=1)
        image.save(folder/q["image_path"],format="PNG")


def build(root,font=None,images=False):
    visible,series,old_images,labels,history=inventory()
    charts,text=design(visible,series,labels)
    folder=root/"data"
    if font is not None:
        check(not folder.exists(),"choose an empty data directory")
        render(folder,charts,font)
        hashes={q["image_path"]:sha(folder/q["image_path"]) for q in charts[::3]}
    else:
        hashes={q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
    check(len(hashes)==len(set(hashes.values()))==64 and not old_images.intersection(hashes.values()) and
          all(re.fullmatch("[0-9a-f]{64}",s) for s in hashes.values()),"image drift")
    rows=[dict(q,image_sha256=hashes[q["image_path"]]) for q in charts]
    if images or (folder/"images").exists():
        check(all(sha(folder/q["image_path"])==q["image_sha256"] for q in rows[::3]),"training image drift")
    payload=lines(rows)
    probes=lines(text)
    pairs={tuple(q["operands"]) for q in text}
    positions=Counter(location(v,q["tick_step"]) for q in rows if q["view"]=="dense"
                      and q["task"]=="difference" for v in q["operands"])
    check(len(pairs)==32 and not pairs & visible and len(cooccurrences(rows))==320 and
          all(set(q["values"])<=v51.unique(q["top_tick"]//DENSE,DENSE) for q in charts[::3]),
          "ambiguous point or reused target")
    audit=dict(scope="Training only. Text probes reuse the same operands and are not acceptance results.",
               program=sha(Path(__file__)),seed=SEED,manifest=sha256(payload).hexdigest(),
               text=sha256(probes).hexdigest(),scenes=32,images=64,questions=192,text_probes=32,
               canvas=list(SIZE),plot=list(PLOT),tick_pixels=dict(coarse=28,dense=14),
               history=history,dense_endpoint_positions=dict(positions),known_target_overlap=0,
               incidental_overlap=len(cooccurrences(rows)&visible),unique_inverse_points=160,
               series_overlap=0,image_overlap=0,labels=160)
    archive(folder,{"manifest.jsonl":payload,"text.jsonl":probes,"audit.json":encode(audit)},font is None)
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    print("Training cases",len(build(args.root,args.font)))
