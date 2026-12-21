"""Matched 2x2 display diagnostic on frozen v43. No evaluation or release data are opened."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

from history_v41 import inventory, digest
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

PLAN = Path(__file__).with_name("scale-plan-v46.json")
DAY = P/"results/2026-12-21"
GAP = DAY/"gap-v43"
RECENT = ("adjacent-v41/data/manifest.jsonl", "evidence-v42/data/manifest.jsonl",
          "gap-v43/data/manifest.jsonl", "gap-v43/transfer/data/combined.jsonl",
          "dense-v44/data/manifest.jsonl")
VIEWS = {"s1": (8,1), "s2": (8,2), "d1": (20,1), "d2": (20,2)}
SIZE = (768,512)
PLOT = (96,112,696,432)
STATIONS = (
    "流光 白榆 青瓦 榕荫 碧松", "锦华 锦宁 吟风 春锦 林汀",
    "凤鸣 云林 初雪 白杨 沐阳", "华灯 安宁 花溪 观月 松川",
    "碧泉 迎风 秋岚 溪木 瀑泉", "拂柳 漫沙 望海 滨河 桂川",
    "鸣翠 霜桥 翠竹 听雨 星海", "远山 云锦 桥西 珠湾 湘竹",
)


def inputs():
    plan = load(PLAN)
    for path, pin in plan["inputs"].items():
        check(sha(P/path) == pin, "dependency drift: "+path)
    check(sha(Path(__file__)) == plan["builder"], "builder drift")
    dev = load(GAP/"scores/dev.json")
    check(dev["candidate"] == "gap" and dev["checkpoint"] == "s064"
          and dev["adapters"]["gap"] == plan["adapter"] ==
          load(GAP/"train/gap/train-receipt.json")["artifact_sha256"], "wrong reference adapter")
    visible, protected, names, series, images, history = inventory()
    check(load(DAY/"adjacent-v41/data/audit.json")["history"] == history, "source inventory drift")
    recent = set()
    for name in RECENT:
        for q in read(DAY/name):
            recent.update(combinations(sorted(q["values"],reverse=True),2))
            series.add(tuple(q["values"]))
            images.add(q["image_sha256"])
            names.update(q["labels"])
    check(len(recent) == 2096, "recent history coverage")
    return plan, visible, protected, recent, names, series, images, history


def point(i,value,scale):
    return scale*(156+120*i), scale*(432-2*value)


def design(plan, visible, protected, recent, names, series):
    labels = [[s+"站" for s in group.split()] for group in STATIONS]
    new = {s for group in labels for s in group}
    check(len(new) == 40 and not new & names, "old category: "+str(new & names))
    old_series = {tuple(sorted(v)) for v in series}
    reserved = set(map(tuple,plan["pairs"]))
    check(len(reserved) == 8 and not reserved & (visible | protected | recent), "target exposure")
    check([a-b for a,b in plan["pairs"]] == [1,1,2,2,17,17,21,21], "gap balance")
    rng = Random(plan["seed"])
    rows, capacities, seen = [], {}, set()
    off_grid = [v for v in range(12,149) if v%8 and v%20]
    for n, ((hi,lo),group) in enumerate(zip(plan["pairs"],labels,strict=True)):
        gap = hi-lo
        pool = {(x,x-gap) for x in off_grid if x-gap in off_grid}
        capacities[str(gap)] = len(pool-visible-recent)
        check((hi,lo) in pool and gap not in (hi,lo), "off-grid endpoints required")
        i = n+1
        kind = "line" if n%2 else "bar"
        start = (n//2+n%2)%4
        h,l = (start,start+1) if start%2 else (start+1,start)
        candidates = [v for v in off_grid if (v<lo-5 or v>hi+5) and v!=gap]
        rng.shuffle(candidates)
        for triple in combinations(candidates,3):
            values = list(triple)
            values[start:start] = [hi,lo] if h==start else [lo,hi]
            ordered = tuple(sorted(values))
            if (ordered not in old_series and ordered not in seen and
                    set(combinations(ordered[::-1],2)) & reserved == {(hi,lo)}
                    and min(abs(x-y) for x,y in combinations(triple,2)) >= 6):
                seen.add(ordered)
                break
        else:
            raise ValueError("no disjoint series")
        a,b = group[h],group[l]
        key = f"scale-v46-{i:02d}"
        for variant,(cells,scale) in VIEWS.items():
            img = key+"-"+variant
            step = 160//cells
            width,height = [x*scale for x in SIZE]
            inverse = {point(0,v,scale)[1]: v for v in range(161)}
            check(len(inverse)==161 and all(inverse[point(j,v,scale)[1]]==v
                                           for j,v in enumerate(values)), "ambiguous point")
            common = dict(scene=i,variant=variant,gap=gap,split="diagnostic",
                          source_group=key,labels=group,title="沿线各站上车人数",
                          unit="人",answer_type="integer",value_labels=False,top_tick=160,
                          tick_step=step,cells=cells,scale=scale,chart_type=kind,
                          color=("#184F79","#913D26")[(n//2+n%2)%2],
                          template_family="v46-"+variant,values=values,pair_id=key,
                          pair_kind="display_change",image_id=img,image_path=f"images/{img}.png",
                          size=[width,height],grid=[1,height//16,width//16],
                          operands=[hi,lo],operand_labels=[a,b],indices=[h,l])
            for role,j in (("high",h),("low",l)):
                rows.append(dict(common,case_id=img+"-"+role,role=role,task="read",
                                 expected=values[j],point=j,read_label=group[j],
                                 question=f"读图回答，{group[j]}有多少人上车？"))
            rows.append(dict(common,case_id=img+"-diff",role="diff",task="difference",
                             expected=gap,question=f"读图计算，{a}比{b}多多少人上车？"))
    check(len(seen)==8 and len({q["case_id"] for q in rows})==96
          and all(not re.search(r"\d",q["question"]) for q in rows), "question coverage")
    return rows, capacities


def materialize(folder, rows, font):
    import PIL
    from PIL import Image, ImageDraw, ImageFont, ImageColor
    check(load(PLAN)["render"]=={"font":sha(font),"pillow":PIL.__version__}, "renderer changed")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::3]:
        s, color = q["scale"],q["color"]
        bg = "#F9FBFF"
        chart = Image.new("RGB",tuple(q["size"]),bg)
        draw = ImageDraw.Draw(chart)
        left,top,right,bottom = (v*s for v in PLOT)
        def label(x,y,text,size,anchor):
            face = ImageFont.truetype(str(font),s*size)
            box = draw.textbbox((x,y),text,font=face,anchor=anchor)
            check(0<box[0]<box[2]<chart.width and 0<box[1]<box[3]<chart.height,"text clipped")
            check(box[2]<left or box[3]<top or box[1]>bottom,"text inside plotting area")
            draw.text((x,y),text,fill="#233442",font=face,anchor=anchor)
            return box
        label(left,39*s,q["title"],32,"lm")
        unit = label(left,80*s,"单位："+q["unit"],20,"lm")
        last = unit[3]
        for tick in range(160,-1,-q["tick_step"]):
            y = point(0,tick,s)[1]
            draw.line((left,y,right,y),fill="#C3CCD1",width=s)
            box = label(left-12*s,y,str(tick),15,"rm")
            check(box[1]>last, "overlapping tick labels")
            last = box[3]
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2*s)
        points = [point(j,v,s) for j,v in enumerate(q["values"])]
        for (x,y),name in zip(points,q["labels"],strict=True):
            label(x,bottom+29*s,name,21,"mm")
        if q["chart_type"] == "bar":
            for x,y in points:
                draw.rectangle((x-32*s,y,x+32*s,bottom-1),fill=color)
        else:
            draw.line(points,fill=color,width=5*s)
            for x,y in points:
                r = 7*s
                draw.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=bg,width=s)
        ink = ImageColor.getrgb(color)
        for (x,y),v in zip(points,q["values"],strict=True):
            check((bottom-y)==v*2*s and chart.getpixel((x,y))==ink, "point mismatch")
            if q["chart_type"]=="bar":
                check(chart.getpixel((x,y-1))!=ink, "bar height mismatch")
            else:
                check(all((chart.getpixel((x,y+d))==ink)==(abs(d)<=6*s)
                          for d in range(-7*s,7*s+1)), "marker mismatch")
        chart.save(folder/q["image_path"],format="PNG")


def build(root,font=None):
    plan,visible,protected,recent,names,series,images,history = inputs()
    rows, capacities = design(plan,visible,protected,recent,names,series)
    folder = root/"data"
    paths = {q["image_path"] for q in rows}
    if font is not None:
        check(not folder.exists() and not (root/"rebuild").exists(),"output exists")
        materialize(folder,rows,font)
        materialize(root/"rebuild",rows,font)
        hashes = {k:sha(folder/k) for k in paths}
    else:
        hashes = {q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
    check(set(hashes)==paths and len(paths)==len(set(hashes.values()))==32 and
          all(re.fullmatch("[a-f0-9]{64}",x) for x in hashes.values()) and
          not images.intersection(hashes.values()),"image collision")
    for directory in (folder,root/"rebuild"):
        if (directory/"images").exists():
            check(all(sha(directory/k)==v for k,v in hashes.items()), "render drift")
    payload = lines([dict(q,image_sha256=hashes[q["image_path"]]) for q in rows])
    used = {tuple(q["operands"]) for q in rows}
    all_pairs = {p for q in rows for p in combinations(sorted(q["values"],reverse=True),2)}
    report = dict(scope=plan["scope"],plan=sha(PLAN),manifest=sha256(payload).hexdigest(),
                  scenes=8,images=32,questions=len(rows),new_labels=40,series_overlap=0,
                  image_overlap=0,history=history,recent={f:sha(DAY/f) for f in RECENT},
                  recent_visible=len(recent),recent_digest=digest(sorted(recent)),
                  earlier_targets=sorted(used&protected),earlier_visible=sorted(used&visible),
                  recent_overlap=sorted(used&recent),strict_pairs_available=capacities,
                  incidental_non_target_pairs=sorted((all_pairs-used)&(visible|recent)),
                  pixels_per_unit={"1":2,"2":4},points_checked=160,views=VIEWS)
    archive(folder,{"manifest.jsonl":payload,"audit.json":encode(report)},font is None)
    print(report["manifest"],"incidental pairs",len(report["incidental_non_target_pairs"]))
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--font",type=Path)
    group.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    build(args.root,args.font)
