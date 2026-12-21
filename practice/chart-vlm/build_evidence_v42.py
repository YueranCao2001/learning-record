"""v42 diagnostic. Expose the same two station counts visually or in the question."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

from build_adjacent_v41 import COLORS, SIZE, PLOT, PLAN as PRIOR, inverse, y_at
from history_v41 import inventory
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

LAST = P/"results/2026-12-21/adjacent-v41/data"
PINS = {"history_v41.py":"af463fb226a2144a56bbd9b83757ec4b0eb736f3aa9e69f09e3b1e9c2720b5e6",
        "build_adjacent_v41.py":"736af61388c0e2bc2eb5d9daed9895bdf3a0741168313f0b245c84d77e847370",
        "build_release_data.py":"3662c4d4ff8eddc6d62f5dc65e2c2f178abd849ade4968fc42c9364e2fa611f8",
        "adjacent-plan-v41.json":"b6b677c1ed008914887389eb82826f509dda5477d937bdd16de32ed5cb4bb087",
        "results/2026-12-21/adjacent-v41/data/audit.json":"2d0b405622f414f81df0d19f3cb0df33358de9cc98a21a9cae9b0ae19953b0b8"}
STATIONS = """碧潭 岭南 珠岩 瑞雪 凤林
桂园 文津 兰桥 云泽 碧湖
晨曦 秋水 柳庭 景阳 月台
长汀 石溪 西桥 冬青 南溪
长虹 康平 玉湖 东林 清泉
湖畔 东港 竹山 龙山 松岩
金桂 明德 新桥 长河 惠泉
清溪 民安 星河 红梅 东明
溪桥 南湾 湖光 福田 西山
新城 水月 春华 桥南 铁山
江湾 五湖 翠湖 青松 玉峰
云海 桃林 竹园 晴空 溪山
紫竹 锦绣 林泉 梧阳 金桥
桃溪 柳湾 平湖 菱湖 泉林
云溪 东海 龙桥 凤溪 松涛
川南 芳邻 滨江 南园 松林"""
NARROW = (1,2,5,8,9,10,11,14)
SEED = 421221


def inputs():
    check(all(sha(P/k) == v for k,v in PINS.items()), "v41 dependency drift")
    visible, targets, labels, series, images, history = inventory()
    prior = load(LAST/"audit.json")
    check(prior["history"] == history and sha(LAST/"manifest.jsonl") == prior["manifest"], "history changed")
    pairs = set()
    for q in read(LAST/"manifest.jsonl"):
        pairs.update(combinations(sorted(q["values"], reverse=True), 2))
        labels.update(q["labels"])
        images.add(q["image_sha256"])
        series.add(tuple(q["values"]))
    return visible | pairs, targets | pairs, labels, series, images, history, pairs


def choose(step, gap, visible, targets):
    pool = [(v+gap,v) for v in range(step,7*step-gap+1) if (v+gap,v) not in targets]
    check(pool,"no eligible pair")
    key = lambda p:(p in visible, abs(sum(p)-8*step),p)
    return min(pool,key=key), len(pool), len(set(pool)-visible)


def design(visible,targets,labels,series):
    names = [s+"站" for s in STATIONS.split()]
    check(len(set(names))==80 and not set(names)&labels, "station reused")
    rng = Random(SEED)
    plan = []
    for gap in range(1,17):
        step = 10 if gap in NARROW else 20
        pair,n,strict = choose(step,gap,visible,targets)
        plan.append(dict(gap=gap,step=step,pair=list(pair),eligible=n,strict=strict))
    reserved = {tuple(r["pair"]) for r in plan}
    out = []
    slots = {}
    for spec in plan:
        gap,step = spec["gap"],spec["step"]
        hi,lo = spec["pair"]
        band = "small" if gap <= 8 else "large"
        i = slots.get((step,band),0)
        slots[step,band] = i+1
        start = (i + (step==20) + (band=="large")) % 4
        high,low = (start,start+1) if i<2 else (start+1,start)
        # Limit the slope next to the annotated points so text cannot mask the curve.
        pool = [v for v in range(step//2,8*step-step//2+1)
                if lo-2*step<=v<=hi+step and (v<=lo-3 or v>=hi+3)]
        rng.shuffle(pool)
        for triple in combinations(pool,3):
            values = list(triple)
            values[start:start] = [hi,lo] if high==start else [lo,hi]
            together = set(combinations(sorted(values,reverse=True),2))
            if together & reserved == {(hi,lo)} and tuple(values) not in series:
                break
        else:
            raise ValueError("no unused series")
        check(all(inverse(step)[y_at(v,step)]==v for v in values), "pixel inverse")
        group = names[(gap-1)*5:gap*5]
        a,b = group[high],group[low]
        key = f"evidence-v42-{gap:02d}"
        for variant in ("plain","marked","typed"):
            img = key+("-marked" if variant=="marked" else "-plain")
            common = dict(scene=gap,band=band,gap=gap,variant=variant,split="diagnostic",
                          source_group=f"evidence-route-{gap:02d}",labels=group,title="沿线各站上车人数",
                          unit="人",answer_type="integer",value_labels=variant=="marked",top_tick=8*step,
                          tick_step=step,chart_type="bar" if i%2==0 else "line",template_family=f"v42-{step}-axis",
                          color=COLORS[int(i in (1,2))],values=values,pair_id=key,pair_kind="evidence_change",
                          image_id=img,image_path=f"images/{img}.png",operands=[hi,lo],operand_labels=[a,b],
                          indices=[high,low])
            prefix = f"已知{a}有{hi}人上车，{b}有{lo}人上车。" if variant=="typed" else ""
            for role,index in (("high",high),("low",low)):
                out.append(dict(common,case_id=f"{key}-{variant}-{role}",role=role,task="read",
                                read_label=group[index],point=index,expected=values[index],
                                question=prefix+f"读图回答，{group[index]}有多少人上车？"))
            out.append(dict(common,case_id=f"{key}-{variant}-diff",role="diff",task="difference",
                            expected=gap,question=prefix+f"读图计算，{a}比{b}多多少人上车？"))
    check(len({tuple(q["values"]) for q in out})==16 and len(set(slots.values()))==1, "design imbalance")
    return out,plan


def materialize(folder,rows,font):
    import PIL
    from PIL import Image, ImageChops, ImageDraw, ImageColor
    from build_release_data import Source,Layout,render,get_font,TEXT
    check(load(PRIOR)["render"]==dict(font=sha(font),pillow=PIL.__version__),"font or renderer drift")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    measured = []
    for q in rows[::9]:
        step = q["tick_step"]
        src = Source(q["source_group"],q["title"],q["unit"],tuple(q["labels"]))
        layout = Layout(q["template_family"],SIZE,PLOT,step,8*step,False,step==20,"#F9FBFF")
        path = folder/q["image_path"]
        render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
        with Image.open(path) as base:
            canvas = base.copy()
            draw = ImageDraw.Draw(canvas)
            face = get_font(font,17)
            for idx in q["indices"]:
                v = q["values"][idx]
                x = PLOT[0]+round((idx+0.5)*(PLOT[2]-PLOT[0])/5)
                y = y_at(v,step)
                pos = x,y-22
                box = draw.textbbox(pos,str(v),font=face,stroke_width=2,anchor="mm")
                check(PLOT[0]<box[0]<box[2]<PLOT[2] and PLOT[1]<box[1]<box[3]<y-7,"mark clipped")
                check(ImageColor.getrgb(q["color"]) not in base.crop(box).get_flattened_data(),"mark masks chart")
                draw.text(pos,str(v),font=face,fill=TEXT,stroke_width=2,stroke_fill=layout.background,anchor="mm")
                change = ImageChops.difference(base.crop(box),canvas.crop(box)).getbbox()
                check(change is not None,"empty mark")
                measured.append(dict(scene=q["scene"],point=idx,value=v,box=list(box),clearance=y-box[3]))
            canvas.save(folder/rows[(q["scene"]-1)*9+3]["image_path"],format="PNG")
    return measured


def build(root,font=None):
    visible,targets,labels,series,images,history,pairs = inputs()
    data,plan = design(visible,targets,labels,series)
    folder = root/"data"
    if font:
        check(not folder.exists(),"output exists")
        marks = materialize(folder,data,font)
        check(marks==materialize(root/"rebuild",data,font),"render drift")
        hashes = {q["image_path"]:sha(folder/q["image_path"]) for q in data[::3]}
        check(all(sha(root/"rebuild"/k)==v for k,v in hashes.items()),"rebuild mismatch")
    else:
        marks = load(folder/"audit.json")["marks"]
        hashes = {q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in hashes.items()),"changed image")
    check(len(hashes)==len(set(hashes.values()))==32 and not images & set(hashes.values())
          and all(re.fullmatch("[a-f0-9]{64}",v) for v in hashes.values()), "image coverage")
    check(len(marks)==32 and min(m["clearance"] for m in marks)>7,"mark audit")
    payload = lines([dict(q,image_sha256=hashes[q["image_path"]]) for q in data])
    used = {tuple(q["operands"]) for q in data}
    check(len(used)==16 and not used & targets,"reused target")
    report = dict(scope="Diagnostic only, no selection or release.",seed=SEED,inputs=PINS,program=sha(Path(__file__)),
                  manifest=sha256(payload).hexdigest(),scenes=16,images=32,questions=len(data),new_labels=80,
                  history=history,v41_visible_pairs=len(pairs),v41_overlap=sorted(used & pairs),marks=marks,
                  image_overlap=0,series_overlap=0,label_value_overlap=0,earlier_visible=sorted(used & visible),
                  earlier_targets=sorted(used & targets),allocation=plan)
    archive(folder,{"manifest.jsonl":payload,"audit.json":encode(report)},font is None)
    print(report["manifest"],report["earlier_visible"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    build(args.root,args.font)
