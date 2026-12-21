"""v51 transfer, generated only for the single development winner.

Reproduce v50 transfer veto and exclude every old co-occurrence,
including v49 through v51 training distractors. The smallest feasible grid now
is chosen in ascending order. Keep the canvas, tick spacing, lower margin,
point positions in x, prompt strata and the original three vetoes.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import re

import transfer_contrast_v48 as v48
import transfer_mid_v50 as v50
import transfer_vision_v40 as v40
from transfer_vision_v40 import (
    MANIFEST, P, SIZE, SCENES, SEED, XS, archive, authorize, check, cooccurrences, encode,
    gap, lines, load, options, place_unit, rank_order, read, regression, relation,
    reload_check, run_panel, sha, translated,
)

ARM = "recall"
PLAN = P/"recall-plan-v51.json"
DAY, V48, V49 = v50.DAY, v50.V48, v50.V49
V50 = DAY/"mid-v50"
STOPS = {"s128":128, "s064":64, "s032":32, "s016":16}
TEMPLATES = v50.TEMPLATES
INTERVALS = (24,25)
PINS = {
    **v50.PINS,
    P/"transfer_mid_v50.py": "55631f7e24427dbb38a3aec133e606ffca6e792f3859b6c8a7bf9d3ab6150dbc",
    P/"mid-plan-v50.json": "815d1db772d4f7b1b293bdbb2e52e4ba43adeb0b0289a5d93f41cf788dd5310f",
    P/"score_mid_v50.py": "c93520436da65d25ebdb7b86a45e80d5e274a8b89bba017a8caba0eb96f75efc",
    P/"build_mid_v50.py": "73f0da5422b205bdad76c7b9be384d4acd4d68999ca57c8f9d0e208d07c6766b",
    V50/"data/manifest.jsonl": "114dd940e1fbc84cdca09580b556f86b8fc94eca4d5baaf6a67d58ff2dccdb3b",
    V50/"data/audit.json": "d9a5df2df599e85c4489bc719b213b3c59b41ae99f45e210fe208be06741cdfa",
    V50/"scores/checkpoints.json": "e39023a5bfee8e38130bb80d8114633632d524e2c7e5703e8f21a70e59bc3d27",
    V50/"scores/dev.json": "013dde0632d2f7ed9f7712d5bab7271537af7ad7f081de86030b40a269edac5d",
    V50/"scores/triad.json": "adc9d6405f1ca8e1d7da0a767c7a33deaa0bb1a436ce8cfa9b0dd9594e738058",
    V50/"scores/transfer.json": "c0e3c610b9297cd97afd69cc7291b6dd81e747e5e90bd4c1fc04eb0fdbe0a2bd",
    V50/"transfer/data/combined.jsonl": "6eebcbde7f515274588f6bea2a29ed984b26e4ef7c32ee0398ec03a2a20c54df",
    V50/"transfer/data/audit.json": "88c76421be76c306ef999af72504a39880be4958abd4258c10bd26e110e01b53",
    V50/"train/s264/train-receipt.json": "d13e6d9abd26cab7a2e41278202e96365bd7874c686b92b753a7d9e98e55017b",
    V50/"train/s198/train-receipt.json": "930328c6f3778f80a75cf12ab714fac779e1f15abf11d6980032d71ddab428f5",
    V50/"train/s132/train-receipt.json": "183d32da930a8793de2bfe3b9a52dce158ae8553fea71ad9bfb552661b332f37",
    V50/"train/s066/train-receipt.json": "acdca34b4b9b0774d3382fc43607a40dcf76a31dce17b5a4026d43648ba8e970",
    V50/"train/mid/train-receipt.json": "183d32da930a8793de2bfe3b9a52dce158ae8553fea71ad9bfb552661b332f37",
}

TITLES = (
    "各款挎包入库量", "各类菜单印刷量", "各站乘车人数", "每场月饼销量",
    "各款邮票销售量", "各款皮球出货量", "各批秋装寄送量", "各站排队人数",
    "各款水壶库存量", "各类年画印制量", "各期展品到货量", "每场饼干销量",
    "各类传单发放量", "每班车票售出量", "各批饰品采购量", "各月香皂订购量",
)
NEW_LABELS = (
    "云朵包 流苏包 链条包 贝壳包 水桶包",
    "早餐单 午餐单 晚餐单 茶点单 酒水单",
    "青竹站 莺歌站 灵岩站 金水站 晓港站",
    "望月场 赏桂场 观灯场 迎秋场 听琴场",
    "古城票 森林票 星球票 花卉票 山川票",
    "沙滩球 训练球 发光球 彩虹球 软皮球",
    "金桂批 红枫批 银杏批 松果批 芦花批",
    "嘉禾站 丹桂站 蓝湖站 松崖站 桔园站",
    "搪瓷壶 滤茶壶 旅行壶 童趣壶 冷泡壶",
    "瑞兽图 锦鲤图 松鹤图 如意图 福娃图",
    "首展期 续展期 加展期 巡展期 闭展期",
    "露营场 骑行场 登山场 野餐场 听雨场",
    "商场版 车站版 校园版 社区版 广场版",
    "卯时班 辰时班 巳时班 午时班 未时班",
    "云纹批 花纹批 星纹批 水纹批 环纹批",
    "春季月 夏初月 盛夏月 秋初月 冬初月",
)


def previous_veto(reference, initial):
    """Replay the original s132 development win and the annotated transfer veto."""
    check(all(sha(path)==pin for path,pin in PINS.items()), "prior source changed")
    forbidden = ("repeat","regression","independent","scores/reload.json","scores/regression.json",
                 "scores/v3.json","scores/v4.json","scores/v5.json")
    check(not any((V50/k).exists() for k in forbidden) and not (DAY/"fresh-v50").exists(),
          "v50 advanced beyond the transfer veto")
    dev = load(V50/"scores/dev.json")
    check(authorize(dev,"mid")==initial and dev["adapters"]["parent"]==reference
          and dev["checkpoint"]=="s132", "v50 checkpoint changed")
    score = v50.score(V50,v50.panel(V50),True)
    check(score["candidate"]=="mid" and score["adapter"]==initial and score["may_check_reload"] is False
          and score["transfer_checks"]==dict(axis=True,labels=False,probes=True)
          and score["metrics"]["labels"]["formatted"]["correct"]==dict(base=13,mid=8),
          "v50 annotated veto missing")
    return dict(stage="transfer",development=sha(V50/"scores/dev.json"),transfer=sha(V50/"scores/transfer.json"))


def require_candidate(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from score_recall_v51 import development
    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes()
          and dev["plan"]==sha(PLAN), "replayed development differs")
    plan = load(PLAN)
    check(plan["candidate"]==ARM and plan["arms"]==list(STOPS) and plan["stops"]==STOPS
          and dev["checkpoint"] in STOPS, "unregistered checkpoint or order")
    check(plan["parent"]==dev["adapters"]["parent"], "wrong reference")
    previous_veto(plan["parent"],plan["initial"])
    history = load(v48.V40/"scores/dev.json")["adapters"]
    previous = [load(folder/"train"/arm/"train-receipt.json")["artifact_sha256"]
                for folder,path in ((v48.V43,P/"gap-plan-v43.json"),(v48.V44,P/"dense-plan-v44.json"),
                                    (v48.V45,P/"project-plan-v45.json"),(v48.V47,v48.ANCHOR_PLAN),
                                    (V48,v48.PLAN),(V49,v50.PAIRS_PLAN),(V50,v50.PLAN))
                for arm in load(path)["arms"]]
    check(all(adapter["adapter_model.safetensors"]!=h["adapter_model.safetensors"]
              for h in [*history.values(),*previous,plan["initial"]]), "reused adapter")
    check(plan["manifest"]==sha(root/"data/manifest.jsonl") and
          plan["audit"]==sha(root/"data/audit.json"), "training pool changed")
    return adapter


def verify_rehearsal(rows):
    """Same images. Each new pair must differ from the old question on that image."""
    pool = {q["image_sha256"]:q for q in read(V49/"data/manifest.jsonl")
            if q["task"]=="difference" and q["value_labels"]}
    check(len(pool)==64 and len(rows)==len({q["case_id"] for q in rows})==128, "rehearsal size")
    for part in (rows[:64],rows[64:]):
        check({r["image_sha256"] for r in part}==pool.keys(), "missing labelled image")
    check(all(pool[q["image_sha256"]]==q for q in rows[:64]), "modified original question")
    fields = {"case_id","indices","operands","operand_labels","question","expected"}
    for q in rows[64:]:
        original = pool[q["image_sha256"]]
        i,j = q["indices"]
        check(q.keys()==original.keys() and all(q[k]==original[k] for k in q.keys()-fields)
              and i in range(5) and j in range(5) and q["indices"]!=original["indices"]
              and q["question"]!=original["question"]
              and q["operand_labels"]==[q["labels"][k] for k in (i,j)]
              and all(q["question"].count(k)==1 for k in q["operand_labels"])
              and q["operands"]==[q["values"][k] for k in (i,j)]
              and q["expected"]==q["values"][i]-q["values"][j]>0, "changed image or invalid new question")


def inventory(root):
    """The 128 questions use existing v49 images. Only v50 transfer added more charts."""
    visible,series,images,labels,history,source = v50.inventory(V50)
    path = V50/"transfer/data"/MANIFEST
    check(sha(path)==PINS[path], "changed v50 transfer panel")
    rows = read(path)
    names = {x for r in rows for x in r["labels"]}
    hashes = {r["image_sha256"] for r in rows}
    sequences = {tuple(r["values"]) for r in rows}
    pairs = {tuple(r["operands"]) for r in rows if r["task"]=="difference"}
    observed = cooccurrences(rows)
    check(len(rows)==len({r["case_id"] for r in rows})==192 and len(names)==80
          and len(hashes)==32 and len(sequences)==16 and len(pairs)==48
          and pairs<=observed and not images & hashes and not labels & names and not series & sequences
          and not pairs & visible, "incomplete or repeated v50 transfer inventory")
    visible.update(observed)
    series.update(sequences)
    images.update(hashes)
    labels.update(names)
    source["v50_transfer"] = sha(path)
    path = root/"data/manifest.jsonl"
    check(sha(path)==load(PLAN)["manifest"], "changed v51 training manifest")
    verify_rehearsal(read(path))
    source["v51"] = sha(path)
    return visible,series,images,labels,history,source


def inputs(root):
    adapter = require_candidate(root)
    visible,series,images,labels,history,source = inventory(root)
    names = {name for group in NEW_LABELS for name in group.split()}
    check(len(names)==80 and not names & labels, "prior category exposed")
    sources = dict(candidate=ARM, adapter=adapter, plan=sha(PLAN), development=sha(root/"scores/dev.json"),
                   script=sha(Path(__file__)), inventory=history["sources_sha256"], manifests=source,
                   pins={f.relative_to(P).as_posix():pin for f,pin in PINS.items()},
                   scorer=sha(P/"score_recall_v51.py"), visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,sources


pool_audit = v48.pool_audit
verify_font = v48.verify_font


def plot(intervals):
    check(intervals in INTERVALS, "unsupported scale")
    return 96,442-14*intervals,704,442


def y_at(value,top,intervals):
    _,first,_,bottom = plot(intervals)
    return bottom-round(value*((bottom-first)/top))


@lru_cache(maxsize=6)
def unique(step,intervals):
    check(step in (10,20), "unknown step")
    top = step*intervals
    ys = {v:y_at(v,top,intervals) for v in range(1,top)}
    counts = Counter(ys.values())
    return frozenset(v for v,y in ys.items() if counts[y]==1)


def complete(ref, intervals, triple, seen):
    """Same v24 distractor ordering, excluding positions with nonunique inverse heights."""
    indices = SCENES[ref["scene"]-1][1]
    outside = [i for i in rank_order(ref) if i not in indices]
    check([ref["values"][i] for i in indices] == list(ref["triplet"]), "target positions")
    top = intervals*ref["tick_step"]
    eligible = unique(ref["tick_step"],intervals)
    rng = Random(SEED+ref["scene"])
    domains = []
    for i in outside:
        old = ref["values"][i]
        domain = range(2,triple[2]-2) if old<ref["triplet"][2] else range(triple[0]+3,top-1)
        pool = [v for v in domain if v!=old]
        rng.shuffle(pool)
        domains.append([v for v in pool if v in eligible])
    for a,b in product(*domains):
        if b-a<3:
            continue
        values = [0]*5
        for i,v in zip([*indices,*outside],(*triple,a,b),strict=True):
            values[i] = v
        if tuple(values) not in seen:
            return values
    return None


def choose(refs, intervals, pools, seen, taken=frozenset()):
    if not refs:
        return {}
    first,*rest = refs
    k = first["scene"]
    for _,triple,pairs in pools[k]:
        if taken & pairs:
            continue
        values = complete(first,intervals,triple,seen)
        if values is None:
            continue
        solution = choose(rest,intervals,pools,seen|{tuple(values)},taken|pairs)
        if solution is not None:
            return {k:values,**solution}
    return None


def tick_audit(step,intervals):
    check(step in (10,20),"unknown tick step")
    ys = [y_at(i*step,step*intervals,intervals) for i in range(intervals+1)]
    boxes = [[84-10*len(str(i*step)),y-6,84,y+7] for i,y in enumerate(ys)]
    spacing = min(a-b for a,b in zip(ys,ys[1:]))
    clearance = min(a[1]-b[3] for a,b in zip(boxes,boxes[1:]))
    check(spacing==14 and clearance>0,"tick clearance")
    return dict(boxes=boxes,clearance=clearance,min_spacing=spacing)


def allocate(refs,blocked,seen):
    trials = []
    for n in range(10,24):
        entry = pool_audit(refs,n,blocked)
        check(entry["distinct_pairs"]<entry["required"], "old scale not ruled out")
        trials.append(dict(entry,assigned=False))
    for n in INTERVALS:
        pools = {}
        for ref in refs:
            domain = unique(ref["tick_step"],n)
            pools[ref["scene"]] = [option for option in options(ref,n,blocked,set())
                                   if set(option[1])<=domain]
        order = sorted(refs,key=lambda r:len(pools[r["scene"]]))
        entry = pool_audit(refs,n,blocked)
        assignment = choose(order,n,pools,seen)
        trials.append(dict(entry,legal_triples=[len(pool) for pool in pools.values()],assigned=assignment is not None))
        if assignment is not None:
            return n,assignment,trials
    raise ValueError("no legal transfer on the registered canvas")


def sources():
    original = load(TEMPLATES.parent/"audit.json")["geometry"]["metrics"]
    groups = {}
    for ref,text in zip(read(TEMPLATES)[::12],NEW_LABELS,strict=True):
        labels = text.split()
        check(len(labels)==5 and all(1<=len(s)<=3 for s in labels),"new label coverage")
        # Use a conservative glyph box. The pinned renderer verifies actual ink against it.
        groups[f"v51-{ref['scene']:02d}"] = dict(original[ref["source_group"]],labels=labels,
                title=TITLES[ref["scene"]-1],title_boxes={"lm":[-1,-20,355,20],"mm":[-180,-20,180,20]},
                label_boxes=[[-35,-13,35,14] for _ in labels])
    return groups


def substitute(ref, values, n, groups):
    step = ref["tick_step"]
    scene = ref["scene"]
    source = f"v51-{scene:02d}"
    labels = groups[source]["labels"]
    ranks = SCENES[scene-1][1]
    triplet = [values[k] for k in ranks]
    q = dict(ref, values=values, triplet=triplet, top_tick=n*step, source_group=source, labels=labels,
             title=groups[source]["title"])
    q.pop("image_sha256")
    check(rank_order(q)==rank_order(ref) and len(set(values))==5 and n in INTERVALS
          and all(a!=b for a,b in zip(values,ref["values"],strict=True))
          and set(values)<=unique(step,n) and all(x%step for x in triplet), "changed rank, axis or point")
    for field in ("case_id","image_id","pair_id","image_path"):
        q[field] = ref[field].replace("triangle-v40-", "triangle-v51-")
        check(q[field]!=ref[field], "wrong template id")
    if q["task"]=="difference":
        hi,lo = q["operands"] = [values[k] for k in q["indices"]]
        names = q["operand_labels"] = [labels[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi>lo and relation(hi-lo,step)==relation(ref["expected"],step), "gap stratum changed")
        previous = ref["operand_labels"]
    else:
        check(q["task"]=="read" and q["role"] in ("h","m","l"),"unexpected read")
        k = ranks["hml".index(q["role"])]
        q["read_label"],q["expected"] = labels[k],values[k]
        names, previous = [labels[k]], [ref["read_label"]]
    for old,new in zip(previous,names,strict=True):
        check(q["question"].count("「"+old+"」")==1,"template name mismatch")
        q["question"] = q["question"].replace("「"+old+"」","「"+new+"」")
    return q


def design(blocked,seen):
    templates = read(TEMPLATES)
    n,series,attempts = allocate(templates[::12],blocked,seen)
    groups = sources()
    rows = [substitute(r,series[r["scene"]],n,groups) for r in templates]
    check(len(rows)==len({q["case_id"] for q in rows})==192 and len({q["image_path"] for q in rows})==32,
          "question coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows)==
          {(task,flag):48 for task in ("difference","read") for flag in (False,True)},"strata")
    sequences = {tuple(q["values"]) for q in rows}
    check(len(sequences)==16 and not sequences & seen,"series overlap")
    pairs = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    check(sum(q["task"]=="difference" and q["expected"]<q["tick_step"] for q in rows)==76, "short-gap count")
    check(len(pairs)==48 and not pairs & blocked, "historical target overlap")
    changes = [dict(scene=q["scene"],role=q["role"],before=r["expected"],after=q["expected"])
               for q,r in zip(rows,templates,strict=True) if q["task"]=="difference"
               and not q["value_labels"] and q["expected"]!=r["expected"]]
    visible = cooccurrences(rows)
    return rows,dict(seed=SEED,intervals=n,attempts=attempts,changed_gaps=changes,changed_ranks=[],
                     new_category_names=80,blocked_pairs=len(blocked),new_series=len(sequences),new_pairs=len(pairs),
                     unique_inverse_points=80,visible_pairs=len(visible),incidental_overlap=len(visible & blocked),
                     known_target_overlap=0,overlap_scope="All prior co-occurrences disallowed as targets. "
                     "Incidental overlap counts visible pairs including distractors.")


def geometry(rows,groups):
    n = rows[0]["top_tick"]//rows[0]["tick_step"]
    bounds = plot(n)
    bottom = bounds[3]
    title_y, unit_y = max(21,bounds[1]-75), bounds[1]-32
    ticks = {str(s):tick_audit(s,n) for s in (10,20)}
    charts,shifted = {},[]
    for a,b in zip(rows[::12],rows[6::12],strict=True):
        fixed = ("scene","color","tick_step","top_tick","chart_type","source_group","unit","values")
        check(a["value_labels"] is False and b["value_labels"] is True and all(a[k]==b[k] for k in fixed),
              "different paired views")
        step,top = a["tick_step"],a["top_tick"]
        src = groups[a["source_group"]]
        check(top==n*step and src["kind"]==a["chart_type"] and src["unit"]==a["unit"] and
              [src["labels"][i] for i in a["indices"]]==a["operand_labels"],"source mismatch")
        check(set(a["values"])<=unique(step,n), "nonunique integer position")
        points = [[x,y_at(v,top,n)] for x,v in zip(XS,a["values"],strict=True)]
        annotations = []
        for (x,y),v in zip(points,a["values"],strict=True):
            half = 5*len(str(v))+2
            annotations.append([x-half,y-23,x+half,y-6])
        unit = place_unit(translated(src["unit_box"],96,unit_y),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if step==20 else "mm"],96 if step==20 else 376,title_y)
        labels = [translated(box,x,min(bottom+27,465)) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(step)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=SIZE[0] and 0<=y<d<=SIZE[1] for x,y,r,d in text),"text outside canvas")
        margin = min(gap(box,[95,bounds[1]-7,706,bottom+8]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(SIZE),before=list(v50.plot(24)),plot=list(bounds),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


def render_panel(folder,rows,font,geometry):
    """Same source, colours, grid and fonts as v35, with the registered v51 coordinates."""
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    left,top,right,bottom = geometry["plot"]
    intervals = (bottom-top)//14
    title_y, unit_y = max(21,top-75), top-32
    face = {s:get_font(font,s) for s in (17,20,21,32)}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::6]:
        record = geometry["charts"][str(q["scene"])]
        src = geometry["metrics"][q["source_group"]]
        color,s = q["color"],q["tick_step"]
        check(color in palette and size==SIZE,"image drift")
        image = Image.new("RGB",size,bg)
        draw = ImageDraw.Draw(image)
        draw.text((left if s==20 else size[0]//2,title_y),src["title"],font=face[32],fill=TEXT,anchor="lm" if s==20 else "mm")
        draw.text((left,unit_y+record["unit"]["dy"]),"单位："+src["unit"],font=face[20],fill=TEXT,anchor="lm")
        for tick in range(0,q["top_tick"]+1,s):
            y = y_at(tick,q["top_tick"],intervals)
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            draw.text((left-12,y),str(tick),font=face[17],fill=TEXT,anchor="rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,label in zip(XS,src["labels"],strict=True):
            draw.text((x,min(bottom+27,465)),label,font=face[21],fill=TEXT,anchor="mm")
        points = list(map(tuple,record["points"]))
        if q["chart_type"]=="bar":
            for x,y in points:
                draw.rectangle((x-32,y,x+32,bottom-1),fill=color)
        else:
            draw.line(points,fill=color,width=5)
            for x,y in points:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=bg,width=1)
        if q["value_labels"]:
            for (x,y),v in zip(points,q["values"],strict=True):
                draw.text((x,y-15),str(v),font=face[17],fill=TEXT,stroke_width=2,stroke_fill=bg,anchor="mm")
        image.save(folder/q["image_path"],format="PNG")
    return {"font":sha(font),"pillow":PIL.__version__}


def panel(root,font=None):
    blocked,seen,old_images,metadata = inputs(root)
    rows,extra = design(blocked,seen)
    folder = root/"transfer/data"
    expected = load(TEMPLATES.parent/"audit.json")["environment"]
    groups = sources()
    extra["geometry"],extra["ticks"] = geometry(rows,groups)
    if font is not None:
        import PIL
        check(not folder.parent.exists(),"transfer already opened")
        check(expected=={"font":sha(font),"pillow":PIL.__version__},"render settings changed")
        verify_font(font,groups)
        rebuild = root/"transfer/rebuild"
        for dest in (folder,rebuild):
            check(render_panel(dest,rows,font,extra["geometry"])==expected,"render settings drift")
        images = {q["image_path"]:sha(folder/q["image_path"]) for q in rows[::6]}
        check(all(sha(rebuild/k)==v for k,v in images.items()),"render mismatch")
    else:
        images = {q["image_path"]:q["image_sha256"] for q in read(folder/MANIFEST)}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in images.items()),"image drift")
    check(len(images)==len(set(images.values()))==32 and not set(images.values()) & old_images
          and all(re.fullmatch("[0-9a-f]{64}",h) for h in images.values()), "image coverage")
    manifest = lines([dict(q,image_sha256=images[q["image_path"]]) for q in rows])
    result = dict(scope="Transfer veto for the frozen v51 language adapter only. No selection or release.",
                  environment=expected,sources=metadata,manifest=sha256(manifest).hexdigest(),**extra)
    archive(folder,{MANIFEST:manifest,"audit.json":encode(result)},font is None)
    return result


def score(root,frozen,replay):
    from audit_triad_v23 import summarize
    report = run_panel(root,frozen,replay,ARM)
    folder = root/"scores"
    archive(folder,{"triad.json":encode(summarize(read(folder/"transfer.jsonl")))},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--font",type=Path)
    group.add_argument("--score",action="store_true")
    group.add_argument("--reload",action="store_true")
    group.add_argument("--regression",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.font and args.replay:
        cli.error("cannot render in replay mode")
    frozen = panel(args.root,args.font)
    print("Transfer manifest",frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root,frozen,args.replay or not args.score)
        if args.reload or args.regression:
            reload = reload_check(args.root,transfer,args.replay or args.regression)
            if args.regression:
                regression(args.root,reload,args.replay)
