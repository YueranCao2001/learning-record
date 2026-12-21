"""Transfer, exact replay and historical vetoes for the frozen v43 gap adapter.

Keep all 16 source strata and all 192 v40 questions, replacing the category
names and data. Every queried numeric pair is absent even as a distractor
pair in any earlier chart. Passing this panel never authorizes publication.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

import history_v41
import transfer_vision_v40 as v40
from transfer_vision_v40 import (
    MANIFEST, P, SIZE, SCENES, SEED, XS, TIGHT, archive, authorize, check, choose,
    cooccurrences, encode, gap, lines, load, options, place_unit, rank_order, read,
    regression, relation, reload_check, render_panel, run_panel, sha, tick_audit, translated,
    unique, y_at,
)

ARM = "gap"
PLAN = P/"gap-plan-v43.json"
DAY = P/"results/2026-12-21"
V40 = P/"results/2026-12-18/vision-v40"
V41 = DAY/"adjacent-v41"
V42 = DAY/"evidence-v42"
TEMPLATES = V40/"transfer/data"/MANIFEST
INTERVALS = (22,23)
PINS = {
    TEMPLATES: "8e637590008bb442c44cef0bcebf54bcf93d6803a84a01845d54a18f46c8c439",
    TEMPLATES.parent/"audit.json": "17a3c71ba63a973bca3857608609ddc1f1f5c7a9761712fa26c0a99069f756a8",
    V40/"scores/dev.json": "8e298092092a502add1dd062cf2bf24db35b67206d2753cf170e4a820e248f13",
    V40/"scores/transfer.json": "a8c4bbe480b72a7c47796e07b6c8b1eefed05611c788deba53be1de0047ca358",
    V41/"data/manifest.jsonl": "5737f6e5eb044c3701772e75f2131cf2608d81465858b6968c4511ce7080ef8d",
    V41/"data/audit.json": "2d0b405622f414f81df0d19f3cb0df33358de9cc98a21a9cae9b0ae19953b0b8",
    V42/"data/manifest.jsonl": "35d4e81b2d44661a374c1a006b0184431f24c8b9ec8fb559dabc0d28cab3fc78",
    V42/"data/audit.json": "d39759fae10757abf12c851e9c9b05794e3a3c92f9a8fb121a74821f053bf1a2",
    P/"history_v41.py": "af463fb226a2144a56bbd9b83757ec4b0eb736f3aa9e69f09e3b1e9c2720b5e6",
    P/"transfer_vision_v40.py": "5a606e5f3f39dc9394e28e3f1cf3b3f92220fe654262a321694e3eafd8eeddfc",
    P/"transfer_splice_v37.py": "f0834f4839d241fd836a2893866963a306e752827c94d93d2fc25506a06f2bde",
    P/"transfer_layout_v19.py": "ee53062b224f4d04671b4141122787331803172a996398252a5312685615f928",
    P/"score_stop_v7.py": "e4ae48fc0d65e91455a329293be310bda8c7c0292da99d04509c06c964a3f003",
    P/"score_follow_v4.py": "72f890531f6fcd29888288dd6f1c2c9a62fc802ce5950b998b1f2849f984d41a",
    P/"audit_triad_v23.py": "0fbf1850eaa947c7060f6804102982eeff28080b1860a04211639dce92eab66f",
}
TITLES = (
    "背包门店到货量", "寄出的面料样本", "各码头候船人数", "各场派送的点心",
    "山水画装裱量", "各款手提包销量", "分时段寄件量", "各渡口的乘船人数",
    "各款旅行包库存", "海报订购量", "每日快递件数", "各场备餐盒数",
    "布料样品领取量", "明信片补货量", "各车次的托运行李", "每轮试吃盒数",
)
NEW_LABELS = (
    "琴包 帆船包 邮差包 保龄包 攀岩包",
    "绉纱 苎麻 哔叽 香云纱 绢丝",
    "曲湾埠 榕川埠 秋港埠 林江埠 鱼桥埠",
    "春季场 初夏场 盛夏场 金秋场 冬季场",
    "浮云图 松涛图 繁星图 流水图 群峰图",
    "晚宴包 藤编包 数码包 羽球包 公事包",
    "晨间档 上午档 正午档 午后档 黄昏档",
    "星海渡 水云渡 紫阳渡 郁林渡 镜湖渡",
    "鼓包 女士包 滑雪包 皮革包 水壶包",
    "飞鸟图 鹤影图 野鸭图 白鹭图 晨光图",
    "周一班 周二班 周三班 周四班 周五班",
    "一月场 三月场 五月场 七月场 九月场",
    "软缎 丝绒 锦纶 绒面 绸布",
    "薄雾图 沧海图 春溪图 晚照图 江村图",
    "头班车 二班车 三班车 四班车 末班车",
    "早餐场 早茶场 午餐场 茶歇场 晚餐场",
)


def require_candidate(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), ARM)
    from score_gap_v43 import development
    dev = development(root, True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes()
          and dev["plan"]==sha(PLAN), "replayed development differs")
    plan = load(PLAN)
    history = load(V40/"scores/dev.json")["adapters"]
    check(plan["candidate"]==ARM and dev["adapters"]["parent"]==plan["parent"]==history["parent"],
          "wrong parent or candidate")
    check(all(adapter["adapter_model.safetensors"]!=h["adapter_model.safetensors"] for h in history.values()),
          "reused adapter")
    check(plan["manifest"]==sha(root/"data/manifest.jsonl"),"training data changed")
    return adapter


def inputs(root):
    adapter = require_candidate(root)
    check(all(sha(f)==pin for f,pin in PINS.items()),"prior source changed")
    veto = v40.score(V40,load(TEMPLATES.parent/"audit.json"),True)
    check(veto["may_check_reload"] is False and veto["transfer_checks"]["axis"] is False,
          "v40 veto missing")
    visible, _, labels, series, images, history = history_v41.inventory()
    check(history==load(V41/"data/audit.json")["history"], "archived inventory changed")
    source = {}
    for key,folder in (("v41",V41),("v42",V42),("v43",root)):
        path = folder/"data/manifest.jsonl"
        rows = read(path)
        check(rows and all(len(r["values"])==5 and r["image_sha256"] for r in rows), "missing chart values")
        if key=="v42":
            check(len(rows)==144 and len({r["scene"] for r in rows})==16 and
                  load(folder/"data/audit.json")["manifest"]==sha(path), "v42 evidence coverage")
        visible.update(cooccurrences(rows))
        series.update(tuple(r["values"]) for r in rows)
        images.update(r["image_sha256"] for r in rows)
        for r in rows:
            labels.update(r.get("labels",[]))
            labels.update(r.get("operand_labels",[]))
            if r.get("read_label"):
                labels.add(r["read_label"])
        source[key]=sha(path)
    names = {name for group in NEW_LABELS for name in group.split()}
    check(len(names)==80 and not names & labels, "prior category exposed")
    sources = dict(candidate=ARM, adapter=adapter, plan=sha(PLAN), development=sha(root/"scores/dev.json"),
                   script=sha(Path(__file__)), inventory=history["sources_sha256"], manifests=source,
                   pins={f.relative_to(P).as_posix():pin for f,pin in PINS.items()},
                   scorer=sha(P/"score_gap_v43.py"), visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,sources


def pool_audit(refs, n, blocked):
    """A necessary condition before pixel and distractor checks at the old scales."""
    tight = [r for r in refs if r["scene"] in TIGHT]
    check(tuple(r["scene"] for r in tight)==TIGHT and all(r["tick_step"]==10 for r in tight), "tight strata")
    candidates = [options(r,n,blocked,set()) for r in tight]
    edges = {edge for pool in candidates for _,_,pairs in pool for edge in pairs}
    return dict(intervals=n,scenes=list(TIGHT),counts=list(map(len,candidates)),
                distinct_pairs=len(edges),required=3*len(TIGHT))


def allocate(refs,blocked,seen):
    trials = []
    for n in range(10,22):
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
        groups[f"v43-{ref['scene']:02d}"] = dict(original[ref["source_group"]],labels=labels,
                title=TITLES[ref["scene"]-1],title_boxes={"lm":[-1,-20,355,20],"mm":[-180,-20,180,20]},
                label_boxes=[[-35,-13,35,14] for _ in labels])
    return groups


def substitute(ref, values, n, groups):
    step = ref["tick_step"]
    scene = ref["scene"]
    source = f"v43-{scene:02d}"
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
        q[field] = ref[field].replace("triangle-v40-", "triangle-v43-")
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


def verify_font(font,groups):
    from build_release_data import get_font
    check(sha256(encode(v40.font_geometry(font))).hexdigest()==v40.FONT_METRICS,"font or source metrics changed")
    face = get_font(font,21)
    for group in groups.values():
        for anchor,box in group["title_boxes"].items():
            x,y,r,d = get_font(font,32).getbbox(group["title"],anchor=anchor)
            check(box[0]<=x<r<=box[2] and box[1]<=y<d<=box[3],"title overflow")
        for name,box in zip(group["labels"],group["label_boxes"],strict=True):
            x,y,r,d = face.getbbox(name,anchor="mm")
            check(box[0]<=x<r<=box[2] and box[1]<=y<d<=box[3], "category overflow")


def geometry(rows,groups):
    n = rows[0]["top_tick"]//rows[0]["tick_step"]
    bounds = v40.plot(n)
    bottom = bounds[3]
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
        unit = place_unit(translated(src["unit_box"],96,88),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if step==20 else "mm"],96 if step==20 else 376,45)
        labels = [translated(box,x,min(bottom+27,465)) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(step)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=SIZE[0] and 0<=y<d<=SIZE[1] for x,y,r,d in text),"text outside canvas")
        margin = min(gap(box,[95,113,706,bottom+8]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(SIZE),before=list(v40.plot(21)),plot=list(bounds),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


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
    result = dict(scope="Transfer veto for the frozen gap adapter only. No selection or release.",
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
