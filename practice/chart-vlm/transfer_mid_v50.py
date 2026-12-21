"""v50 transfer, generated only for the single development winner.

Reproduce v48 and v49 vetoes and exclude every old co-occurrence,
including v49 and v50 training distractors. The smallest feasible grid now
extends one tick upward. Keep the canvas, tick spacing, lower margin,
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
import transfer_vision_v40 as v40
from transfer_vision_v40 import (
    MANIFEST, P, SIZE, SCENES, SEED, XS, archive, authorize, check, cooccurrences, encode,
    gap, lines, load, options, place_unit, rank_order, read, regression, relation,
    reload_check, run_panel, sha, translated,
)

ARM = "mid"
PLAN = P/"mid-plan-v50.json"
PAIRS_PLAN = P/"pairs-plan-v49.json"
DAY = P/"results/2026-12-21"
V48 = DAY/"contrast-v48"
V49 = DAY/"pairs-v49"
STOPS = {"s264":264, "s198":198, "s132":132, "s066":66}
TEMPLATES = v48.TEMPLATES
INTERVALS = (24,)
# One tick above v48. Keep the gap between title, unit and plot unchanged.
TITLE_Y, UNIT_Y = 45-14, 88-14
PINS = {
    **v48.PINS,
    P/"pairs-plan-v49.json": "53df5efe4a611fb2d4d5114a3a1e1312496585fb1c7e5209688f6fc95bfb91f0",
    P/"score_pairs_v49.py": "74c157d3f16847cca79f101713b9470957622f1a00be929b0c0001ad67f70f4f",
    P/"build_pairs_v49.py": "7cd1db93889dcd24f81e4f4590f3f0b4460597b1deeff1ca7b9b4688bbcd5e2b",
    V49/"data/manifest.jsonl": "73f53079b35e2a6bce0ab786b0953a64d7e6cfa2ad237fc1d10a2ddda1df72e1",
    V49/"data/audit.json": "8a636c9516fbb9335931ca58d233d8a2064575ebeb8e410e46b40bbc07750255",
    V49/"scores/dev.json": "84fd6733150d35b5942776d104db74ebb8ad8059ead797e7573b94e0e29dd3fa",
    V49/"scores/checkpoints.json": "ab3c121f18e981f3b4ef6e3308bb0319fb61ea9cac5a6f2510b0a82f13c283ab",
    V49/"train/s512/train-receipt.json": "0221efe46d11affe24e106035967e9b69d6b2e254a41fe4de255fdd4b760c6ff",
    V49/"train/s256/train-receipt.json": "a77fd992cf61646bcbd089c8f73e662eae79ae9a29b51f65a855749b074339b2",
    V49/"train/s128/train-receipt.json": "cbb513071da3ee2535aec5eb26ec7867e61cac7b507515f10126a6e450e0daf3",
    V49/"train/s064/train-receipt.json": "8b1deb056920fca0ff4c6e2b8fb2c609a7f909fd53169629353d5568a1bdcfdf",
    P/"transfer_contrast_v48.py": "7c6013d6790607564baea34feb82f278252545017c2db74f8282b6e254535cd5",
    P/"contrast-plan-v48.json": "3bfd2d66afd5f11cb66cd42e300eb1159e3fe9ed5e0dc02def4e746479277471",
    P/"score_contrast_v48.py": "97b403af7147b5133af4187702cf33ba45e32b088207f153c594d7753b2cba4d",
    P/"vision_v48.py": "68eed70d59e2f35eb219aeed8323f8ce704c48910a732dcf576a751fe8ddf40b",
    V48/"transfer/data/combined.jsonl": "ce87781db4482c5245716d4e4b6a628f296737cff3a6e9e52d9be1e8c273fa78",
    V48/"transfer/data/audit.json": "be3f61a47d9ae4ce967b33e56a09baed9c4fb171df5e276d9f94c51c9a1aae24",
    V48/"train/s016/train-receipt.json": "5deb14d6e76d5f032aaf2a228930be00ad90bd5afb2b6cd16074b74232cfc88e",
    V48/"train/s064/train-receipt.json": "b70872c14b9d6641328420078d879c6ab94e8aeb0ea80b9e35f9f5a7156aabfe",
    V48/"scores/dev.json": "4619b676b5298f8bc65af4786a99bf35f8e9dc48c8d39fb45b010cd4b287518b",
    V48/"scores/checkpoints.json": "e92f03e745edff02087d15346dcc73d810d23be3bae5fb9efbf4880330b1ffc0",
    V48/"scores/transfer.json": "e31398e910ca3594fa62d275086a2f3e125423364e16b1871027e13aa0a6afb0",
    V48/"scores/triad.json": "b29601fd88c8775afee3ddc63f3ee94e253754190ed5cc8f7f53f8d04678a536",
    V48/"scores/reload.json": "bb2d265cddde7f95248a50620336fcc211deb179dba045eef01de12ced26354d",
    V48/"scores/regression.json": "9c82800ad1ee91007c958753c93c1d3241a7376fe036c1ae4fdc67edd4802d2a",
    V48/"scores/v3.json": "4c1c3fcb0b1a5f24ab5e5cef40dc5fbba31dc403cbfb4cbf028215d0a58c1ad2",
    V48/"scores/v4.json": "785ad18ab9d494b7998245ce8e3764d8aa1d3a42454b2404d93de2e4f3f7d803",
    V48/"scores/v5.json": "35d51de897b53e310743b8053363d1ce42b7e712d4cebd2b2ba66b71e184e74c",
}

TITLES = (
    "各款树苗盆供应量", "各类表单印刷量", "各站候车人数", "每场茶包销量",
    "各类贺卡销售量", "各款笔筒入库量", "各批样品寄送量", "各站出站人数",
    "各款台灯存量", "各类海报张贴量", "各期童装到货量", "每场糕点销量",
    "各类期刊发放量", "每班船票售出量", "各批陶器发货量", "各月糖果订购量",
)
NEW_LABELS = (
    "高脚盆 白瓷盆 仿木盆 青石盆 壁挂盆",
    "咨询单 报销单 保修单 送货单 退货单",
    "红榆站 绿堤站 环桥站 南杏站 杭湾站",
    "惊蛰场 清明场 芒种场 小暑场 霜降场",
    "梅枝卡 桃花卡 松果卡 竹叶卡 云纹卡",
    "方笔筒 圆笔筒 六边筒 彩绘筒 镂空筒",
    "东仓批 南仓批 西仓批 北仓批 中仓批",
    "秦岭站 沐风站 听澜站 石坞站 逸景站",
    "夹子灯 床头灯 阅读灯 折叠灯 触控灯",
    "公益版 赛事版 科普版 招募版 音乐版",
    "首发期 加购期 返场期 补货期 收官期",
    "迎春场 赏花场 踏青场 放风场 采茶场",
    "户外刊 电影刊 文创刊 数码刊 养生刊",
    "日出班 上午班 正午班 午后班 日落班",
    "甲箱批 乙箱批 丙箱批 丁箱批 戊箱批",
    "初春月 暮春月 孟夏月 仲夏月 季夏月",
)


def previous_veto():
    """The old winner is an immutable reference, never an initialization."""
    check(all(sha(path)==pin for path,pin in PINS.items()), "prior source changed")
    check(not (V48/"independent").exists() and not (DAY/"fresh-v48").exists(),
          "v48 crossed the v5 veto")
    dev = load(V48/"scores/dev.json")
    adapter = authorize(dev,"contrast")
    check(dev["checkpoint"]=="s016", "v48 winner changed")
    score = v48.score(V48,v48.panel(V48),True)
    check(score["adapter"]==adapter and score["may_check_reload"] is True and
          score["transfer_checks"]==dict(axis=True,labels=True,probes=True), "v48 transfer drift")
    reload = v48.reload_check(V48,score,True)
    check(reload["adapter"]==adapter and reload["may_check_regression"] is True
          and reload["repeat"]["changed"]==[] and reload["repeat"]["count"]==48, "v48 reload drift")
    final = v48.regression(V48,reload,True)
    check(final["adapter"]==adapter and final["may_open_fresh"] is False and
          final["regression"]==dict(v3=True,v4=True,v5=False), "v48 v5 veto missing")
    return adapter


def previous_development(reference):
    """Only a fully reproduced v49 development veto permits this run."""
    from score_pairs_v49 import development, STOPS as stops
    from score_response_v4 import eligibility
    from transfer_layout_v19 import RULES
    forbidden = ("transfer","repeat","regression","independent","train/pairs","dev/pairs",
                 "scores/transfer.json","scores/regression.json","scores/reload.json","scores/triad.json")
    check(not any((V49/k).exists() for k in forbidden) and not (DAY/"fresh-v49").exists(),
          "v49 did not stop at development")
    plan = load(PAIRS_PLAN)
    check(plan["arms"]==list(stops) and plan["stops"]==stops and plan["parent"]==reference,
          "v49 registration changed")
    dev = development(V49,True)
    path = V49/"scores/dev.json"
    selection = V49/"scores/checkpoints.json"
    trial = load(selection)
    ranking = trial["original"]
    check(encode(dev)==path.read_bytes() and dev["adapters"]=={"parent":reference}
          and dev["plan"]==sha(PAIRS_PLAN) and dev["selection"]==sha(selection)
          and dev["candidate"] is trial["selected"] is None and dev["may_check_transfer"] is False,
          "v49 development veto missing")
    check(set(ranking["checks"])==set(ranking["dev_ranking"])==set(stops)
          and len(ranking["dev_ranking"])==4
          and set(trial["protection"])=={"base",*stops}
          and all(row["changes"].keys()==RULES and row["eligible"] is
                  all(item["passed"] is True for item in row["changes"].values())
                  for row in ranking["checks"].values())
          and eligibility(ranking,trial["protection"]) is None, "v49 eligible or incomplete")
    return dict(stage="development",development=sha(path),selection=sha(selection))


def require_candidate(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from score_mid_v50 import development
    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes()
          and dev["plan"]==sha(PLAN), "replayed development differs")
    plan = load(PLAN)
    check(plan["candidate"]==ARM and plan["arms"]==list(STOPS) and plan["stops"]==STOPS
          and dev["checkpoint"] in STOPS, "unregistered checkpoint or order")
    check(plan["parent"]==dev["adapters"]["parent"]==previous_veto(), "wrong reference")
    previous_development(plan["parent"])
    history = load(v48.V40/"scores/dev.json")["adapters"]
    previous = [load(folder/"train"/arm/"train-receipt.json")["artifact_sha256"]
                for folder,path in ((v48.V43,P/"gap-plan-v43.json"),(v48.V44,P/"dense-plan-v44.json"),
                                    (v48.V45,P/"project-plan-v45.json"),(v48.V47,v48.ANCHOR_PLAN),(V48,v48.PLAN),(V49,PAIRS_PLAN))
                for arm in load(path)["arms"]]
    check(all(adapter["adapter_model.safetensors"]!=h["adapter_model.safetensors"]
              for h in [*history.values(),*previous,plan["initial"]]), "reused adapter")
    check(plan["manifest"]==sha(root/"data/manifest.jsonl") and
          plan["audit"]==sha(root/"data/audit.json"), "training pool changed")
    return adapter


def inventory(root):
    """Expand the archived inventory to include v48 transfer and all new training charts."""
    visible,series,images,labels,history,source = v48.inventory(V48)
    for key,path,count,unique,targets in (
        ("v48_transfer",V48/"transfer/data"/MANIFEST,192,32,48),
        ("v49",V49/"data/manifest.jsonl",1024,256,128),
    ):
        expected = PINS[path]
        check(sha(path)==expected, "changed manifest: "+key)
        rows = read(path)
        names = {x for r in rows for x in r["labels"]}
        hashes = {r["image_sha256"] for r in rows}
        sequences = {tuple(r["values"]) for r in rows}
        pairs = {tuple(r["operands"]) for r in rows if r["task"]=="difference"}
        observed = cooccurrences(rows)
        check(len(rows)==len({r["case_id"] for r in rows})==count
              and len(hashes)==unique and len(sequences)==unique//2 and len(pairs)==targets
              and pairs<=observed and not images & hashes and not labels & names and not series & sequences,
              "incomplete or repeated inventory: "+key)
        if key=="v48_transfer":
            check(not pairs & visible, "prior transfer reused historical targets")
        visible.update(observed)
        series.update(sequences)
        images.update(hashes)
        labels.update(names)
        source[key] = expected
    path = root/"data/manifest.jsonl"
    check(sha(path)==load(PLAN)["manifest"], "changed manifest: v50")
    training = read(path)
    old,new = training[:200],training[200:]
    from build_mid_v50 import original
    check(old==original() and cooccurrences(old)<=visible
          and {q["image_sha256"] for q in old}<=images and {tuple(q["values"]) for q in old}<=series,
          "historical rehearsal images, series or pairs missing")
    hashes = {q["image_sha256"] for q in new}
    sequences = {tuple(q["values"]) for q in new}
    names = {l for q in new for l in q["labels"]}
    check(len(new)==len(hashes)==len(sequences)==64 and not hashes & images
          and not sequences & series and names<=labels and all(q["task"]=="difference" for q in new),
          "v50 midpoint coverage or reused scene")
    visible.update(cooccurrences(new))
    series.update(sequences)
    images.update(hashes)
    source["v50"] = sha(path)
    return visible,series,images,labels,history,source


def inputs(root):
    adapter = require_candidate(root)
    visible,series,images,labels,history,source = inventory(root)
    names = {name for group in NEW_LABELS for name in group.split()}
    check(len(names)==80 and not names & labels, "prior category exposed")
    sources = dict(candidate=ARM, adapter=adapter, plan=sha(PLAN), development=sha(root/"scores/dev.json"),
                   script=sha(Path(__file__)), inventory=history["sources_sha256"], manifests=source,
                   pins={f.relative_to(P).as_posix():pin for f,pin in PINS.items()},
                   scorer=sha(P/"score_mid_v50.py"), visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,sources


pool_audit = v48.pool_audit
verify_font = v48.verify_font


def plot(intervals):
    check(intervals in INTERVALS, "unsupported scale")
    return 96,106,704,442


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
        groups[f"v50-{ref['scene']:02d}"] = dict(original[ref["source_group"]],labels=labels,
                title=TITLES[ref["scene"]-1],title_boxes={"lm":[-1,-20,355,20],"mm":[-180,-20,180,20]},
                label_boxes=[[-35,-13,35,14] for _ in labels])
    return groups


def substitute(ref, values, n, groups):
    step = ref["tick_step"]
    scene = ref["scene"]
    source = f"v50-{scene:02d}"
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
        q[field] = ref[field].replace("triangle-v40-", "triangle-v50-")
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
        unit = place_unit(translated(src["unit_box"],96,UNIT_Y),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if step==20 else "mm"],96 if step==20 else 376,TITLE_Y)
        labels = [translated(box,x,min(bottom+27,465)) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(step)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=SIZE[0] and 0<=y<d<=SIZE[1] for x,y,r,d in text),"text outside canvas")
        margin = min(gap(box,[95,bounds[1]-7,706,bottom+8]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(SIZE),before=list(v40.plot(23)),plot=list(bounds),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


def render_panel(folder,rows,font,geometry):
    """Same source, colours, grid and fonts as v35, with the registered v50 coordinates."""
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    left,top,right,bottom = geometry["plot"]
    intervals = (bottom-top)//14
    face = {s:get_font(font,s) for s in (17,20,21,32)}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::6]:
        record = geometry["charts"][str(q["scene"])]
        src = geometry["metrics"][q["source_group"]]
        color,s = q["color"],q["tick_step"]
        check(color in palette and size==SIZE,"image drift")
        image = Image.new("RGB",size,bg)
        draw = ImageDraw.Draw(image)
        draw.text((left if s==20 else size[0]//2,TITLE_Y),src["title"],font=face[32],fill=TEXT,anchor="lm" if s==20 else "mm")
        draw.text((left,UNIT_Y+record["unit"]["dy"]),"单位："+src["unit"],font=face[20],fill=TEXT,anchor="lm")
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
    result = dict(scope="Transfer veto for the frozen v50 language adapter only. No selection or release.",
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
