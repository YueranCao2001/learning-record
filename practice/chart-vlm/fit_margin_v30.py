"""v30 training-set fit on the same 48 unlabelled images, without optimizer logs."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET

from paired_margin_v30 import identities
from scale_teacher_v29 import error
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)


DESIGN = P/"margin-design-v30.json"
DESIGN_PIN = "6c2d95b1c05e7e61755bd526cad62005b57c2260fe9a77013b7505de770b9681"
MANIFEST = "5355094de5647e7ad370a82ac8fc188de5c57a7967ccf1de8761bd829fdc6528"
AUDIT = "4032cafeb78b0123c11612e993807d15af46079240b9b5287a00b94502d42451"
ARMS = ("base", "parent", "plain", "margin")
REGIMES = ("sub", "one", "multi")
SCENES = range(1,17)
TESTS = ("all_correct", "strictly_increasing", "any_repeat", "all_same", "unusable")


def validate(rows):
    check([(q["scene"],q["regime"]) for q in rows] == list(product(SCENES, REGIMES)) and
          all(len({q[k] for q in rows}) == 48 for k in ("case_id","image_path","image_sha256")),
          "missing, repeated or reordered training case")
    fixed = ("question","unit","tick_step","bins","top_tick","source_group","color","indices",
             "operand_labels","chart_type","template_family")
    for i in range(0,48,3):
        first = rows[i]
        a,b = first["indices"]
        step = first["tick_step"]
        check(step in (10,20) and first["bins"] in (12,19) and first["top_tick"] == step*first["bins"],
              "invalid scale")
        for q in rows[i:i+3]:
            check(q["split"] == "train" and q["value_labels"] is False and q["task"] == "difference" and
                  set(q["outputs"]) == set(ARMS) and all(q[k] == first[k] for k in fixed),
                  "training question, view or model drift")
            high,low = q["operands"]
            values = q["values"]
            check(len(set(values)) == len(values) == 5 and [values[a],values[b]] == [high,low] and
                  all(v == first["values"][j] for j,v in enumerate(values) if j != a) and
                  sorted(range(5),key=values.__getitem__) == sorted(range(5),key=first["values"].__getitem__),
                  "background, rank or operand drift")
            gap = high-low
            check(q["expected"] == gap and q["high_tick"] is (high%step == 0) and
                  q["low_tick"] is (low%step == 0) and type(q["prior_incidental"]) is bool and
                  {"sub": 0 < gap < step, "one": gap == step, "multi": gap > step}[q["regime"]],
                  "invalid gap or endpoint")


def compare(flags):
    diffs = {}
    for a,b in (("parent","plain"), ("parent","margin"), ("plain","margin"), ("base","margin")):
        d = changes(flags[a], flags[b])
        d["net"] = d["gained"]-d["lost"]
        diffs[a+"_to_"+b] = d
    return diffs


def group(rows):
    models,flags = {},{}
    for m in ARMS:
        states = {q["case_id"]:error(q,m) for q in rows}
        flags[m] = {k:s == "correct" for k,s in states.items()}
        counts = Counter(states.values())
        models[m] = {k:counts[k] for k in ("correct","under","over","invalid")}
    return dict(n=len(rows),models=models,comparisons=compare(flags))


def triplet(part,m):
    states = [error(q,m) for q in part]
    numbers = [q["outputs"][m]["formatted"]["observed"] if kind != "invalid" else None
               for q,kind in zip(part,states,strict=True)]
    failures = [dict(case_id=q["case_id"], regime=q["regime"], expected=q["expected"], observed=v, kind=state)
                for q,v,state in zip(part,numbers,states,strict=True) if state != "correct"]
    repeated = [dict(value=v, regimes=[REGIMES[i] for i,x in enumerate(numbers) if x == v])
                for v,n in Counter(numbers).items() if v is not None and n > 1]
    valid = None not in numbers
    return dict(values=numbers, failures=failures, all_correct=not failures,
                strictly_increasing=valid and numbers[0] < numbers[1] < numbers[2],
                any_repeat=bool(repeated), repeated=repeated, all_same=valid and len(set(numbers)) == 1,
                unusable=not valid)


def summarize(rows):
    validate(rows)
    groups = {"all":group(rows)}
    for key,values in (("regime",REGIMES), ("tick_step",(10,20)), ("low_tick",(False,True)),
                       ("high_tick",(False,True)), ("prior_incidental",(False,True))):
        groups[key] = {str(v).lower():group([q for q in rows if q[key]==v]) for v in values}
    scenes = []
    for i in range(0,48,3):
        part = rows[i:i+3]
        scenes.append(dict(scene=part[0]["scene"], step=part[0]["tick_step"], low=part[0]["operands"][1],
                           expected=[q["expected"] for q in part], ids=[q["case_id"] for q in part],
                           **{m:triplet(part,m) for m in ARMS}))
    models = {}
    for m in ARMS:
        models[m] = {k:sum(s[m][k] for s in scenes) for k in TESTS}
        repeats = Counter(d["value"] for s in scenes for d in s[m]["repeated"])
        models[m]["repeated_values"] = {str(k):n for k,n in sorted(repeats.items())}
    moves = {k:compare({m:{s["scene"]:s[m][k] for s in scenes} for m in ARMS})
             for k in ("all_correct","strictly_increasing")}
    return dict(groups=groups, scenes=scenes, triplets=dict(n=len(scenes), models=models, comparisons=moves))


def svg(report):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="804",
                      viewBox="0 0 840 804", role="img")
    ET.SubElement(root,"title").text = "v30 固定模型训练题复查"
    ET.SubElement(root,"desc").text = "每组依次显示不到一格、正好一格、超过一格的差值。下划线标记重复数值。"
    g = ET.SubElement(root,"g",{"font-family":"Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ink,muted = "#152F45","#49657A"

    def box(x,y,w,h,color,r=4):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx=str(r),fill=color)

    def text(x,y,value,size=15,color=ink,bold=False,anchor="middle"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"font-size":str(size),"fill":color,
                       "font-weight":"700" if bold else "400","text-anchor":anchor}).text = str(value)

    box(0,0,840,804,"#FFFFFF",0)
    text(24,39,"只改变高值，模型能跟着改变答案吗？",24,ink,True,"start")
    text(816,39,"v30  /  训练题复查",15,muted,False,"end")
    text(24,71,"同一行中，低值和其余数据固定。三个数字依次对应差值小于一格、等于一格和大于一格。",
         15,muted,False,"start")
    box(24,90,792,35,ink)
    centers = (305,450,595,740)
    for x,name in zip((48,97,181,*centers),("组","步长","真值","底模","起点 align","普通组 plain","margin"),strict=True):
        text(x,113,name,14,"#FFFFFF",True)
    for i,s in enumerate(report["scenes"]):
        y = 130+i*28
        if i%2:
            box(24,y,211,26,"#F1F5F9")
        text(48,y+18,f'{s["scene"]:02}',14,muted)
        text(97,y+18,s["step"],14,muted)
        for j,v in enumerate(s["expected"]):
            text(147+34*j,y+18,v,15,ink,True)
        for x,m in zip(centers,ARMS,strict=True):
            values = s[m]["values"]
            for j,v in enumerate(values):
                ok = v == s["expected"][j]
                cx = x-44+44*j
                box(cx-21,y,42,26,"#D9F3E9" if ok else "#FDEAE3")
                text(cx,y+18,v if v is not None else "—",15,"#006451" if ok else "#9D341A",ok)
                if v is not None and values.count(v)>1:
                    box(cx-9,y+22,18,2,ink,1)
    text(24,603,"绿色为答对，橙色为答错，横线表示无效。数字下划线表示同一个模型在这组三张图中重复回答该数值。",
         14,muted,False,"start")
    box(24,622,792,126,"#EEF4FA")
    for j,(key,label) in enumerate((("correct","答对题数 / 48"),("all_correct","三题全对 / 16"),
                                    ("strictly_increasing","严格递增 / 16"),("any_repeat","出现重复 / 16"))):
        y = 645+j*30
        text(40,y,label,15,ink,True,"start")
        for x,m in zip(centers,ARMS,strict=True):
            source = report["groups"]["all"] if key=="correct" else report["triplets"]
            text(x,y,source["models"][m][key],16,ink,m=="margin")
    text(24,780,"严格递增只检查答案的大小顺序。答对还要求整数和单位准确。这些训练图无法检验对新图的泛化。",
         14,muted,False,"start")
    return ET.tostring(root,encoding="utf-8")+b"\n"


def fit(root,replay):
    from train_margin_v30 import development
    path = root/"data/manifest.jsonl"
    folder = root/"scores"
    check(sha(REFERENCE)==REF_SHA and sha(DESIGN)==DESIGN_PIN and sha(path)==MANIFEST and
          sha(root/"data/audit.json")==AUDIT, "training inputs changed")
    dev = development(root,True)
    check(encode(dev)==(folder/"dev.json").read_bytes(), "development drift")
    adapters = {"base":None, **identities(dev,load(DESIGN)["parent"])}
    cases = read_cases(path)
    scores,runs = {},{}
    for m in ARMS:
        if m in ("plain","margin"):
            receipt = root/"train"/m/"train-receipt.json"
            record = load(receipt)
            check(sha(receipt)==dev["receipts"][m] and record["artifact_sha256"]==adapters[m] and
                  record["manifest_sha256"]==MANIFEST, "training receipt drift")
        scores[m],layout,runs[m] = read_run(root/"fit"/m,cases,load(REFERENCE),adapters[m],path)
        if m=="base":
            reference = layout
        check(list(scores[m])==list(cases)==list(layout) and reference==layout, "unpaired training answer")
    rows = [dict(q,outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
    report = dict(scope="Fixed generations on training images only. No selection or transfer decision.",
                  definitions="Strict formatted integer and unit. Values are null for invalid answers or wrong "
                              "units. Repeats count a repeated valid number once per scene, including a pair "
                              "with an invalid third answer. Increasing requires three valid numbers in order.",
                  script=sha(Path(__file__)),design=DESIGN_PIN,manifest=MANIFEST,audit=AUDIT,
                  dev=sha(folder/"dev.json"),receipts=dev["receipts"],adapters=adapters,runs=runs,
                  **summarize(rows))
    archive(folder,{"fit.json":encode(report),"fit.jsonl":lines(rows),"fit.svg":svg(report)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    result = fit(args.root,args.replay)
    for m in ARMS:
        print(m,result["groups"]["all"]["models"][m],"triplets",result["triplets"]["models"][m])
