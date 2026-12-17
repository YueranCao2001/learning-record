"""v32 fixed-model half-tick diagnostic, independent of development and transfer decisions."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from scale_teacher_v29 import error
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)


ARMS = ("parent","plain","contrast")
REGIMES = ("below","half","above")
PANELS = {"fit":"manifest", "probe":"probe"}
V29 = P/"results/2026-12-17/teacher-v29/scores/transfer.json"
V29_PIN = "14aff83b471e85db0e16e8618566b0711d64cfd5b1a662923a660250f89da16a"
TESTS = ("all_correct","both_sides_correct","always_half","all_same","strictly_increasing","unusable")


def identities(root, dev, manifest):
    check(sha(REFERENCE)==REF_SHA and sha(V29)==V29_PIN and
          encode(dev)==(root/"scores/dev.json").read_bytes(), "reference or development changed")
    adapters = dev["adapters"]
    parent = load(V29)
    check(dev["candidate"]=="contrast" and set(adapters)==set(ARMS) and parent["candidate"]=="align"
          and adapters["parent"]==parent["adapter"], "candidate or parent mismatch")
    for hashes in adapters.values():
        check(set(hashes)=={"adapter_config.json","adapter_model.safetensors"} and
              all(re.fullmatch("[a-f0-9]{64}",v) for v in hashes.values()), "adapter fingerprint changed")
    check(len({h["adapter_model.safetensors"] for h in adapters.values()})==3, "duplicate weights")
    for arm in ARMS[1:]:
        path = root/"train"/arm/"train-receipt.json"
        record = load(path)
        check(sha(path)==dev["receipts"][arm] and record["artifact_sha256"]==adapters[arm] and
              record["manifest_sha256"]==manifest and record["arm"]==arm and record["parent"]==adapters["parent"],
              "training receipt drift")
    return adapters


def triplets(rows):
    """Match by scene and regime. The number of scenes may differ across the panels."""
    check(rows and all(len({q[k] for q in rows})==len(rows) for k in ("case_id","image_sha256")),
          "missing or repeated question or image")
    scenes = {}
    for q in rows:
        check(type(q["scene"]) is int and q["regime"] in REGIMES and q["task"]=="difference"
              and q["value_labels"] is False and set(q["outputs"])==set(ARMS), "question or arm drift")
        scene = scenes.setdefault(q["scene"],{})
        check(q["regime"] not in scene, "repeated regime")
        scene[q["regime"]] = q
    fixed = ("question","unit","tick_step","top_tick","chart_type","source_group","color","indices","operand_labels")
    groups = []
    for key in sorted(scenes):
        scene = scenes[key]
        check(set(scene)==set(REGIMES), "incomplete triplet")
        center = scene["half"]
        i,j = center["indices"]
        step = center["tick_step"]
        check(type(step) is int and step>2 and step%2==0 and i!=j and 0<=i<5 and 0<=j<5, "scale or indices")
        base = center["values"]
        ranks = sorted(range(5),key=base.__getitem__)
        for offset,k in enumerate(REGIMES,-1):
            q = scene[k]
            expected = base.copy()
            expected[i] += offset
            check(all(q[name]==center[name] for name in fixed) and q["values"]==expected and
                  len(set(expected))==len(expected)==5 and sorted(range(5),key=expected.__getitem__)==ranks,
                  "question, distractor or rank changed")
            check(q["operands"]==[expected[i],expected[j]] and
                  q["expected"]==expected[i]-expected[j]==step//2+offset, "incorrect half-tick target")
        groups.append([scene[k] for k in REGIMES])
    return groups


def observed(q, arm):
    result = q["outputs"][arm]["formatted"]
    check(not result["unit_correct"] or result["observed_unit"]==q["unit"], "unit flag mismatch")
    return result["observed"] if error(q,arm)!="invalid" else None


def compare(flags):
    comparisons = {}
    for a,b in combinations(ARMS,2):
        d = changes(flags[a],flags[b])
        d["net"] = d["gained"]-d["lost"]
        comparisons[a+"_to_"+b] = d
    return comparisons


def counts(rows):
    flags,models = {},{}
    for m in ARMS:
        states = {q["case_id"]:error(q,m) for q in rows}
        flags[m] = {uid:state=="correct" for uid,state in states.items()}
        c = Counter(states.values())
        models[m] = {k:c[k] for k in ("correct","under","over","invalid")}
        models[m].update(answered_half=sum(observed(q,m)==q["tick_step"]//2 for q in rows),
                         wrong_unit=sum(q["outputs"][m]["formatted"]["status"]=="wrong_unit" for q in rows))
    diffs = compare(flags)
    for a,b in combinations(ARMS,2):
        diffs[a+"_to_"+b]["changed_values"] = [q["case_id"] for q in rows if observed(q,a)!=observed(q,b)]
    return dict(n=len(rows), models=models, comparisons=diffs)


def describe(part, arm):
    values = [observed(q,arm) for q in part]
    correct = [v==q["expected"] for v,q in zip(values,part,strict=True)]
    half = part[1]["expected"]
    valid = None not in values
    return dict(values=values, correct=correct, all_correct=all(correct), both_sides_correct=correct[0] and correct[2],
                always_half=values==[half]*3, all_same=valid and len(set(values))==1,
                strictly_increasing=valid and values[0]<values[1]<values[2], unusable=not valid)


def summarize(rows):
    matches = triplets(rows)
    scenes = []
    for part in matches:
        ref = part[1]
        scenes.append(dict(scene=ref["scene"], tick_step=ref["tick_step"], low=ref["operands"][1],
                           expected=[q["expected"] for q in part], ids=[q["case_id"] for q in part],
                           **{m:describe(part,m) for m in ARMS}))
    models = {m:{k:sum(s[m][k] for s in scenes) for k in TESTS} for m in ARMS}
    transitions = {k:compare({m:{s["scene"]:s[m][k] for s in scenes} for m in ARMS}) for k in TESTS}
    groups = {"all":counts(rows), "non_center":counts([q for q in rows if q["regime"]!="half"])}
    groups.update({r:counts([q for q in rows if q["regime"]==r]) for r in REGIMES})
    by_step = {}
    for step in sorted({q["tick_step"] for q in rows}):
        part = [q for q in rows if q["tick_step"]==step]
        by_step[str(step)] = dict(all=counts(part),non_center=counts([q for q in part if q["regime"]!="half"]),
                                  half=counts([q for q in part if q["regime"]=="half"]))
    return dict(groups=groups, tick_step=by_step, scenes=scenes,
                triplets=dict(n=len(scenes),models=models,comparisons=transitions))


def svg(report):
    panels = report["panels"]
    bottom = 176 + 27*max(len(d["scenes"]) for d in panels.values())
    height = bottom+263
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height=str(height),
                      viewBox=f"0 0 840 {height}", role="img")
    ET.SubElement(root,"title").text = "v32 半格附近的逐题得失"
    ET.SubElement(root,"desc").text = "每组从左到右分别是半格少一、正好半格、半格多一。下划线标记三次都答半格的组。"
    g = ET.SubElement(root,"g",{"font-family":"Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ink,muted = "#142F44","#475F74"
    def box(x,y,w,h,fill,r=4):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx=str(r),fill=fill)
    def text(x,y,v,size=15,color=ink,bold=False,anchor="middle"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"font-size":str(size),"fill":color,
                      "font-weight":"700" if bold else "400","text-anchor":anchor}).text = str(v)
    box(0,0,840,height,"#FFFFFF",0)
    text(22,37,"高值只变 1，答案能跟上吗？",24,ink,True,"start")
    text(818,37,"v32  /  半格附近的无标注求差",15,muted,False,"end")
    text(22,69,"每组三个数字依次对应半格少 1、正好半格、半格多 1。绿色为对，橙色为错。下划线标出三次都答半格。",
         14,muted,False,"start")
    for j,(panel,label) in enumerate((("fit","训练图"),("probe","未见诊断图"))):
        data = panels[panel]
        x = 20 + j*405
        text(x,107,label,19,ink,True,"start")
        text(x+394,107,f'{len(data["scenes"])} 组 · {data["groups"]["all"]["n"]} 题',14,muted,False,"end")
        box(x,120,395,31,ink)
        centers = (157,250,343)
        for pos,title in zip((18,72,*centers),("组","真值","起点","plain","contrast"),strict=True):
            text(x+pos,141,title,14,"#FFFFFF",True)
        for i,s in enumerate(data["scenes"]):
            y = 157+27*i
            if i%2:
                box(x,y,110,24,"#EDF3F8")
            text(x+18,y+17,f'{s["scene"]:02}',13,muted)
            for k,v in enumerate(s["expected"]):
                text(x+49+23*k,y+17,v,14,ink,True)
            for pos,m in zip(centers,ARMS,strict=True):
                item = s[m]
                for k,(v,ok) in enumerate(zip(item["values"],item["correct"],strict=True)):
                    cx = x+pos+28*(k-1)
                    box(cx-13,y,26,24,"#DBF4EA" if ok else "#FDEAE3",3)
                    text(cx,y+17,v if v is not None else "—",14 if len(str(v))<=2 else 12,
                         "#006451" if ok else "#9A3318",ok)
                if item["always_half"]:
                    box(x+pos-39,y+21,78,2,ink,1)
        box(x,bottom,395,124,"#EEF4FA")
        rows = (("非中心题答对","non_center"),("半格题答对","half"),("三题全对","all_correct"),
                ("恒答半格","always_half"))
        for i,(title,key) in enumerate(rows):
            y = bottom+23+29*i
            text(x+8,y,title,14,ink,True,"start")
            for pos,m in zip(centers,ARMS,strict=True):
                if i<2:
                    group = data["groups"][key]
                    hits = group["models"][m]["correct"]
                else:
                    group = data["triplets"]
                    hits = group["models"][m][key]
                text(x+pos,y,f'{hits} / {group["n"]}',14,ink,m=="contrast")
        for i,(name,title) in enumerate((("parent","起点"),("plain","plain"))):
            a,b = [data["groups"][key]["comparisons"][name+"_to_contrast"] for key in ("non_center","half")]
            text(x+3,bottom+152+i*26,
                 f'相对{title}   非中心 +{a["gained"]} / −{a["lost"]}    半格 +{b["gained"]} / −{b["lost"]}',
                 14,muted,False,"start")
    text(22,bottom+214,"加减号分别表示 contrast 新增答对和失去的正确答案。横线代表数字或单位无效。",14,muted,False,"start")
    text(22,bottom+239,"训练图和诊断图按各自的场景编号排列，两栏之间不做逐行配对。诊断结果不参与选型。",14,muted,False,"start")
    return ET.tostring(root,encoding="utf-8")+b"\n"


def score(root,replay):
    from build_half_v32 import build
    from train_half_v32 import development
    train,probe,meta = build(root)
    data,folder = root/"data",root/"scores"
    check(encode(meta)==(data/"audit.json").read_bytes(),"data audit drift")
    dev = development(root,True)
    adapters = identities(root,dev,meta["manifest"])
    check(not {q["image_sha256"] for q in train} & {q["image_sha256"] for q in probe},
          "training image reused for probe")
    panels,runs,records = {},{},[]
    for panel,source in zip(PANELS,(train,probe),strict=True):
        name = PANELS[panel]
        path = data/(name+".jsonl")
        cases = read_cases(path)
        check(sha(path)==meta[name] and source==list(cases.values()) and lines(source)==path.read_bytes(),
              "panel manifest drift")
        scores, runs[panel] = {}, {}
        for m in ARMS:
            scores[m],layout,runs[panel][m] = read_run(root/panel/m,cases,load(REFERENCE),adapters[m],path)
            if m=="parent":
                reference = layout
            check(list(scores[m])==list(cases)==list(layout) and layout==reference, "answer or prompt drift")
        rows = [dict(q,panel=panel,outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
        panels[panel] = summarize(rows)
        records.extend(rows)
    report = dict(scope="Training and unseen diagnostics separately. No model selection or replacement. "
                        "No transfer, regression, or release authorization.",
                  definitions="Strict formatted integer and unit. Order below, half, above. Always half means "
                              "three valid predictions equal to half the tick step. Non-center excludes half. "
                              "Invalid includes wrong units. Each scene contains three distinct images. "
                              "Changed values include transitions between valid and invalid answers.",
                  script=sha(Path(__file__)),parent=V29_PIN,reference=REF_SHA,audit=sha(data/"audit.json"),
                  dev=sha(folder/"dev.json"),receipts=dev["receipts"],adapters=adapters,runs=runs,
                  manifests={k:meta[v] for k,v in PANELS.items()},panels=panels)
    archive(folder,{"half.json":encode(report),"half.jsonl":lines(records),"half.svg":svg(report)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    result = score(args.root,args.replay)
    for name,panel in result["panels"].items():
        for m in ARMS:
            print(name,m,"non-center",panel["groups"]["non_center"]["models"][m]["correct"],
                  "half",panel["groups"]["half"]["models"][m]["correct"],panel["triplets"]["models"][m])
