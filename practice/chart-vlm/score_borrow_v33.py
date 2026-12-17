"""v33 labelled-chart diagnostics. Only direct answers count, never auxiliary equations."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)

ARMS = ("parent","plain","equation")
PANELS = {"fit":("manifest","train"), "probe":("probe","diagnostic")}
CELLS = {(1,False):"one_no_borrow", (1,True):"one_borrow",
         (2,False):"two_no_borrow", (2,True):"two_borrow"}
PARENT = P/"results/2026-12-17/half-v32/scores/transfer.json"
PIN = "2ec06271b9b4aa5347cd1ffe2d9e1785f9ffc3274430576c7d988a3faebe4dd5"


def borrow_columns(high, low):
    """Return the place values that need a loan. 105 minus 98 borrows at 1 and 10."""
    check(type(high) is type(low) is int and high >= low >= 0, "invalid operands")
    place, debt, columns = 1, 0, []
    while high or low:
        debt = int(high%10 - debt < low%10)
        if debt:
            columns.append(place)
        high //= 10
        low //= 10
        place *= 10
    check(not debt,"unresolved borrow")
    return columns


def cell(q):
    check(q["task"]=="difference" and q["value_labels"] is True and q["chart_type"] in ("line","bar")
          and q["tick_step"] in (10,20) and type(q["tick_step"]) is int, "wrong task, labels or scale")
    high,low = q["operands"]
    columns = borrow_columns(high,low)
    i,j = q["indices"]
    check(i!=j and 0<=i<5 and 0<=j<5 and len(q["values"])==5 and
          [q["values"][i],q["values"][j]]==[high,low] and type(q["expected"]) is int and
          0 < high-low == q["expected"] < 100, "target or arithmetic drift")
    check(type(q["digits"]) is int and q["digits"]==len(str(high-low)) and q["borrow"] is bool(columns)
          and q["borrow_columns"]==columns and all(type(k) is int for k in q["borrow_columns"]),
          "wrong answer length or borrow columns")
    return CELLS[q["digits"],q["borrow"]]


def evaluate(q, m):
    out = q["outputs"][m]["formatted"]
    value = out["observed"]
    valid = type(value) is int and out["unit_correct"] is True and out["observed_unit"]==q["unit"]
    correct = out["status"]=="correct"
    check(correct == (valid and value==q["expected"]), "strict answer flag drift")
    kind = "invalid" if not valid else "correct" if correct else "under" if value<q["expected"] else "over"
    return dict(value=value if valid else None, correct=correct, kind=kind,
                wrong_unit=out["status"]=="wrong_unit", raw_correct=q["outputs"][m]["raw"]["status"]=="correct",
                width_mismatch=valid and len(str(abs(value)))!=q["digits"],
                matches_operand=valid and not correct and value in q["operands"])


def compare(flags):
    moves = {}
    for left,right in combinations(ARMS,2):
        change = changes(flags[left],flags[right])
        change["net"] = change["gained"]-change["lost"]
        moves[left+"_to_"+right] = change
    return moves


def counts(part):
    models,flags = {},{}
    for m in ARMS:
        info = {q["case_id"]:q["strict"][m] for q in part}
        flags[m] = {uid:a["correct"] for uid,a in info.items()}
        tally = Counter(a["kind"] for a in info.values())
        models[m] = {k:tally[k] for k in ("correct","under","over","invalid")}
        models[m].update({k:sum(x[k] for x in info.values()) for k in
                          ("raw_correct","wrong_unit","width_mismatch","matches_operand")})
    moves = compare(flags)
    for a,b in combinations(ARMS,2):
        moves[a+"_to_"+b]["changed_values"] = [q["case_id"] for q in part
                                            if q["strict"][a]["value"]!=q["strict"][b]["value"]]
    return dict(n=len(part), scenes=len({q["scene"] for q in part}), models=models, comparisons=moves)


def quartets(rows):
    matched = {}
    for q in rows:
        series = matched.setdefault(q["scene"],{})
        check(q["cell"] not in series,"repeated scene condition")
        series[q["cell"]] = q
    results = []
    for i,series in sorted(matched.items()):
        check(set(series)==set(CELLS.values()),"incomplete four-way comparison")
        part = [series[k] for k in CELLS.values()]
        fixed = ("question","source_group","indices","operand_labels","tick_step","chart_type","color","unit")
        check(all(all(q[k]==part[0][k] for k in fixed) for q in part) and
              len({q["expected"] for q in part})==4,"unmatched quartet")
        scene = dict(scene=i, ids=[q["case_id"] for q in part], expected=[q["expected"] for q in part])
        for m in ARMS:
            values = [q["strict"][m]["value"] for q in part]
            scene[m] = dict(values=values, all_correct=values==scene["expected"],
                            constant=None not in values and len(set(values))==1)
        results.append(scene)
    models = {m:{k:sum(r[m][k] for r in results) for k in ("all_correct","constant")} for m in ARMS}
    moves = compare({m:{r["scene"]:r[m]["all_correct"] for r in results} for m in ARMS})
    return dict(n=len(results),models=models,comparisons=moves,scenes=results)


def summarize(rows):
    check(rows and all(len({q[k] for q in rows})==len(rows) for k in ("case_id","image_sha256")) and
          all(set(q["outputs"])==set(ARMS) for q in rows), "missing or repeated question, image or model")
    scored = [dict(q,cell=cell(q),strict={m:evaluate(q,m) for m in ARMS}) for q in rows]
    groups = dict(all=counts(scored))
    groups.update({label:counts([q for q in scored if q["cell"]==label]) for label in CELLS.values()})
    result = dict(groups=groups,quartets=quartets(scored))
    for key,values in (("digits",(1,2)), ("borrow",(False,True)), ("tick_step",(10,20)), ("chart_type",("bar","line"))):
        result[key] = {str(v).lower():counts([q for q in scored if q[key]==v]) for v in values}
    result["columns"] = {name:counts([q for q in scored if q["borrow_columns"]==pattern]) for name,pattern in
                         (("none",[]),("ones",[1]),("tens",[10]),("chain",[1,10]))}
    check(sum(g["n"] for g in result["columns"].values())==len(rows),"unrecognized borrow pattern")
    return result,scored


def identities(root,dev,manifest):
    check(sha(REFERENCE)==REF_SHA and sha(PARENT)==PIN and encode(dev)==(root/"scores/dev.json").read_bytes(),
          "frozen model or development drift")
    adapters = dev["adapters"]
    prior = load(PARENT)
    check(dev["candidate"]=="equation" and set(adapters)==set(ARMS) and
          prior["candidate"]=="contrast" and adapters["parent"]==prior["adapter"],"wrong candidate or parent")
    for hashes in adapters.values():
        check(set(hashes)=={"adapter_config.json","adapter_model.safetensors"} and
              all(re.fullmatch("[a-f0-9]{64}",v) for v in hashes.values()),"invalid adapter hashes")
    check(len({h["adapter_model.safetensors"] for h in adapters.values()})==3,"duplicate adapter weights")
    for m in ARMS[1:]:
        path = root/"train"/m/"train-receipt.json"
        receipt = load(path)
        check(sha(path)==dev["receipts"][m] and receipt["arm"]==m and receipt["parent"]==adapters["parent"]
              and receipt["artifact_sha256"]==adapters[m] and receipt["manifest_sha256"]==manifest,
              "training receipt drift")
    return adapters


def svg(report):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="816",
                      viewBox="0 0 840 816",role="img")
    ET.SubElement(root,"title").text = "v33 全标注图表求差，按答案位数与借位分组"
    ET.SubElement(root,"desc").text = "每列为模型直接答对的题数。右边列出算式组相对起点和普通组新增与失去的正确答案。"
    g = ET.SubElement(root,"g",{"font-family":"Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ink,muted,green,red = "#162F46","#475F74","#006753","#A6321A"
    def box(x,y,w,h,fill,r=4):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx=str(r),fill=fill)
    def text(x,y,v,size=15,color=ink,bold=False,anchor="middle"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"font-size":str(size),"fill":color,
                      "font-weight":"700" if bold else "400","text-anchor":anchor}).text = str(v)
    box(0,0,840,816,"#FFFFFF",0)
    text(24,40,"图上有数值标注，哪些减法仍会算错？",24,ink,True,"start")
    text(816,40,"v33  /  直接求差",15,muted,False,"end")
    text(24,73,"按真实差值的位数和竖式减法是否借位分组。绿色加号表示算式组新增答对，红色减号表示失去的正确答案。",
         14,muted,False,"start")
    cols = (115,249,347,452,589,738)
    names = ("一位数 · 无需借位","一位数 · 需要借位","两位数 · 无需借位","两位数 · 需要借位","全部")
    for j,(name,title) in enumerate((("probe","未见诊断图"),("fit","训练图回放"))):
        panel = report["panels"][name]
        y = 115+298*j
        text(24,y,title,20,ink,True,"start")
        text(816,y,f'{panel["groups"]["all"]["n"]} 题 · 同一题干对应四种减法',14,muted,False,"end")
        box(24,y+15,792,35,ink)
        for x,t in zip(cols,("答案与借位","起点","普通组","算式组","相对起点","相对普通组"),strict=True):
            text(x,y+38,t,15,"#FFFFFF",True)
        for i,(key,label) in enumerate(zip((*CELLS.values(),"all"),names,strict=True)):
            row = panel["groups"][key]
            top = y+55+35*i
            if i%2 or key=="all":
                box(24,top,792,33,"#E3EFF9" if i==4 else "#F2F6F9")
            text(cols[0],top+22,label,15,ink,i==4)
            for x,m in zip(cols[1:4],ARMS,strict=True):
                hits = row["models"][m]["correct"]
                text(x,top+21,f'{hits} / {row["n"]}',15,ink,m=="equation" or i==4)
                if m=="equation":
                    box(x-32,top+27,64,3,"#C8D9EA")
                    box(x-32,top+27,round(64*hits/row["n"],1),3,"#175894")
            for x,m in zip(cols[4:],ARMS[:2],strict=True):
                diff = row["comparisons"][m+"_to_equation"]
                check(diff["gained"]-diff["lost"]==row["models"]["equation"]["correct"]-
                      row["models"][m]["correct"],"inconsistent gain or loss count")
                text(x-25,top+22,f'+{diff["gained"]}',16,green,True)
                text(x+25,top+22,f'−{diff["lost"]}',16,red,True)
        quartets = panel["quartets"]
        hits = [str(quartets["models"][m]["all_correct"]) for m in ARMS]
        text(24,y+252,f'同一题干下四题全对的组数（共 {quartets["n"]} 组）    起点 {hits[0]}    普通组 {hits[1]}    算式组 {hits[2]}',
             15,muted,False,"start")
    box(24,701,792,93,"#EFF5F9")
    text(38,727,"起点为 v32 contrast。普通组只训练直接答案，算式组在训练中额外学习列式。三组推理时都只回答差值。",
         14,ink,False,"start")
    text(38,754,"从个位向高位逐列核算。任何一列需要借位都归入借位组，包括跨百与连续借位。",14,ink,False,"start")
    text(38,781,"所有题都计入分母。计分要求整数和单位完全正确。训练图和未见图分开统计，不能替代正式迁移验收。",
         14,ink,False,"start")
    return ET.tostring(root, encoding="utf-8")+b"\n"


def score(root,replay):
    from build_borrow_v33 import build
    from train_borrow_v33 import development
    train,probe,meta = build(root)
    data,folder = root/"data",root/"scores"
    check((data/"audit.json").read_bytes()==encode(meta),"data audit drift")
    dev = development(root,True)
    adapters = identities(root,dev,meta["manifest"])
    for key in ("case_id","image_sha256","operands"):
        check(not {tuple(q[key]) if key=="operands" else q[key] for q in train} &
              {tuple(q[key]) if key=="operands" else q[key] for q in probe}, "training reuse in diagnostic")
    panels,runs,records = {},{},[]
    for label,source in zip(PANELS,(train,probe),strict=True):
        key,split = PANELS[label]
        path = data/(key+".jsonl")
        cases = read_cases(path)
        check(list(cases.values())==source and sha(path)==meta[key] and lines(source)==path.read_bytes()
              and all(q["split"]==split for q in source),"manifest or split changed")
        runs[label],scores = {},{}
        for m in ARMS:
            scores[m],layout,runs[label][m] = read_run(root/label/m,cases,load(REFERENCE),adapters[m],path)
            if m=="parent":
                reference = layout
            check(list(scores[m])==list(cases)==list(layout) and layout==reference,"answer or prompt drift")
        rows = [dict(q,panel=label,outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
        panels[label],paired = summarize(rows)
        records.extend(paired)
    report = dict(scope="Direct answers on labelled images only. No substitution, selection or fresh transfer decision.",
                  definitions="Strict formatted integer and unit. Digits refers to the true difference. Borrow columns "
                              "list the places receiving a loan, starting at units. Width mismatch excludes invalid "
                              "answers. Quartets use one_no_borrow, one_borrow, two_no_borrow, two_borrow order.",
                  parent=PIN,reference=REF_SHA,dev=sha(folder/"dev.json"),audit=sha(data/"audit.json"),
                  manifests={k:meta[v[0]] for k,v in PANELS.items()},script=sha(Path(__file__)),
                  adapters=adapters,receipts=dev["receipts"],runs=runs,panels=panels)
    archive(folder,{"borrow.json":encode(report),"borrow.jsonl":lines(records),"borrow.svg":svg(report)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = score(args.root,args.replay)
    for key in ("probe","fit"):
        for name,d in report["panels"][key]["groups"].items():
            print(key,name,{m:d["models"][m]["correct"] for m in ARMS},"of",d["n"])
