"""v24 post-decision regression diagnostics on v23 images. Never select a model here."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

from audit_triad_v23 import GAPS, SCENES, summarize
from transfer_layout_v19 import (MANIFEST, P, REFERENCE, REF_SHA, archive, changes, check,
                                 encode, lines, load, read_cases, read_run, sha,
                                 summarize as transfer_metrics)

V23 = P/"results/2026-12-17/triad-v23"
LOCK = "f8aa09346d1f66eb8d1ed4d44882141ece4ed36f9f4c6715fbfc66454c18369b"
TRACE = "2bfa11fffbb2612f6f0850936fb8b6ac58d7a5dcff71b28bcf761875b00b6716"
PANEL = "98fb3e5bb5f92625fa120c4c0c4e93d949e6451019dbb6fa7c210e8b249e7f12"
ARMS = ("base", "parent", "plain", "guard")
PAIRS = (("base","plain"), ("base","guard"), ("parent","plain"),
         ("parent","guard"), ("plain","guard"))
ROLES = dict(hl="高−低", hm="高−中", ml="中−低")


def archived():
    """Rescore v23's signed-off base and triad, then bind the v21 late starting point."""
    folder = V23/"scores"
    path = V23/"transfer/data"/MANIFEST
    check(sha(path)==PANEL and sha(REFERENCE)==REF_SHA and sha(folder/"transfer.json")==LOCK
          and sha(folder/"trace.json")==TRACE, "archived v23 input changed")
    verdict = load(folder/"transfer.json")
    trace = load(folder/"trace.json")
    audit = V23/"transfer/data/audit.json"
    check(sha(audit)==verdict["audit"] and load(audit)["manifest"]==PANEL and trace["decision"]==LOCK,
          "v23 manifest or verdict drift")
    check(sha(folder/"dev.json")==load(audit)["sources"]["development"], "prior development drift")
    adapters = load(folder/"dev.json")["adapters"]
    check(verdict["candidate"]=="triad" and verdict["adapter"]==adapters["triad"], "prior candidate drift")
    cases = read_cases(path)
    scores, runs = {}, {}
    for name in ("base","triad","parent"):
        source = V23/("extra" if name=="parent" else "transfer")/name
        scores[name], sizes, run = read_run(source,cases,load(REFERENCE),adapters.get(name),path)
        check(run==trace["runs"][name], "changed v23 run")
        if name!="parent":
            check(run==verdict["runs"][name], "changed v23 decision inputs")
        if name=="base":
            reference = sizes
        check(sizes==reference, "prior prompt drift")
        runs[name] = run
    old = [dict(q,outputs={k:scores[k][i] for k in ("base","triad")}) for i,q in cases.items()]
    archive(folder, {"transfer.jsonl":lines(old)}, True)
    metrics = transfer_metrics(old,"triad")
    check(all(verdict[k]==v for k,v in metrics.items()) and verdict["may_check_reload"] is False,
          "v23 verdict changed")
    losses = metrics["metrics"]["labels"]["formatted"]["changes"]["lost_ids"]
    check(len(losses)==5, "v23 loss count changed")
    return cases, reference, adapters["parent"], scores, runs, losses


def correct(q, name):
    return q["outputs"][name]["formatted"]["status"]=="correct"


def transitions(part):
    flags = {name:{q["case_id"]:correct(q,name) for q in part} for name in ARMS}
    result = {}
    for a,b in PAIRS:
        before, after = flags[a], flags[b]
        item = changes(before,after)
        item["kept_ids"] = [i for i in before if before[i] and after[i]]
        item["missed_ids"] = [i for i in before if not before[i] and not after[i]]
        item["net"] = item["gained"]-item["lost"]
        result[a+"_to_"+b] = item
    return dict(n=len(part),correct={m:sum(d.values()) for m,d in flags.items()},changes=result)


def labelled(rows, triad, losses):
    """Identify every gain and loss, including failures outside the five historical cases."""
    items = [q for q in rows if q["task"]=="difference" and q["value_labels"] is True]
    lookup = {q["case_id"]:q for q in items}
    check(len(items)==len(lookup)==48 and len(losses)==len(set(losses))==5, "label coverage")
    check(all(q["tick_step"]==(10 if q["scene"]<=8 else 20) for q in items), "tick grouping changed")
    check({i for i,q in lookup.items() if correct(q,"base") and
           triad[i]["formatted"]["status"]!="correct"}==set(losses), "historical losses drift")
    details = []
    for i in losses:
        q = lookup[i]
        detail = {k:q[k] for k in ("case_id","scene","role","tick_step","operands","expected","unit")}
        answers = {**q["outputs"],"triad":triad[i]}
        detail["answers"] = {k:v["formatted"] for k,v in answers.items()}
        details.append(detail)
    strata = {}
    for name, step in (("all",None),("step_10",10),("step_20",20)):
        part = [q for q in items if step is None or q["tick_step"]==step]
        check(len(part)==(48 if step is None else 24), "wrong tick split")
        old = [q for q in part if q["case_id"] in losses]
        item = transitions(part)
        item["v23_loss_ids"] = [q["case_id"] for q in old]
        item["recovered_ids"] = {m:[q["case_id"] for q in old if correct(q,m)] for m in ARMS[1:]}
        item["new_losses_vs_base"] = {m:[q["case_id"] for q in part if q["case_id"] not in losses
                                      and correct(q,"base") and not correct(q,m)] for m in ARMS[1:]}
        strata[name] = item
    return dict(**strata, v23_losses=details)


def report(root, dev):
    check(encode(dev)==(root/"scores/dev.json").read_bytes() and dev["candidate"]=="guard",
          "development identity mismatch")
    cases, reference, parent, scores, runs, losses = archived()
    adapters = dev["adapters"]
    check(set(adapters)==set(ARMS[1:]) and adapters["parent"]==parent and
          len({adapters[m]["adapter_model.safetensors"] for m in ARMS[1:]})==3, "wrong starting weights")
    path = V23/"transfer/data"/MANIFEST
    for name in ("plain","guard"):
        scores[name], sizes, runs[name] = read_run(root/"post"/name,cases,load(REFERENCE),adapters[name],path)
        check(sizes==reference, "changed prompt lengths")
    rows = [dict(q,outputs={m:scores[m][i] for m in ARMS}) for i,q in cases.items()]
    result = dict(scope="Post-decision regression on seen v23 images. Formatted strict answers only. "
                        "No tuning, selection, transfer verdict or release decision.",
                  source=LOCK,trace=TRACE,manifest=PANEL,script=sha(Path(__file__)),
                  dev=sha(root/"scores/dev.json"),runs={m:runs[m] for m in ARMS},
                  **summarize(rows),annotated=labelled(rows,scores["triad"],losses))
    return result, rows


def plot(data):
    """A printable matrix. Each tile names the outcome, even without color."""
    focus = data["annotated"]
    totals = focus["all"]
    groups = data["groups"]["labels"]
    check(totals["correct"]=={m:groups[m]["direct_correct"] for m in ARMS}, "chart total drift")
    ink, muted, dark = "#112f45", "#446178", "#153752"
    blue, green, red = "#154eb1", "#006457", "#9b2537"
    key = {"kept":("保住","#dfeafb",blue), "gained":("救回","#c3f1e0",green),
           "lost":("新错","#ffd8dc",red), "missed":("仍错","#edf0f4",muted)}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="896" '
           'viewBox="0 0 1180 896" role="img">',
           '<title>v24 在 v23 全标注旧图上的求差表现</title>',
           '<desc>上表回看底模答对而 v23 triad 答错的五题。下图展示 guard 相对底模、起点的逐题得失。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def box(x,y,w,h,color,r=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x,y,label,size=17,color=ink,bold=False,align="middle"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 500}" '
                   f'text-anchor="{align}" fill="{color}">{escape(str(label))}</text>')

    box(0,0,1180,896,"#ffffff",0)
    text(30,46,"全标注求差，旧错修复了几道？",30,ink,True,"start")
    text(1150,44,"v24   /   v23 已见图表复查   ·   仅作回归诊断",17,muted,False,"end")
    box(30,70,1120,60,dark)
    for j,(model,title) in enumerate(zip(ARMS,("底模","起点","plain","guard"),strict=True)):
        x = 60+218*j
        text(x,107,title,18,"#eff6ff",False,"start")
        text(x+80,108,f'{totals["correct"][model]} / 48',22,"#ffffff",True,"start")
    text(1126,107,f'guard 修复旧错  {len(totals["recovered_ids"]["guard"])} / 5',18,"#95f4d3",True,"end")
    text(30,172,"底模答对、v23 triad 答错的 5 题（刻度 10）",21,ink,True,"start")
    text(1150,171,"绿色为答对，红色为答错。横线表示无有效整数或单位不符。",16,muted,False,"end")
    box(30,190,1120,38,"#eaf1f8")
    cols = (88,204,367,553,686,814,942,1075)
    for x,t in zip(cols,("场景","比较","正确算式","底模","v23 triad","起点","plain","guard"),strict=True):
        text(x,215,t,17,muted,True)
    for j,q in enumerate(focus["v23_losses"]):
        y = 229+39*j
        if j%2:
            box(30,y,1120,38,"#f6f8fb")
        text(cols[0],y+25,f'{q["scene"]:02}',18,ink,True)
        text(cols[1],y+25,ROLES[q["role"]])
        high,low = q["operands"]
        text(cols[2],y+25,f'{high} − {low} = {q["expected"]} {q["unit"]}',18)
        for x,m in zip(cols[3:],("base","triad","parent","plain","guard"),strict=True):
            a = q["answers"][m]
            value = a["observed"] if type(a["observed"]) is int and a["unit_correct"] else "—"
            ok = a["status"]=="correct"
            if m=="guard":
                box(x-44,y+3,88,32,key["gained" if ok else "lost"][1])
            text(x,y+26,value,20,green if ok else red,True)

    text(30,471,"guard 在全部 48 题上的变化",22,ink,True,"start")
    text(1150,470,"每列一张图，每格一道直接求差题。两组使用相同题目。",16,muted,False,"end")
    for j,step in enumerate((10,20)):
        x = 242+460*j
        box(x,493,448,35,"#eaf1f8")
        text(x+224,517,f"刻度 {step}   ·   24 题",17,ink,True)
    for scene in SCENES:
        x = 242+56*(scene-1)+12*(scene>8)
        text(x+26,555,f"{scene:02}",17,muted,True)
    text(194,555,"场景",16,muted,True)
    for j,(m,title) in enumerate((("base","对比底模"),("parent","对比起点"))):
        delta = totals["changes"][m+"_to_guard"]
        status = {i:k for k in key for i in delta[k+"_ids"]}
        check(len(status)==48, "missing chart tiles")
        y = 566+133*j
        text(30,y+25,title,19,ink,True,"start")
        text(30,y+58,f'保住 {delta["kept"]}   救回 {delta["gained"]}',16,muted,False,"start")
        text(30,y+89,f'新错 {delta["lost"]}   仍错 {delta["missed"]}',16,muted,False,"start")
        for n,role in enumerate(GAPS):
            top = y+37*n
            text(194,top+22,ROLES[role],16,muted,True)
            for chart in data["scenes"]["labels"]:
                number,case = chart["scene"],chart["ids"][role]
                x = 242+56*(number-1)+12*(number>8)
                state = status[case]
                label,bg,fg = key[state]
                svg.append(f'<g><title>{escape(case)} · {title} · {label}</title>')
                box(x,top,52,33,bg)
                text(x+26,top+22,label,16,fg,True)
                svg.append("</g>")
    box(30,831,1120,42,"#f0f5fa")
    text(47,858,"起点为 v21 late。按格式化后的答案和单位严格计分，未用读数重算答案。旧题结果不参与选型或发布判定。",
         16,muted,False,"start")
    svg.append("</g></svg>")
    payload = ("\n".join(svg)+"\n").encode("utf8")
    ET.fromstring(payload)
    return payload


def audit(root,replay):
    from train_guard_v24 import development

    result, rows = report(root,development(root,True))
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows),"seen.svg":plot(result)},replay)
    for name in ("all","step_10","step_20"):
        part = result["annotated"][name]
        print(name,part["correct"],"guard recovered",part["recovered_ids"]["guard"],
              "new losses vs base",part["new_losses_vs_base"]["guard"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
