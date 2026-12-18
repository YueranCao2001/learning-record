"""v34 colour pairs. Diagnose independent readings without replacing any direct answer."""
import argparse
from itertools import combinations
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from audit_palette_v28 import pair, counts as colour_counts
from score_shift_v31 import ROLES, answer, delta
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, check, encode, lines, load,
                                 read_cases, read_run, sha)

ARMS = ("parent", "direct", "joint")
VIEWS = ("a", "b")
REGIMES = ("short", "half", "tick", "multi")
PANELS = {"fit": ("manifest", "train"), "probe": ("probe", "diagnostic")}
PLAN = P/"paired-plan-v34.json"
PARENT = P/"results/2026-12-17/borrow-v33/scores/regression.json"
PIN = "b2ac0dcb33eac673708222e94d6fe9a424c48af2c504765cb0ef28b181438d5a"


def identities(root, dev, meta):
    check(sha(REFERENCE)==REF_SHA and sha(PARENT)==PIN and dev["plan"]==sha(PLAN)
          and encode(dev)==(root/"scores/dev.json").read_bytes(), "model, plan or development drift")
    plan, adapters = load(PLAN), dev["adapters"]
    check(plan["candidate"]==dev["candidate"]=="joint" and plan["arms"]==list(ARMS[1:])
          and set(adapters)==set(ARMS) and adapters["parent"]==plan["parent"]==load(PARENT)["adapter"],
          "wrong candidate or parent")
    check(all(meta[k]==plan[k] for k in ("manifest","probe")) and
          plan["audit"]==sha(root/"data/audit.json"), "unregistered panel")
    for hashes in adapters.values():
        check(set(hashes)=={"adapter_config.json","adapter_model.safetensors"} and
              all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), "invalid adapter hashes")
    check(len({h["adapter_model.safetensors"] for h in adapters.values()})==3, "duplicate weights")
    for arm in ARMS[1:]:
        path = root/"train"/arm/"train-receipt.json"
        r = load(path)
        check(sha(path)==dev["receipts"][arm] and r["arm"]==arm and r["parent"]==adapters["parent"]
              and r["artifact_sha256"]==adapters[arm] and r["manifest_sha256"]==meta["manifest"]
              and r["training_cases"]==(64 if arm=="direct" else 192)
              and r["plan"]==dev["plan"] and r["steps"]==96, "training receipt drift")
    return adapters


def disjoint(train, probe):
    """The same read prompt can recur with a different gold value, never the same target pair."""
    for key in ("case_id", "image_id", "image_sha256"):
        check(not {q[key] for q in train} & {q[key] for q in probe}, "training image or ID reuse")
    for left,right in ((train,probe),(probe,train)):
        diffs = [q for q in left if q["role"]=="diff"]
        check(not {q["question"] for q in diffs} & {q["question"] for q in right if q["role"]=="diff"},
              "difference prompt reuse")
        seen = {frozenset(p) for q in right if q["role"]=="diff" for p in combinations(q["values"],2)}
        check(not {frozenset(q["operands"]) for q in diffs} & seen, "target co-occurs across panels")


def records(rows):
    """Validate the scene, image and task joins before reducing three independent answers."""
    check(rows and len(rows)%6==0 and len({q["case_id"] for q in rows})==len(rows)
          and all(len({q[k] for q in rows})==len(rows)//3 for k in ("image_id","image_sha256")),
          "incomplete or duplicated chart")
    fixed = ("scene","split","values","source_group","chart_type","tick_step","top_tick","regime","unit")
    images = []
    for offset in range(0,len(rows),6):
        group = rows[offset:offset+6]
        ref = group[0]
        check(ref["scene"]==offset//6+1 and type(ref["scene"]) is int and
              ref["regime"] in REGIMES and ref["chart_type"] in ("bar","line") and
              ref["tick_step"] in (10,20) and group[3]["color"]!=ref["color"], "scene or palette drift")
        high,low = ref["operands"]
        checks = {"diff":high-low, "high":high, "low":low}
        check(high>low and len(ref["indices"])==2 and all(type(i) is int and 0<=i<len(ref["values"])
              for i in ref["indices"]) and [ref["values"][i] for i in ref["indices"]]==[high,low],
              "bad target pair")
        for view,trio in zip(VIEWS,(group[:3],group[3:]),strict=True):
            chart = dict(zip(ROLES,trio,strict=True))
            d = chart["diff"]
            check(all(d[k]==ref[k] for k in ("operands","indices","operand_labels")),
                  "colour changed the target")
            for i,(role,q) in enumerate(chart.items()):
                check(q["role"]==role and q["view"]==view and q["value_labels"] is False and
                      all(q[k]==ref[k] for k in fixed) and q["question"]==group[i]["question"] and
                      q["task"]==("difference" if role=="diff" else "read") and
                      type(q["expected"]) is int and q["expected"]==checks[role], "unmatched question")
                check(all(q[k]==d[k] for k in ("image_id","image_sha256","image_path","color")) and
                      set(q["outputs"])==set(ARMS), "wrong image or model")
                if i:
                    check(type(q["point"]) is int and q["point"]==d["indices"][i-1] and
                          q["read_label"]==d["operand_labels"][i-1], "wrong endpoint")
            item = dict(d, ids={k:q["case_id"] for k,q in chart.items()}, outputs={})
            for arm in ARMS:
                out = answer(chart,{k:q["outputs"][arm] for k,q in chart.items()})
                a,b = out["values"]["diff"],out["manual"]
                out["residual"] = None if a is None or b is None else a-b
                item["outputs"][arm] = out
            images.append(item)
    return images


def compare(images, scenes, left, right):
    def move(field, subset=images):
        return delta(*({q["case_id"]:q["outputs"][m][field] for q in subset} for m in (left,right)))
    # Holding the image set fixed prevents improved read coverage from changing the denominator.
    common = [q for q in images if all(q["outputs"][m]["both_reads"] for m in (left,right))]
    moves = {k:move(k) for k in ("direct_correct","both_reads","all_three","manual_correct")}
    moves["direct_common_reads"] = move("direct_correct",common)
    moves["both_correct"] = delta(*({s["scene"]:s[m]["status"]=="both_correct" for s in scenes}
                                    for m in (left,right)))
    moves["read_correct"] = delta(*({q["ids"][k]:q["outputs"][m]["correct"][k]
                                    for q in images for k in ("high","low")} for m in (left,right)))
    for k in ("wrong_despite_reads","cancellation"):
        before,after = ({q["case_id"] for q in images if q["outputs"][m][k]} for m in (left,right))
        moves[k] = dict(new=sorted(after-before), absent=sorted(before-after), persisted=sorted(before&after))
    moves["wrong_despite_reads"]["absent_by_lost_reads"] = [q["case_id"] for q in images
            if q["outputs"][left]["wrong_despite_reads"] and not q["outputs"][right]["both_reads"]]
    return moves


def counts(scenes):
    images = [q for s in scenes for q in s["images"]]
    models = {}
    for m in ARMS:
        out = [q["outputs"][m] for q in images]
        row = colour_counts(scenes,m)
        row.update({k:sum(o[k] for o in out) for k in ("all_three","cancellation","manual_only",
                                                        "direct_only","high_correct","low_correct")})
        row.update(images=len(images), read_questions=2*len(images), read_correct=row["endpoint_correct"],
                   wrong_unit=sum(len(o["wrong_unit"]) for o in out), invalid=sum(len(o["invalid"]) for o in out),
                   same_direct=row["both_correct"]+row["stable_wrong"],
                   usable_colour_pairs=row["both_correct"]+row["stable_wrong"]+row["changed_numbers"],
                   same_reads=sum(s[m]["same_reads"] is True for s in scenes),
                   both_all_three=sum(all(s[m][v]["all_three"] for v in VIEWS) for s in scenes),
                   raw_direct_correct=sum(o["scores"]["diff"]["raw"]["status"]=="correct" for o in out),
                   wrong_given_reads=row["wrong_despite_reads"]/row["both_reads"] if row["both_reads"] else None)
        check(row["both_reads"]==row["all_three"]+row["wrong_despite_reads"]
              and row["manual_correct"]==row["both_reads"]+row["cancellation"]
              and row["direct_correct"]==2*row["both_correct"]+row["flips"], "inconsistent counts")
        models[m] = row
    moves = {a+"_to_"+b:compare(images,scenes,a,b) for a,b in combinations(ARMS,2)}
    common = [q for q in images if all(q["outputs"][m]["both_reads"] for m in ARMS)]
    flags = {m:{q["case_id"]:q["outputs"][m]["direct_correct"] for q in common} for m in ARMS}
    fixed = dict(n=len(common),ids=[q["case_id"] for q in common],
                 direct_correct={m:sum(v.values()) for m,v in flags.items()},
                 comparisons={a+"_to_"+b:delta(flags[a],flags[b]) for a,b in combinations(ARMS,2)})
    return dict(n=len(scenes),images=len(images),models=models,comparisons=moves,common_reads=fixed)


def summarize(rows):
    images = records(rows)
    scenes,details = [],[]
    for a,b in zip(images[::2],images[1::2],strict=True):
        info = {k:a[k] for k in ("scene","regime","tick_step","chart_type","operands","expected","unit")}
        joined = dict(info,images=[a,b])
        info["ids"] = [a["case_id"],b["case_id"]]
        for m in ARMS:
            p = joined[m] = pair(a["outputs"][m],b["outputs"][m])
            info[m] = {k:v for k,v in p.items() if k not in VIEWS}
            for view in VIEWS:
                info[m][view] = {k:p[view][k] for k in ("values","both_reads","direct_correct","cancellation")}
        scenes.append(joined)
        details.append(info)
    result = dict(scenes=details)
    for name,key,values in (("groups","regime",REGIMES),("tick_step","tick_step",(10,20)),
                            ("chart_type","chart_type",("bar","line"))):
        result[name] = {str(v):counts([s for s in scenes if s[key]==v]) for v in values}
        check(sum(g["n"] for g in result[name].values())==len(scenes),"unmatched stratum")
    result["groups"]["all"] = counts(scenes)
    return result,images


def svg(report):
    panels = report["panels"]
    scenes = panels["probe"]["scenes"]
    height = 482+30*len(scenes)
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="840",height=str(height),
                      viewBox=f"0 0 840 {height}",role="img")
    ET.SubElement(root,"title").text = "v34 无标注图的独立读数与直接求差"
    ET.SubElement(root,"desc").text = "上表比较三组模型的诊断与回放结果。下表逐场景显示两种配色的直答，标出两端都读对仍算错的图。"
    g = ET.SubElement(root,"g",{"font-family":"Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ink,muted,green,red = "#153047","#445D73","#065D50","#A3311A"
    def box(x,y,w,h,fill):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=fill,rx="4")
    def text(x,y,v,size=15,color=ink,bold=False,anchor="middle"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"font-size":str(size),"fill":color,
                      "font-weight":"700" if bold else "400","text-anchor":anchor}).text = str(v)
    box(0,0,840,height,"#FFFFFF")
    text(24,40,"两端都读对了，差值还会答错吗？",24,ink,True,"start")
    text(816,40,"v34  /  无标注图",15,muted,False,"end")
    text(24,71,"每张图分三次独立提问。读对仍错的分母只含该模型两端都读对的图。换色翻转表示仅一种配色答对差值。",
         14,muted,False,"start")
    cols = (76,175,276,391,515,635,751)
    names = ("起点","仅直答","联合")
    box(20,90,800,32,ink)
    for x,t in zip(cols,("数据","模型","差值答对","端点答对","读对仍错","两色都对","换色翻转"),strict=True):
        text(x,112,t,14,"white",True)
    for j,(panel,title) in enumerate((("probe","未见诊断"),("fit","训练回放"))):
        stats = panels[panel]["groups"]["all"]
        for i,m in enumerate(ARMS):
            d = stats["models"][m]
            n,k = stats["n"],stats["images"]
            y = 146+j*110+i*34
            if i==2:
                box(20,y-22,800,32,"#E3F3EF")
            elif not i:
                box(20,y-22,800,32,"#F1F5F9")
            vals = (title if i==1 else "",names[i],f'{d["direct_correct"]}/{k}',f'{d["read_correct"]}/{2*k}',
                    f'{d["wrong_despite_reads"]}/{d["both_reads"]}' if d["both_reads"] else "—",
                    f'{d["both_correct"]}/{n}',f'{d["flips"]}/{n}')
            for x,v in zip(cols,vals,strict=True):
                text(x,y,v,15,green if i==2 else ink,i==2)
    text(24,375,"未见诊断图的每次直答",19,ink,True,"start")
    text(816,375,"每组左侧为 A 色，右侧为 B 色",14,muted,False,"end")
    box(20,389,800,30,ink)
    for x,t in zip((58,178,358,540,722),("场景","真值","起点","仅直答","联合"),strict=True):
        text(x,410,t,14,"white",True)
    for i,s in enumerate(scenes):
        y = 440+i*30
        if i%2==0:
            box(20,y-21,800,29,"#F1F5F9")
        text(58,y,f'{s["scene"]:02d}',14,muted)
        h,l = s["operands"]
        text(178,y,f'{h} − {l} = {s["expected"]}',14,ink,True)
        for m,x in zip(ARMS,(358,540,722),strict=True):
            for v,mid in zip(VIEWS,(x-41,x+41),strict=True):
                q = s[m][v]
                num = q["values"]["diff"]
                ok = q["direct_correct"]
                check(ok==(num==s["expected"]),"inconsistent direct answer")
                conflict = q["both_reads"] and not ok
                if conflict:
                    box(mid-38,y-19,76,25,"#FCE0D8")
                suffix = "✓" if ok else "!" if conflict else "×"
                text(mid,y,("—" if num is None else str(num))+" "+suffix,15,green if ok else red,True)
    text(24,height-27,"✓ 直接答对      × 直接答错且端点未全对      ! 两端都读对仍答错      — 无有效值或无分母",
         14,muted,False,"start")
    return ET.tostring(root,encoding="utf-8")+b"\n"


def score(root, replay):
    from build_paired_v34 import build
    from train_paired_v34 import development
    train,probe,meta = build(root)
    data,folder = root/"data",root/"scores"
    check((data/"audit.json").read_bytes()==encode(meta),"data audit drift")
    disjoint(train,probe)
    dev = development(root,True)
    adapters = identities(root,dev,meta)
    panels,runs,items = {},{},[]
    for label,source in zip(PANELS,(train,probe),strict=True):
        key,split = PANELS[label]
        path = data/(key+".jsonl")
        cases = read_cases(path)
        check(list(cases.values())==source and sha(path)==meta[key] and lines(source)==path.read_bytes()
              and all(q["split"]==split for q in source), "manifest or split drift")
        runs[label],scores = {},{}
        for m in ARMS:
            scores[m],layout,runs[label][m] = read_run(root/label/m,cases,load(REFERENCE),adapters[m],path)
            if m=="parent":
                reference = layout
            check(list(scores[m])==list(cases)==list(layout) and layout==reference, "answer or prompt drift")
        lengths = list(reference.values())
        check(all(lengths[i:i+3]==lengths[i+3:i+6] for i in range(0,len(lengths),6)), "colour prompt drift")
        rows = [dict(q,panel=label,outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
        panels[label],images = summarize(rows)
        items.extend(images)
    report = dict(scope="Post-training diagnostic only. No selection, substitution or transfer decision.",
                  definitions=dict(n="Scenes, each observed twice. Three independent prompts per image.",
                      strict="Formatted integer and unit. Invalid responses stay in denominators.",
                      wrong_given_reads="Wrong direct / both endpoints correct, null if no eligible images.",
                      direct_common_reads="Direct comparison restricted to images with both endpoints correct for both arms.",
                      common_reads="Direct comparison on the intersection of correct endpoint pairs for all three arms.",
                      cancellation="Equal nonzero signed read errors yield a correct subtraction.",
                      residual="Direct minus the difference of readings. Unusable if any value is invalid.",
                      ids="Image metrics use the direct case ID. Read metrics use read IDs. Colour pairs use scene numbers."),
                  parent=PIN,reference=REF_SHA,dev=sha(folder/"dev.json"),plan=dev["plan"],audit=sha(data/"audit.json"),
                  manifests={k:meta[v[0]] for k,v in PANELS.items()},script=sha(Path(__file__)),
                  helpers={k:sha(P/k) for k in ("score_shift_v31.py","audit_palette_v28.py","score_offgrid_difference.py")},
                  adapters=adapters,receipts=dev["receipts"],runs=runs,panels=panels)
    archive(folder,{"paired.json":encode(report),"paired.jsonl":lines(items),"paired.svg":svg(report)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = score(args.root,args.replay)
    for label,panel in report["panels"].items():
        for m,d in panel["groups"]["all"]["models"].items():
            print(label,m,"direct",d["direct_correct"],"/",d["images"],
                  "wrong despite reads",d["wrong_despite_reads"],"/",d["both_reads"],
                  "both colours",d["both_correct"],"/",d["n"])
