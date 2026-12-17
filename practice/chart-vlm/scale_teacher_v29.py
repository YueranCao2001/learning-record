"""Post hoc gap-coverage audit. Preserve every original direct score and gate."""
import argparse
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from build_point_v18 import read
from transfer_layout_v19 import archive, check, encode, load, sha


def bins(q):
    gap,step = q["expected"],q["tick_step"]
    check(type(step) is int and step>0 and type(gap) is int and gap>0 and
          gap==q["operands"][0]-q["operands"][1],"invalid chart arithmetic")
    return dict(below_training_min=gap<20,at_least_20=gap>=20,sub_tick=gap<step,
                one_or_more=gap>=step,whole=gap%step==0,partial=gap%step!=0)


def error(q,m):
    result = q["outputs"][m]["formatted"]
    y = result["observed"]
    if type(y) is not int or result["unit_correct"] is not True:
        check(result["status"]!="correct","invalid strict flag")
        return "invalid"
    check((y==q["expected"])==(result["status"]=="correct"),"score changed")
    return "correct" if y==q["expected"] else "under" if y<q["expected"] else "over"


def stats(rows,training):
    check(len(rows)==len({q["case_id"] for q in rows})==48,"expected 48 direct answers")
    arms = list(rows[0]["outputs"])
    check(all(q["task"]=="difference" and set(q["outputs"])==set(arms) for q in rows),"task or arm drift")
    def group(part):
        answers = {}
        for m in arms:
            count = Counter(error(q,m) for q in part)
            answers[m] = {k:count[k] for k in ("under","correct","over","invalid")}
        return dict(n=len(part),series=len({r["scene"] for r in part}),models=answers)
    amounts = [q["expected"] for q in rows]
    pairs = [(q["tick_step"],q["expected"]) for q in rows]
    return dict(minimum=min(amounts),maximum=max(amounts),same_step_and_gap=sum(p in training for p in pairs),
                all=group(rows),**{k:group([q for q in rows if bins(q)[k]]) for k in bins(rows[0])})


def plot(info):
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="840",height="475",
                      viewBox="0 0 840 475",role="img")
    ET.SubElement(root,"title").text = "图表求差误差方向随差值范围变化"
    g = ET.SubElement(root,"g",{"font-family":"Microsoft YaHei, PingFang SC, sans-serif"})
    ink = "#172D46"
    def box(x,y,w,h,fill):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=fill)
    def label(x,y,words,sz=15,color=ink,bold=False,anchor="start"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"font-size":str(sz),"fill":color,
                      "font-weight":"700" if bold else "400","text-anchor":anchor}).text = str(words)
    box(0,0,840,475,"#FFFFFF")
    label(25,40,"同一个对齐模型，在哪些题上高估了差值？",24,bold=True)
    label(25,70,"每行均为 48 次直接求差。下方两行用同样的数列和问题，只改变是否显示数值。")
    palette = (("under","低估","#35628A"),("correct","答对","#147862"),
               ("over","高估","#B64A26"),("invalid","无效","#717985"))
    for i,(_,word,c) in enumerate(palette):
        x=455+94*i
        box(x,96,13,13,c)
        label(x+19,108,word,14)
    for i,(k,title) in enumerate((("training","训练图"),("pilot","旧诊断图"),
                                  ("axis","新图 · 无标注"),("labels","新图 · 全标注"))):
        panel = info[k]
        y = 133+i*66
        label(25,y+12,title,17,bold=True)
        label(25,y+35,f'差值 {panel["minimum"]} 至 {panel["maximum"]}',14,"#485C70")
        x = 203
        for choice,_,color in palette:
            count = panel["all"]["models"]["align"][choice]
            if count:
                w = 12.5*count
                box(x,y,w,38,color)
                label(x+w/2,y+25,count,15 if w>=25 else 12,"white",True,"middle")
                x += w
        check(x==803,"bar width")
    box(20,394,800,64,"#F0F5F8")
    first,axis = info["training"],info["axis"]
    label(34,419,f'小于一格的差值，训练图有 {first["sub_tick"]["n"]} 题，新图有 {axis["sub_tick"]["n"]} 题。',16,bold=True)
    label(34,445,"数值范围、提问方式和图表布局一起改变。此处比较错误分布，无法单独估计某一项的影响。",15)
    return ET.tostring(root,encoding="utf-8")+b"\n"


def audit(root,replay):
    folder = root/"scores"
    names = ("fit","paired","contrast")
    packs = {k:read(folder/(k+".jsonl")) for k in names}
    sections = dict(training=packs["fit"],pilot=packs["paired"],axis=packs["contrast"],labels=packs["contrast"])
    for k,cases in sections.items():
        sections[k] = [q for q in cases if q["task"]=="difference" and q["value_labels"]==(k=="labels")]
    for a,b in zip(sections["axis"],sections["labels"],strict=True):
        check(all(a[k]==b[k] for k in ("scene","role","operands","expected","tick_step","question")),
              "annotation pairing drift")
    pairs = {(q["tick_step"],q["expected"]) for q in sections["training"]}
    result = {k:stats(cases,pairs) for k,cases in sections.items()}
    check(result["training"]["minimum"]==20 and result["training"]["whole"]["n"]==48,
          "training range changed")
    for key,source in (("axis","axis"),("labels","labels")):
        primary = load(folder/"transfer.json")["metrics"][source]["formatted"]["correct"]
        check(all(result[key]["all"]["models"][m]["correct"]==v for m,v in primary.items()),
              "primary count changed")
    result.update(script=sha(Path(__file__)),inputs={k:sha(folder/(k+".jsonl")) for k in names},
                  scope="Post-hoc only. Gap groups overlap. Unit of count is a question, not independent charts.")
    archive(folder,{"scale.json":encode(result),"scale.svg":plot(result)},replay)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    result = audit(args.root,args.replay)
    for name in ("training","pilot","axis","labels"):
        print(name,result[name]["sub_tick"]["n"],result[name]["all"]["models"]["align"])
