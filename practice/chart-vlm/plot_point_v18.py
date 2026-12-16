"""Render the moving endpoint's three actual readings and its paired accuracy."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from build_ratio_v14 import check, load, read, sha
from score_point_v18 import MODELS, OFFSETS, SCENES, groups, question, summarize
from score_response_v4 import archive

HEADINGS = {"local":"v8 起点", "difference":"差值监督", "point":"单点监督"}
PALETTE = {"correct":("#D5F2E4","#075A43"), "wrong":("#EDF1F6","#3F5064"),
           "invalid":("#FCE3D9","#8F341A")}


def cell(output):
    value = output["observed"]
    if not output["unit_correct"] or type(value) is not int:
        return (str(value) if type(value) is int else "—"), "invalid"
    return str(value), "correct" if output["status"]=="correct" else "wrong"


def render(rows,report):
    blocks = groups(rows)
    check(all(report[k]==v for k,v in summarize(rows).items()),"point scores disagree")
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",role="img",
                      width="900",height="710",viewBox="0 0 900 710")
    ET.SubElement(root,"title").text = "无标注图中，移动点的真实值与三组模型的单点回答"
    ET.SubElement(root,"desc").text = (
        "每组依次为初始、移动一个单位和移动五个单位的值。高点增加，低点减少。"
        "下方分别统计初始和移动后都回答正确的组数、回答变化量正确的组数。")

    def box(x,y,w,h,fill):
        ET.SubElement(root,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx="4",fill=fill)

    def text(x,y,label,size=16,color="#1A344B",weight=400,anchor="middle"):
        node = ET.SubElement(root,"text",x=str(x),y=str(y),fill=color)
        node.set("font-family","Microsoft YaHei, Noto Sans CJK SC, sans-serif")
        node.set("font-size",str(size))
        node.set("font-weight",str(weight))
        node.set("text-anchor",anchor)
        node.text = str(label)

    box(0,0,900,710,"#FFFFFF")
    text(18,32,"移动点的真实值与单点回答",23,weight=700,anchor="start")
    text(882,31,"v18  /  无标注图  /  16 个场景",15,"#425C74",anchor="end")
    text(18,59,"位移均相对原图，高点上移，低点下移。",15,"#425C74",anchor="start")
    for x,key,label in ((443,"correct","读对"),(560,"wrong","读错"),(681,"invalid","单位或格式无效")):
        bg,ink = PALETTE[key]
        box(x,46,18,15,bg)
        text(x+25,59,label,15,ink,anchor="start")
    for x,label in ((34,"图号"),(80,"移动点"),(125,"单位")):
        text(x,115,label,14,weight=600)
    centers = [238,424,610,796]
    for x,arm in zip(centers,(None,*MODELS),strict=True):
        box(x-88,74,176,28,"#E1EAF2" if arm is None else "#193E55")
        text(x,94,HEADINGS.get(arm,"真实值"),16,"#193E55" if arm is None else "#FFFFFF",600)
        for dx,label in zip((-59,0,59),("原图","移 1","移 5"),strict=True):
            text(x+dx,122,label,14,"#425C74")

    for i in SCENES:
        y = 130+28*(i-1)
        queries = [question(blocks[i,k],"moving") for k in OFFSETS]
        high = queries[0]["moving"]=="high"
        if i%2==0:
            box(14,y,312,26,"#F0F5F9")
        text(34,y+19,f"{i:02d}",15,"#506176")
        text(80,y+19,"高点 ↑" if high else "低点 ↓",14)
        text(125,y+19,queries[0]["unit"],14,"#506176")
        for dx,q in zip((-59,0,59),queries,strict=True):
            text(centers[0]+dx,y+19,q["expected"],16,weight=600)
            for x,arm in zip(centers[1:],MODELS,strict=True):
                value,kind = cell(q["outputs"][arm]["raw"])
                bg,ink = PALETTE[kind]
                box(x+dx-28,y,56,25,bg)
                text(x+dx,y+18,value,min(16,80/max(len(value),1)),ink,600 if kind=="correct" else 400)

    box(14,590,870,113,"#F1F6F9")
    text(28,614,"与原图配对，分母为 16 组",16,weight=600,anchor="start")
    text(28,643,"移动 1 个单位",16,weight=600,anchor="start")
    text(28,671,"移动 5 个单位",16,weight=600,anchor="start")
    for x,arm in zip(centers[1:],MODELS,strict=True):
        for dx,key,label in ((-44,"exact","两次都对"),(44,"delta","变化量对")):
            text(x+dx,614,label,15,"#425C74")
            for y,offset in ((643,1),(671,5)):
                counts = report["arms"][arm]["raw"][f"step{offset}"]["moving"][key]
                text(x+dx,y,f'{counts["count"]}/{counts["n"]}',17,
                     "#075A43" if key=="exact" else "#1A344B",600)
    text(28,694,"变化量对要求方向和幅度都正确，允许两次读数有相同偏差。",14,"#425C74",anchor="start")
    return ET.tostring(root,encoding="utf-8")+b"\n"


def plot(root,replay=False):
    folder = root/"scores"
    report = load(folder/"probe.json")
    check(report["dev"]==sha(folder/"dev.json") and report["manifest"]==sha(root/"data/probe.jsonl"),
          "point panel provenance changed")
    rows = read(folder/"probe.jsonl")
    source = [{k:v for k,v in q.items() if k!="outputs"} for q in rows]
    check(source==read(root/"data/probe.jsonl"),"point questions changed")
    content = render(rows,report)
    archive(folder,{"points.svg":content},replay)
    print("moving points",len(content))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    plot(args.root,args.replay)
