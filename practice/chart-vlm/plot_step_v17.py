"""Render all paired free answers, distinguishing correct levels from correct changes."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from build_step_v17 import check, load, read, sha
from score_response_v4 import archive
from score_step_v17 import groups, MODELS, summarize


def pair(a,b):
    if a["status"]==b["status"]=="correct":
        return "exact"
    if any(not x["unit_correct"] or type(x["observed"]) is not int for x in (a,b)):
        return "invalid"
    if a["observed"]==b["observed"]:
        return "same"
    return "step" if b["observed"]-a["observed"]==1 else "other"


def render(rows,report):
    blocks = groups(rows)
    expected = summarize(rows)
    check(all(report[k]==obj for k,obj in expected.items()),"scores disagree")
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1000",height="644",
                      viewBox="0 0 1000 644",role="img")
    ET.SubElement(root,"title").text = "12 个新场景中的相邻差值问答"
    ET.SubElement(root,"desc").text = "每格依次列出真值为 9 和 10 时的原始回答。分开统计全部正确与回答刚好增加一。"

    def rect(x,y,w,h,fill):
        ET.SubElement(root,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx="4",fill=fill)

    def text(x,y,content,size=16,ink="#173344",weight=400,anchor="middle"):
        node = ET.SubElement(root,"text",x=str(x),y=str(y),fill=ink)
        node.set("text-anchor",anchor)
        node.set("font-family","Microsoft YaHei, Noto Sans CJK SC, sans-serif")
        node.set("font-size",str(size))
        node.set("font-weight",str(weight))
        node.text = str(content)

    palette = {"exact":("#CCF1E4","#075A45"),"same":("#EEF1F5","#455667"),
               "step":("#DBEBFE","#184A85"),"other":("#FFEAD9","#984317"),
               "invalid":("#F7DFE7","#96264D")}
    rect(0,0,1000,644,"#FFFFFF")
    text(23,35,"目标点移动一个单位，直接回答怎样变化",23,weight=700,anchor="start")
    text(977,34,"v17   /   12 组训练外数列",15,"#4C6371",anchor="end")
    text(24,64,"每格从左到右依次是真值 9、10 时的回答。高点上移或低点下移，另四点保持不变。",16,
         "#425B70",anchor="start")
    for x,title in ((44,"图号"),(127,"移动点")):
        text(x,123,title,16,weight=600)
    for col,(view,labels,title) in enumerate((("axis",False,"无标注"),("labels",True,"全标注"))):
        start = 190+col*402
        rect(start,78,390,28,"#17384E")
        text(start+195,98,title,16,"#FFFFFF",600)
        for j,(arm,heading) in enumerate(zip(MODELS,("v8 起点","重复组","配对组"),strict=True)):
            x = start+j*131
            text(x+64,128,heading,15,weight=600)
            raw = report["arms"][arm]["raw"][view]["direct"]
            for i in range(1,13):
                a,b = (blocks[i,labels,g]["diff"] for g in (9,10))
                y = 137+(i-1)*32
                if col==j==0:
                    text(44,y+20,f"{i:02d}",15)
                    index = int(a["moving"]=="low")
                    text(127,y+20,("低点 " if index else "高点 ")+("−1" if index else "+1"),15)
                first,second = a["outputs"][arm]["raw"],b["outputs"][arm]["raw"]
                kind = pair(first,second)
                check((kind=="exact")== (i in raw["exact"]["ids"]),"pair disagreement")
                check((kind in ("exact","step"))==(i in raw["delta"]["ids"]),"step disagreement")
                bg,ink = palette[kind]
                rect(x,y,128,29,bg)
                text(x+64,y+21,"无效" if kind=="invalid" else
                     f'{first["observed"]} → {second["observed"]}',17,ink,600 if kind=="exact" else 400)
            text(x+64,547,f'{raw["exact"]["count"]}/12',17,weight=600)
            text(x+64,575,f'{raw["delta"]["count"]}/12',17,weight=600)
    text(24,547,"两题都对",16,weight=600,anchor="start")
    text(24,575,"回答增加 1",16,weight=600,anchor="start")
    for x,k,label in ((24,"exact","两题都对"),(214,"step","增加 1 但答值偏移"),(490,"same","答案不变"),
                      (670,"other","其他变化"),(856,"invalid","无效")):
        bg,ink = palette[k]
        rect(x,604,20,16,bg)
        text(x+29,618,label,15,ink,anchor="start")
    data = ET.tostring(root,encoding="utf-8")+b"\n"
    ET.fromstring(data)
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    folder = args.root/"scores"
    report = load(folder/"probe.json")
    check(report["dev"]==sha(folder/"dev.json"),"wrong development")
    content = render(read(folder/"probe.jsonl"),report)
    archive(folder,{"steps.svg":content},args.replay)
    print("step comparison",len(content))
