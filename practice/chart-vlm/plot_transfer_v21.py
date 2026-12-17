"""Draw per-question strict correctness and answers from the registered transfer scores."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

from score_response_v4 import archive, check, load, read
from transfer_layout_v19 import summarize

ROLES = ("hl","hm","ml","h","m","l")
LABELS = ("高−低","高−中","中−低","高点","中点","低点")


def plot(report, rows):
    arm = report["candidate"]
    check(arm in ("pair","late"), "unknown candidate")
    for k,v in summarize(rows,arm).items():
        check(v == report[k], "score drift")
    by_id = {(q["scene"],q["value_labels"],q["role"]):q for q in rows}
    check(len(by_id)==192, "grid coverage")
    version = "v20" if arm=="pair" else "v21"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1264 1364" width="1264" height="1364" role="img">',
             '<title>迁移题逐项答案</title>',
             '<desc>按场景排列。每格从左到右为真值、底模、候选。标记改对、改错和双方都答错的题。</desc>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def rect(x,y,w,h,fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>')

    def text(x,y,s,size=16,color="#182d41",weight=400,anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')

    rect(0,0,1264,1364,"#f6f8fb")
    text(35,45,"中文图表  /  "+version+"   新数列迁移",28,weight=700,anchor="start")
    text(35,79,"每格依次为 真值  /  底模  /  候选     ·     逐题按格式对齐后严格判定",17,anchor="start")
    palette = {(False,True):"#c3f0df",(True,False):"#ffd9c4",
               (False,False):"#e0e5ee",(True,True):"#ffffff"}
    for i,(key,name) in enumerate(zip(palette,("改对","改错","均错","均对"))):
        x = 841+96*i
        rect(x,48,22,22,palette[key])
        text(x+30,66,name,16,anchor="start")
    for labels, top in ((False,108),(True,718)):
        title = "全标注" if labels else "无标注"
        subset = [q for q in rows if q["value_labels"]==labels]
        def pair(task):
            return " → ".join(str(sum(q["task"]==task and
                        q["outputs"][m]["formatted"]["status"]=="correct" for q in subset))
                        for m in ("base",arm))
        text(35,top+22,title,21,weight=700,anchor="start")
        text(175,top+22,"直接求差   "+pair("difference")+"    /  48",18,weight=600,anchor="start")
        text(700,top+22,"独立读数   "+pair("read")+"    /  48",18,weight=600,anchor="start")
        text(67,top+55,"场景",16,weight=600)
        for col,label in enumerate(LABELS):
            text(205+184*col+(12 if col>=3 else 0),top+55,label,16,weight=600)
        for scene in range(1,17):
            y=top+65+scene*32-32
            text(67,y+21,f"{scene:02}",16,"#476079",600)
            for col,role in enumerate(ROLES):
                q=by_id[scene,labels,role]
                x=116+184*col+(12 if col>=3 else 0)
                a,b=(q["outputs"][m]["formatted"] for m in ("base",arm))
                status=(a["status"]=="correct",b["status"]=="correct")
                rect(x,y,178,29,palette[status])
                answers=[str(z["observed"]) if type(z["observed"]) is int and z["unit_correct"]
                         else "×" for z in (a,b)]
                text(x+89,y+21,"  /  ".join([str(q["expected"]),*answers]),16,
                     "#182d41",600 if status[0]!=status[1] else 400)
    text(35,1340,"每个场景使用相同数列，两个版本只改变标注。× 表示未取得带正确单位的整数。",15,
         "#476079",anchor="start")
    parts.append("</g></svg>")
    svg=("\n".join(parts)+"\n").encode("utf8")
    ET.fromstring(svg)
    return svg


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    folder=args.root/"scores"
    picture=plot(load(folder/"transfer.json"),read(folder/"transfer.jsonl"))
    archive(folder,{"answers.svg":picture},args.replay)
