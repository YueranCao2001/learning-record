"""Render every raw answer in the held-out paired diagnosis, keeping the original order."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from build_dual_v15 import check, read
from score_dual_v15 import MODELS, groups, score
from score_response_v4 import archive

INK = "#163044"
DIM = "#4f6477"
OK = "#08624c"
NO = "#8b3d20"


def render(rows,report):
    matrix = groups(rows)["all"]
    svg = ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","viewBox":"0 0 1110 924",
                            "width":"1110","height":"924","role":"img","aria-labelledby":"title desc"})
    ET.SubElement(svg,"title",id="title").text = "交换两个低点后，答案能否跟着变？"
    ET.SubElement(svg,"desc",id="desc").text = (
        "8 组新数列各含无标注和有标注两行。三份权重的原始回答从左至右均为原图的两问，随后是交换后的两问。"
        "每行期望 9、10、10、9。末尾给出四问全对的行数。")
    g = ET.SubElement(svg,"g",{"font-family":"Microsoft YaHei, Noto Sans CJK SC, sans-serif"})

    def rect(x,y,w,h,color,r=0):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=color,rx=str(r))

    def text(x,y,label,size=16,color=INK,bold=False,align="middle"):
        ET.SubElement(g,"text",{"x":str(x),"y":str(y),"fill":color,"font-size":str(size),
                                "font-weight":"700" if bold else "400","text-anchor":align}).text=str(label)

    rect(0,0,1110,924,"#ffffff")
    text(32,48,"交换两个低点后，答案能否跟着变？",29,INK,True,"start")
    text(32,82,"同一行的两道问题各问两遍。只交换低点的高度，类别名称和问句保持不变。",17,DIM,False,"start")
    for i,(label,bg,fg) in enumerate([("严格正确","#d6f1e7",OK),("回答错误","#ffe4d6",NO)]):
        x = 844+i*124
        rect(x,34,19,19,bg,4)
        text(x+26,50,label,16,fg,True,"start")
    rect(24,108,1062,95,"#edf3f7",9)
    text(60,161,"组别",15,DIM,True)
    text(136,161,"图形",15,DIM,True)
    text(218,161,"数值标注",15,DIM,True)
    starts = (279,553,827)
    offsets = (0,58,130,188)
    for start,name in zip(starts,("v8 起点","重复一问","同图双问")):
        text(start+120,134,name,19,INK,True)
        text(start+55,160,"原图",15,DIM)
        text(start+185,160,"交换后",15,DIM)
        for dx,expected in zip(offsets,(9,10,10,9)):
            text(start+dx+26,187,expected,17,INK,True)
    passed = {k:[] for k in MODELS}
    for i,block in enumerate(matrix):
        y = 217+38*i+5*(i//2)
        q = block[0]
        if i%2==0:
            rect(24,y-5,1062,1,"#d0dee5")
            text(60,y+42,f'{q["series"]:02d}',18,INK,True)
            text(136,y+42,"柱状" if q["chart_type"]=="bar" else "折线",16,DIM)
        text(218,y+22,"有" if q["value_labels"] else "无",16,INK)
        for arm,start in zip(MODELS,starts):
            correct = 0
            for dx,r in zip(offsets,block):
                item = r["outputs"][arm]["raw"]
                ok = item["status"]=="correct"
                correct += int(ok)
                rect(start+dx,y,52,31,"#d6f1e7" if ok else "#ffe4d6",5)
                answer = item["observed"]
                text(start+dx+26,y+22,answer if answer is not None else "×",17,OK if ok else NO,True)
            if correct==4:
                passed[arm].append(q["scene"])
    rect(24,866,1062,46,INK,7)
    text(43,896,"四问全对的行数",17,"white",True,"start")
    for arm,start in zip(MODELS,starts):
        check(passed[arm]==report["arms"][arm]["raw"]["all"]["scenes"]["ids"],"render mismatch")
        text(start+120,897,f"{len(passed[arm])} / 16",20,"white",True)
    return ET.tostring(svg,encoding="utf-8",xml_declaration=True)+b"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = score(args.root,True)
    folder = args.root/"scores"
    archive(folder,{"swaps.svg":render(read(folder/"probe.jsonl"),report)},args.replay)
