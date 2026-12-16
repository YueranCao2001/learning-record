"""Scene-by-scene comparison on the fixed difference questions, excluding all probes."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from build_density_v12 import check, read
from score_density_v12 import archive, score

INK, MUTED = "#163449", "#4b6375"
COLORS = {"+":("#c4ecde","#095e41"), "−":("#ffded0","#932f18"),
          "=":("#e5edf4","#29485f"), "×":("#f0f2f5","#647281")}
ROLES = ("hl","hm","ml")


def cell(row):
    a,b = [row["outputs"][arm] for arm in ("control","both")]
    for ans in (a,b):
        check(type(ans["correct"]) is bool and (not ans["correct"] or
              (ans["observed"],ans["observed_unit"])==(row["expected"],row["unit"])), "invalid score")
    sign = ("=" if b["correct"] else "−") if a["correct"] else ("+" if b["correct"] else "×")
    old,new = [str(x["observed"]) if type(x["observed"]) is int else "?" for x in (a,b)]
    return sign, old if old==new else old+" → "+new


def render(rows, effects):
    grouped = {(r["scene"],r["value_labels"],r["role"]):r for r in rows if r["task"]=="difference"}
    check(len(grouped)==96, "expected 96 differences")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="828" viewBox="0 0 1080 828" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">小于一格的训练题从 5 道增至 13 道，哪些直接答案变了？</title>',
           '<desc id="desc">每行同一组数列，左右两组只改变数值标注。加号为改对，负号为改错，'
           '等号为都对，叉号为都错。每格按对照组到候选组的顺序显示答值。</desc>',
           '<rect width="1080" height="828" fill="#fafbfd"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def rect(x,y,w,h,color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="4"/>')

    def text(x,y,s,size=16,color=INK,weight=400,align="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')

    text(20,34,"小于一格的训练题从 5 道增至 13 道，哪些直接答案变了？",23,INK,700,"start")
    text(20,63,"每行一组数列。箭头从对照组指向候选组，答值相同时只写一次。判分同时检查数值和单位。",
         16,MUTED,400,"start")
    for i,(sgn,label) in enumerate((("+","改对"),("−","改错"),("=","都对"),("×","都错"))):
        bg,fg = COLORS[sgn]
        rect(20+126*i,80,112,31,bg)
        text(76+126*i,102,sgn+"  "+label,16,fg,600)
    text(538,102,"高、中、低按读数排序。三列分别对应三个差值。",16,MUTED,400,"start")
    rect(20,125,292,34,"#dae7f2")
    text(166,148,"每格数值与正确差值",17,INK,600)
    for j,s in enumerate(("组","每格","高−低","高−中","中−低")):
        text([42,96,152,216,280][j],183,s,15,MUTED,600)
    for i in range(16):
        y = 195+37*i+(9 if i>=8 else 0)
        first = grouped[i+1,False,"hl"]
        text(42,y+21,f"{i+1:02d}",15,MUTED)
        text(96,y+21,first["tick_step"],15,MUTED)
        for j,role in enumerate(ROLES):
            a,b = [grouped[i+1,flag,role] for flag in (False,True)]
            check(a["expected"]==b["expected"] and a["tick_step"]==b["tick_step"],"unmatched charts")
            text(152+j*64,y+21,a["expected"],16,INK,600)

    for flag,x,name,group,color in ((False,326,"无标注","axis","#275473"),(True,700,"有标注","labels","#225957")):
        values = effects[group]["correct"]
        rect(x,125,360,34,color)
        text(x+180,148,f'{name}   {values["control"]}/48  →  {values["both"]}/48',17,"white",600)
        for j,(role,title) in enumerate(zip(ROLES,("高−低","高−中","中−低"),strict=True)):
            left = x+121*j
            text(left+59,183,title,15,MUTED,600)
            for i in range(16):
                y = 195+37*i+(9 if i>=8 else 0)
                sign,label = cell(grouped[i+1,flag,role])
                bg,fg = COLORS[sign]
                rect(left,y,118,32,bg)
                text(left+14,y+22,sign,17,fg,700)
                text(left+66,y+22,label,15 if len(label)<9 else 13,fg,600)
    text(20,814,"v12 · 同一训练预算的两组 LoRA 直接作答。基座与迁移门槛另列，图中不含单点补问。",15,MUTED,400,"start")
    svg.append("</g></svg>")
    content = ("\n".join(svg)+"\n").encode("utf8")
    ElementTree.fromstring(content)
    return content


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    stats = score(args.root,True)["effects"]
    path = args.root/"scores"
    archive(path,{"differences.svg":render(read(path/"panel.jsonl"),stats)},args.replay)
