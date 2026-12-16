"""Generate the paired transitions and scene deltas using only checked v12 answers."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from score_origin_v13 import archive, check, seen

INK,MUTED = "#12344b","#476377"
TEAL,AMBER,BLUE = "#096450","#8c4227","#285786"
GOOD,BAD,NEUTRAL = "#d2f1e5","#fce2d3","#e8eef5"


def render(matched):
    total = matched["all"]
    old,new = (total["errors"][arm] for arm in ("both","restart"))
    recovery = total["from_top_five"]
    former = recovery["corrected"],recovery["other_wrong"],recovery["still_top_five"]
    correct = total["correct"]
    check(sum(former)==old["in_top_five"] and new["in_top_five"]==former[2]+total["new_top_five"],
          "invalid transition counts")
    svg = ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","viewBox":"0 0 1040 528",
                            "width":"1040","height":"528","role":"img","aria-labelledby":"title desc"})
    ET.SubElement(svg,"title",id="title").text = "更换训练起点后，哪些差值题改对了？"
    ET.SubElement(svg,"desc",id="desc").text = (
        f"此前落在五个高频数字上的错答中，{former[0]} 道变为正确，{former[1]} 道变为其他错误，"
        f"{former[2]} 道仍错在这五个数字上。下方按同一数列合并两种标注图。")
    body = ET.SubElement(svg,"g",{"font-family":"Microsoft YaHei, Noto Sans CJK SC, sans-serif"})

    def rect(x,y,w,h,color):
        ET.SubElement(body,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=color,rx="5")

    def text(x,y,label,size=17,color=INK,bold=False,center=False):
        ET.SubElement(body,"text",{"x":str(x),"y":str(y),"fill":color,"font-size":str(size),
                     "font-weight":"700" if bold else "400","text-anchor":"middle" if center else "start"}).text=str(label)

    rect(0,0,1040,528,"#f9fbfd")
    text(28,40,"换训练起点后，哪些差值题改对了？",25,INK,True)
    text(28,75,f"同一批已见图，直接作答   {correct['both']}/96  →  {correct['restart']}/96",18,MUTED)
    text(770,42,f"改对 {total['gained']} 题",20,TEAL,True)
    text(903,42,f"改错 {total['lost']} 题",20,AMBER,True)
    text(28,121,f"旧模型有 {sum(former)} 道错答落在 20、4、9、40、10 上。换起点后，这些题的去向如下。",18,INK,True)
    x = 28
    for n,name,bg,fg in zip(former,("改对","改成其他错误答案","仍错在五个数字上"),
                             (GOOD,BAD,NEUTRAL),(TEAL,AMBER,BLUE),strict=True):
        width = 972*n/sum(former)
        rect(x,140,width,54,bg)
        text(x+width/2,174,f"{name}   {n}",17,fg,True,True)
        x += width+6
    text(28,226,f"原先其余错题中另有 {total['gained']-former[0]} 道改对。换起点后，新增落在五个数字上的错答为 {total['new_top_five']} 道。",16,MUTED)
    text(28,276,"每组数列净多答对几题",19,INK,True)
    for col in range(16):
        x = 160+54*col
        text(x+24,310,f"{col+1:02d}",16,MUTED,False,True)
    for i,(key,title) in enumerate((("axis","无标注"),("labels","有标注"),("all","合计"))):
        y = 322+44*i
        text(28,y+25,title,17,INK,i==2)
        delta = matched[key]["scene_net"]
        check(len(delta)==16 and sum(delta.values())==matched[key]["net"],"scene mismatch")
        for col in range(16):
            d = delta[str(col+1)]
            x = 160+54*col
            bg,fg = (GOOD,TEAL) if d>0 else (BAD,AMBER) if d<0 else (NEUTRAL,MUTED)
            rect(x,y,48,37,bg)
            text(x+24,y+25,f"{d:+d}" if d else "0",17,fg,True,True)
    text(28,492,"每组有两张图，每张图问三个差值。正数表示净增，负数表示净减，合计持平也可能有题目改错。",16,MUTED)
    return ET.tostring(svg,encoding="utf-8")+b"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    result = render(seen(args.root,True)["matched"])
    ET.fromstring(result)
    archive(args.root/"scores",{"transitions.svg":result},args.replay)
