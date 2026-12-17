"""Horizontal paired answer tables for the frozen v28 colour diagnostic."""
from html import escape
from xml.etree import ElementTree as ET

ARMS = ("parent","plain","palette")
NAMES = ("起点 digit","普通组 plain","配色组 palette")
KEY = {
    "both_correct": ("两色均对","#c9f2e5","#00594e"),
    "a_only": ("仅蓝对","#dbeafc","#164783"),
    "b_only": ("仅红对","#ffe0d3","#8e311d"),
    "stable_wrong": ("同值错","#edf1f6","#425977"),
    "changed_wrong": ("异值错","#ffefb8","#734900"),
    "unusable_wrong": ("双错含无效","#f3d9f2","#762b75"),
}


def plot(data):
    ink,muted,blue = "#122e45","#465f76","#174fa7"
    scenes,summary = data["scenes"],data["groups"]["all"]
    if [r["scene"] for r in scenes]!=list(range(1,25)):
        raise ValueError("expected 24 ordered scenes")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="1016" '
           'viewBox="0 0 1180 1016" role="img">',
           '<title>v28 同题换色复查</title>',
           '<desc>24 个场景，数字从左至右为蓝色和红色图的直接回答。'
           '下表分别列出读数、手算与直接答案的表现。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def box(x,y,w,h,color,r=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x,y,value,size=17,color=ink,bold=False,anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                   f'font-weight="{700 if bold else 500}">{escape(str(value))}</text>')

    box(0,0,1180,1016,"#ffffff",0)
    text(30,45,"同一道求差题，换色后还能答对吗？",30,ink,True,"start")
    text(1150,43,"v28   /   24 组已见题   ·   仅作诊断",18,muted,False,"end")
    text(30,83,"每格从左到右为蓝图、红图的直接答案。横线代表数字或单位无效。",17,muted,False,"start")
    primary = data["primary"]
    if summary["palette"]["both_correct"]-summary["plain"]["both_correct"]!=primary["net"]:
        raise ValueError("inconsistent primary delta")
    text(1150,83,f'两色均对   palette − plain    {primary["net"]:+d} 组',18,blue,True,"end")
    for j,(arm,name) in enumerate(zip(ARMS,NAMES,strict=True)):
        d = summary[arm]
        if any(d[k]!=sum(q[arm]["status"]==k for q in scenes) for k in KEY):
            raise ValueError("pair counts changed")
        x = 30+377*j
        box(x,104,366,84,ink if j==2 else "#eaf2fa")
        text(x+18,132,name,17,"#edf6ff" if j==2 else muted,True,"start")
        text(x+18,168,f'双对 {d["both_correct"]} / 24',22,"#9cf2d8" if j==2 else ink,True,"start")
        text(x+346,167,f'单色对 {d["flips"]} 组',17,"#ffffff" if j==2 else ink,True,"end")
    for j,(title,bg,fg) in enumerate(KEY.values()):
        x = 30+j*188
        box(x,208,169,33,bg)
        text(x+84,231,title,16,fg,True)
    for panel in range(2):
        x = 30+565*panel
        centers = (32,99,173,255,365,480)
        for dx,label in zip(centers,("场景","步长","真值","digit","plain","palette"),strict=True):
            text(x+dx,274,label,16,muted,True)
        for n,q in enumerate(scenes[12*panel:12*(panel+1)]):
            top = 287+33*n
            if n%2:
                box(x,top,554,31,"#f6f8fa")
            text(x+32,top+21,f'{q["scene"]:02}',16,muted)
            text(x+99,top+21,f'{q["tick_step"]}'+("半" if q["position"]=="midpoint" else "整"),16,muted)
            text(x+173,top+21,q["expected"],17,ink,True)
            for dx,arm in zip(centers[3:],ARMS,strict=True):
                result = q[arm]
                title,bg,fg = KEY[result["status"]]
                svg.append(f'<g><title>{escape(q["question"])} · {arm} · {title}</title>')
                box(x+dx-50,top+1,100,29,bg)
                for offset,view in ((-23,"a"),(23,"b")):
                    value = result[view]["values"]["diff"]
                    text(x+dx+offset,top+21,value if value is not None else "—",16,fg,
                         result[view]["correct"]["diff"])
                text(x+dx,top+21,"/",15,fg)
                svg.append("</g>")
    text(30,713,"整、半分别表示两个目标都在整刻度或半刻度。单色答对属于正确性翻转，两色均错且数值不同单独列出。",
         16,muted,False,"start")
    text(30,757,"把读数、求差和自洽分开看",22,ink,True,"start")
    text(1150,757,f'相对 plain，palette 保住 {primary["kept"]} 组，新增 {primary["gained"]} 组，失去 {primary["lost"]} 组双对。',
         16,blue,True,"end")
    box(30,778,1120,36,"#eaf2fa")
    cols = (108,277,447,627,824,1027)
    titles = ("模型","端点读对 / 96","两点全对 / 48","直接求差对 / 48","手算结果对 / 48","自洽但错 / 48")
    for x,t in zip(cols,titles,strict=True):
        text(x,802,t,16,ink,True)
    for i,m in enumerate(ARMS):
        y = 819+35*i
        if i==2:
            box(30,y,1120,34,"#f1f6ff")
        keys = ("endpoint_correct","both_reads","direct_correct","manual_correct","consistent_wrong")
        for x,value in zip(cols,[m,*[summary[m][k] for k in keys]],strict=True):
            text(x,y+23,value,17,blue if i==2 else ink,i==2)
    text(30,964,"手算用模型分别回答的高值减低值。自洽但错表示直接答案等于手算结果，两者都与真值不符。",
         16,muted,False,"start")
    text(30,992,"每题按整数和单位严格计分。端点读数和手算结果只用于诊断。",16,muted,False,"start")
    svg.append("</g></svg>")
    output = ("\n".join(svg)+"\n").encode("utf8")
    ET.fromstring(output)
    return output
