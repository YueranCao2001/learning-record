"""Static bilingual model names and Chinese labels for the v26 old-image diagnostic."""
from xml.etree import ElementTree as ET
from html import escape

ARMS = ("base","parent","repeat","axis")
NAMES = ("底模","起点","repeat","axis")
TASKS = (("read","读数"),("difference","求差"))


def plot(report):
    paired = report["paired"]
    labels = report["annotated"]["all"]
    ink,muted,blue,teal,red = "#142e47","#47617b","#1148a2","#026455","#9a2b45"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="914" '
           'viewBox="0 0 1180 914" role="img">',
           '<title>v26 旧图回归诊断，坐标轴从 8 格改为 10 格</title>',
           '<desc>同一批无标注图，比较读数和求差两版都答对的次数、同错及改答。'
           '下方列出偏一计数，以及 8 格带标注求差的新增得失。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def box(x,y,w,h,color,r=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x,y,value,size=17,color=ink,bold=False,anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 500}" fill="{color}">{escape(str(value))}</text>')

    box(0,0,1180,914,"#ffffff",0)
    text(30,47,"坐标轴从 8 格变成 10 格，哪些题还能答对？",29,ink,True,"start")
    text(1150,45,"v26  /  已见图表  ·  仅作诊断",18,muted,False,"end")
    text(30,83,"16 个场景，问题、数值和单位不变。纵轴上限、网格间距和点位均改变。",17,muted,False,"start")
    net = report["primary"]["net"]
    text(1150,83,f"读数双对   axis − repeat    {net:+d} / 48",18,blue,True,"end")
    for j,(task,title) in enumerate(TASKS):
        x = 30+565*j
        box(x,107,555,46,ink)
        text(x+16,137,"无标注"+title,21,"#ffffff",True,"start")
        text(x+537,136,"每个模型 48 对",17,"#d7e9f8",False,"end")
        xs = (42,111,169,237,310,380,448,515)
        for dx,t in zip(xs,("模型","8 格","10 格","双对","仅 8","仅 10","同错","改数"),strict=True):
            text(x+dx,183,t,16,muted,True)
        for i,m in enumerate(ARMS):
            y = 195+42*i
            d = paired[task][m]
            if d["n"]!=48 or sum(d[k] for k in ("both_correct","eight_only","ten_only","both_wrong"))!=48:
                raise ValueError("inconsistent scale chart")
            if i%2:
                box(x,y,555,40,"#eaf2ff" if i==3 else "#f4f7fa")
            box(x+209,y+3,56,34,"#c7f2e5")
            cells = (NAMES[i],d["eight"]["correct"],d["ten"]["correct"],d["both_correct"],d["eight_only"],
                     d["ten_only"],d["stable_wrong"],d["changed_numbers"])
            for col,(dx,value) in enumerate(zip(xs,cells,strict=True)):
                color = teal if col==3 else blue if i==3 else ink
                text(x+dx,y+26,value,17 if col==0 else 19,color,col==3 or i==3)
        box(x,373,555,39,"#f0f5fb")
        by_step = [paired[f"{task}_{step}"]["axis"]["both_correct"] for step in (10,20)]
        text(x+14,399,"axis 双对",17,blue,True,"start")
        text(x+247,399,f"刻度 10   {by_step[0]} / 24",17,ink,True)
        text(x+451,399,f"刻度 20   {by_step[1]} / 24",17,ink,True)
    text(30,444,"8 格、10 格列为各版本答对数。同错指两版报出同一个错误数字。改数与单版答对可能重叠，两项都要求两版单位正确。",
         16,muted,False,"start")
    text(30,497,"刚好偏 1 的题有多少？",22,ink,True,"start")
    text(1150,495,"左数为 8 格，右数为 10 格。近刻度指真值离最近刻度不超过 1，含零刻度。",16,muted,False,"end")
    box(30,517,1120,40,"#e9f0f9")
    xs = (117,313,550,790,1030)
    headers = ["模型"]
    for task,title in TASKS:
        n = paired[task]["base"]["eight"]["near_n"]
        headers.extend((f"{title} · 全部 48 题",f"{title} · 近刻度 {n} 题"))
    for x,t in zip(xs,headers,strict=True):
        text(x,543,t,17,ink,True)
    for i,m in enumerate(ARMS):
        y = 559+34*i
        if i%2:
            box(30,y,1120,33,"#eaf2ff" if i==3 else "#f5f8fb")
        values = [NAMES[i]]
        for task,_ in TASKS:
            d = paired[task][m]
            for key in ("off_one","near_off_one"):
                values.append(f'{d["eight"][key]}  →  {d["ten"][key]}')
        for x,v in zip(xs,values,strict=True):
            text(x,y+23,v,17,blue if i==3 else ink,i==3)

    text(30,742,"8 格全标注求差",22,ink,True,"start")
    text(1150,741,"48 题，逐题比较 axis 与两个参照模型",17,muted,False,"end")
    for j,(m,title) in enumerate(zip(ARMS[:2],NAMES[:2],strict=True)):
        x = 30+565*j
        box(x,761,555,78,"#f1f5fa")
        d = labels["changes"][m+"_to_axis"]
        text(x+18,790,f'对比{title}    {labels["correct"][m]} / 48  →  {labels["correct"]["axis"]} / 48',
             18,ink,True,"start")
        for n,(key,name,color) in enumerate((("kept","保住",blue),("gained","救回",teal),
                                              ("lost","新错",red),("missed","仍错",muted))):
            text(x+18+n*134,822,f"{name}  {d[key]}",17,color,True,"start")
    text(30,880,"起点为 v21 late。按格式化后的直接答案和单位严格计分，偏 1 仍算错。旧图不参与模型选择或发布判定。",
         16,muted,False,"start")
    svg.append("</g></svg>")
    output = ("\n".join(svg)+"\n").encode("utf8")
    ET.fromstring(output)
    return output
