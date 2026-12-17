"""Render seven retained-read opportunities and the costs on the other v26 questions."""
from html import escape
from xml.etree import ElementTree as ET


def plot(data):
    ink,muted,blue,teal,red = "#123149","#475f73","#1748ad","#006555","#9e2640"
    primary,groups = data["primary"],data["groups"]
    old = groups["read_axis"]["changes"]["parent_to_axis"]["lost_ids"]
    hit = [r for r in data["axis_reads"] if r["errors"]["parent"]=="correct"]
    if len(hit)!=primary["parent_correct"]["n"] or len(hit)!=7 or len(old)!=3:
        raise ValueError("unexpected retained-read panel")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="906" '
           'viewBox="0 0 1180 906" role="img">',
           '<title>v27 末位数字保护与旧图回归</title>',
           '<desc>上表列出 v21 late 答对的全部七道无标注读数。下表比较四类题的得失。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def box(x,y,w,h,color,r=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x,y,value,size=17,color=ink,bold=False,anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 500}" fill="{color}">{escape(str(value))}</text>')

    box(0,0,1180,906,"#ffffff",0)
    text(30,47,"保护末位数字，能保住原本答对的读数吗？",29,ink,True,"start")
    text(1150,45,"v27   /   复查 v26 旧图   ·   仅作诊断",18,muted,False,"end")
    text(30,82,"同一批无标注题。两组都从 v21 late 出发，比较普通训练 plain 与增加末位保护的 digit。",17,muted,False,"start")
    for j,(title,part) in enumerate((("起点答对的题",primary["parent_correct"]),
                                     ("起点答错的题",primary["parent_wrong"]),
                                     ("起点答对后 v26 退步的题",data["history"]["v26_losses"]["parent_correct"]))):
        x = 30+j*377
        box(x,104,366,80,ink if not j else "#edf3fb")
        text(x+17,131,f"{title}   ·   {part['n']} 题",17,"#ecf5ff" if not j else muted,True,"start")
        counts = part["correct"]
        text(x+17,165,f"plain  {counts['plain']}     →     digit  {counts['digit']}",21,
             "#a1f8dd" if not j else blue,True,"start")
    text(30,224,"逐题复查起点答对的全部 7 题",21,ink,True,"start")
    text(1150,223,"蓝底题号表示 v26 退步题。红字为错误答案，横线表示数字或单位无效。",16,muted,False,"end")
    box(30,242,1120,37,"#eff3f8")
    cols = (104,257,416,578,737,900,1063)
    for x,t in zip(cols,("场景与点位","标签","真值","底模","v26 axis","plain","digit"),strict=True):
        text(x,267,t,16,muted,True)
    for i,row in enumerate(hit):
        y = 282+i*38
        if i%2:
            box(30,y,1120,37,"#f6f8fa")
        damaged = row["case_id"] in old
        if damaged:
            box(57,y+3,94,31,"#dfe9ff")
        label = {"h":"高","m":"中","l":"低"}[row["role"]]
        text(cols[0],y+25,f'{row["scene"]:02} · {label}',17,blue if damaged else ink,True)
        text(cols[1],y+25,row["label"])
        text(cols[2],y+25,f'{row["expected"]} {row["unit"]}',17,ink,True)
        for x,m in zip(cols[3:],("base","axis","plain","digit"),strict=True):
            v = row["values"][m]
            correct = row["errors"][m]=="correct"
            if m=="digit":
                box(x-44,y+3,88,31,"#d5f5e7" if correct else "#ffe3e6")
            text(x,y+25,v if v is not None else "—",19,teal if correct else red,True)
    text(30,592,"保住旧题的同时，其他题表现如何？",21,ink,True,"start")
    text(1150,591,"每类 48 题，救回和新错均以 plain 为参照",16,muted,False,"end")
    box(30,610,1120,35,"#eaf0f8")
    cols = (125,300,435,565,700,825,950,1076)
    for x,t in zip(cols,("任务","底模","起点","v26 axis","plain","digit","救回","新错"),strict=True):
        text(x,634,t,17,muted,True)
    tasks = (("read_axis","无标注读数"),("difference_axis","无标注求差"),
             ("read_labels","有标注读数"),("difference_labels","有标注求差"))
    for i,(key,title) in enumerate(tasks):
        y = 649+i*36
        if i%2:
            box(30,y,1120,35,"#f6f8fa")
        part = groups[key]
        counts = part["correct"]
        delta = part["changes"]["plain_to_digit"]
        if counts["digit"]-counts["plain"]!=delta["gained"]-delta["lost"]:
            raise ValueError("labelled gain/loss drift")
        nums = [counts[k] for k in ("base","parent","axis","plain","digit")]
        for j,(x,v) in enumerate(zip(cols,(title,*nums,delta["gained"],delta["lost"]),strict=True)):
            color = {5:blue,6:teal,7:red}.get(j,ink)
            text(x,y+24,v,17,color,j>=5)
    other = data["history"]["other_digits"]
    def hits(m):
        return sum(other[g]["correct"][m] for g in ("parent_correct","parent_wrong"))
    box(30,813,1120,41,"#eff5ff")
    values = {q["expected"] for q in hit if q["case_id"] in old}
    if len(values)!=1:
        raise ValueError("v26 prior losses changed")
    value = next(iter(values))
    text(45,840,f'3 道 v26 退步题真值均为 {value}。另看末位不为 {value%10} 的 {other["n"]} 道无标注读数，'
         f'plain 答对 {hits("plain")} 道，digit 答对 {hits("digit")} 道。',17,blue,True,"start")
    text(30,884,"按格式化后的直接答案与单位严格计分。旧图不参与选型或发布判定。",16,muted,False,"start")
    svg.append("</g></svg>")
    result = ("\n".join(svg)+"\n").encode("utf8")
    ET.fromstring(result)
    return result
