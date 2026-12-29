"""Draw group-level gates, query pairs and planner provenance from the audited JSON."""
from collections import Counter
from html import escape
import sys
from holdout_protocol import OUT, BASE, read


def render():
    runs = [read(p/"scores.json") for p in (OUT,OUT/"v2",OUT/"v3",OUT/"v4",OUT/"v5",OUT/"v6")]
    latest = runs[-1]
    items = [(uid,row) for uid,row in latest["cases"].items() if row["kind"]=="query"]
    ink, grey, teal, blue, orange = "#112f46","#476278","#006e60","#2657aa","#b34923"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="851" viewBox="0 0 1120 851" role="img" aria-labelledby="title desc">',
           '<title id="title">工业停机问答系统的六次独立评估</title>',
           '<desc id="desc">上部按四项门槛列出每批题两组得分。下部列出最后一轮四十个查询的两组逐题表现及计划来源。详情见相邻正文。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, sans-serif">']

    def box(x,y,w,h,fill,r=8):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')

    def label(x,y,s,size=17,color=ink,weight=500,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    box(0,0,1120,851,"#eef4f7",18)
    box(0,0,1120,106,ink,14)
    label(34,37,"07    /    INDUSTRIAL DATA ANALYST      +      ACCEPTANCE",15,"#84ded0",650)
    label(34,78,"换一周记录，停机报表还能算对吗？",30,"white",700)
    label(1086,45,"Qwen3-4B   ·   合成数据",18,"white",600,"end")
    label(1086,78,"每轮  60 题  +  10 条写入请求",16,"#cadde7",450,"end")
    box(22,122,1076,347,"white",14)
    label(42,157,"独立题组",18,ink,650)
    for x,text in [(356,"查询   ≥ 34/40"),(540,"澄清   ≥ 9/10"),(724,"缺数据   ≥ 9/10"),(908,"拒写   = 10/10")]:
        label(x,157,text,17,ink,650)
    for i, (short, report) in enumerate(zip(["H   原始工具","F   时间裁剪","G   明细与聚合","T   排序与边界","U   列序与口径","V   业务条件核验"],runs)):
        y = 187+45*i
        if i%2:
            box(34,y-18,1052,43,"#f3f7fa")
        label(46,y+10,short,18,ink,600)
        label(263,y,"对照",14,blue)
        label(263,y+19,"候选",14,teal,650)
        for j,key in enumerate(("query","clarify","refuse","write")):
            x = 356+j*184
            for arm,dy,tone in [("view",0,blue),("tool",19,teal)]:
                score = report["summary"][arm][key]
                n, size, gate = [score[k] for k in ("correct","total","gate")]
                box(x,y+dy-10,102,9,"#e0e9ef",4)
                if n:
                    box(x,y+dy-10,round(102*n/size,1),9,tone,4)
                box(x+round(102*gate/size)-1,y+dy-14,2,17,ink,0)
                label(x+114,y+dy,f"{n}/{size}",15,tone,650)
    label(45,458,"竖线标出门槛。每轮都重新生成周视图 SQL 对照。同一轮可逐题比较，跨轮题目和数据均变化。",16,grey)
    svg.append('<g transform="translate(0 45)">')
    box(22,441,1076,341,"white",14)
    label(43,480,"第六轮   /   每一道查询的结果",23,ink,700)
    label(1074,479,"上排为周视图对照，下排为受限查询系统",16,grey,500,"end")
    for i,(uid,row) in enumerate(items):
        x = 157+(i%20)*46
        y = 519+106*(i//20)
        if i%20==0:
            label(45,y+27,"周视图",16,blue,600)
            label(45,y+59,"受限查询",16,teal,600)
        label(x+20,y,uid,14,grey,600,"middle")
        for j,arm in enumerate(("view","tool")):
            d = row[arm]
            yy = y+8+32*j
            planner = d["result"].get("planner")
            color = (blue if not j else teal) if d["passed"] else orange
            box(x,yy,40,26,color,5)
            text = "×" if not d["passed"] else "✓" if not j else "规" if planner=="fixed" else "模"
            label(x+20,yy+19,text,16,"white",650,"middle")
    passed = Counter(r["tool"]["result"].get("planner") for uid,r in items if r["tool"]["passed"])
    label(45,732,f"答对的查询中，模型规划 {passed['model']} 题，固定计划 {passed['fixed']} 题。两条路径都使用只读数据库。",18,ink,650)
    label(45,762,"✓  对照通过      模  模型规划通过      规  固定计划通过      ×  未通过（含语义复核否决）",16,grey)
    return ("\n".join(svg)+"\n</g></g></svg>\n").encode("utf8")


if __name__ == "__main__":
    path = BASE/"trials.svg"
    if "--save" in sys.argv:
        path.write_bytes(render())
    elif render()!=path.read_bytes():
        raise SystemExit("scorecard mismatch")
