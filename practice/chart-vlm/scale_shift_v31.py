"""At fixed geometry, compare predictions when axis tick values double."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from xml.sax.saxutils import escape

from score_shift_v31 import MODELS, POSITIONS, score
from transfer_layout_v19 import archive, check, encode, lines, read, sha


FIELDS = ("diff","high","low","manual")


def compare(small,large,truth):
    check(type(truth) is int and truth>0, "positive target required")
    if any(type(v) is not int for v in (small,large)):
        return "invalid"
    if small==truth and large==2*truth:
        return "exact"
    if small==large:
        return "unchanged"
    if small>0 and large==2*small:
        return "doubled_wrong"
    return "other"


def pair(q,r):
    check(q["geometry"]==r["geometry"]==q["scene"]==r["scene"]-8 and
          (q["tick_step"],r["tick_step"])==(10,20) and
          all(q[k]==r[k] for k in ("position","view","question","indices","chart_type","color")) and
          r["values"]==[2*x for x in q["values"]] and r["expected"]==2*q["expected"],"bad scale match")
    truth = dict(zip(FIELDS,[q["expected"],*q["operands"],q["expected"]],strict=True))
    result = dict(geometry=q["geometry"],view=q["view"],position=q["position"],
                  ids=[q["case_id"],r["case_id"]],truth_at_step_10=truth)
    for model in MODELS:
        left,right = (dict(it[model]["values"],manual=it[model]["manual"]) for it in (q,r))
        states = {k:compare(left[k],right[k],truth[k]) for k in FIELDS}
        check(all(states[k]=="exact" for k in FIELDS[:3]) ==
              (q[model]["all_three"] and r[model]["all_three"]), "joint drift")
        result[model] = dict(left=left,right=right,states=states)
    return result


def stats(rows,model):
    result = {}
    for field in FIELDS:
        counts = Counter(r[model]["states"][field] for r in rows)
        result[field] = {k:counts[k] for k in ("exact","doubled_wrong","unchanged","other","invalid")}
    result["both_endpoints_exact"] = sum(all(r[model]["states"][k]=="exact" for k in ("high","low"))
                                        for r in rows)
    result["all_three_exact"] = sum(all(r[model]["states"][k]=="exact" for k in FIELDS[:3]) for r in rows)
    result["perfect_geometry"] = sum(all(all(r[model]["states"][k]=="exact" for k in FIELDS[:3])
                                     for r in rows if r["geometry"]==i) for i in {r["geometry"] for r in rows})
    return result


def summary(questions):
    keys = list(product(("axis","labels"),range(1,9),POSITIONS))
    lookup = {(q["view"],q["scene"],q["position"]):q for q in questions}
    check(len(lookup)==len(questions)==96,"duplicate or missing chart")
    pairs = [pair(lookup[v,i,p],lookup[v,i+8,p]) for v,i,p in keys]
    report = {}
    for view in ("axis","labels"):
        subset = [q for q in pairs if q["view"]==view]
        report[view] = dict(n=len(subset),models={m:stats(subset,m) for m in MODELS})
    return report,pairs


def graphic(rows):
    """One row per geometry. Keep every answer visible alongside its target."""
    palette = {"exact":("#cbf1e1","#065f46"),"doubled_wrong":("#ffebc3","#85420f"),
               "unchanged":("#e1e5fc","#373f8d"),"other":("#edf1f6","#364152"),"invalid":("#fee2e2","#991b1b")}
    tags = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 684" width="1120" height="684" role="img" aria-labelledby="title desc">',
            '<title id="title">刻度翻倍时，v30 对同一图形给出的两个差值</title>',
            '<desc id="desc">八个几何布局，每行左侧显示真实差值，右侧列出无标注和全标注图在三个位置的模型答案。</desc>',
            '<rect width="1120" height="684" rx="16" fill="#ffffff"/>',
            '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,label,size=18,fill="#182638",weight=500,align="middle"):
        tags.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{align}">{escape(str(label))}</text>')
    def box(x,y,w,h,fill):
        tags.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}"/>')
    text(32,43,"刻度翻倍，差值跟着变了吗？",27,weight=700,align="start")
    text(32,77,"v30 直接求差　每格从左到右为步长 10 和步长 20 的回答。下移或上移半格，真值保持不变。",17,"#46576c",align="start")
    for x,label in ((398,"无标注"),(861,"全标注")):
        text(x,122,label,21,weight=700)
    text(53,161,"组",16)
    text(128,161,"真值",16)
    table = {(r["view"],r["geometry"],r["position"]):r for r in rows}
    def fmt(a,b):
        return " → ".join("?" if z is None else str(z) for z in (a,b))
    for j,(view,pos) in enumerate(product(("axis","labels"),POSITIONS)):
        x = 183+(j//3)*463+(j%3)*147
        text(x+70,161,("下移","原位","上移")[j%3],16)
        for i in range(1,9):
            y = 179+(i-1)*49
            r = table[view,i,pos]
            if j==0:
                text(53,y+27,f"{i:02d}",16,"#64748b")
                t = r["truth_at_step_10"]["diff"]
                text(128,y+27,fmt(t,2*t),17,weight=700)
            ans = r["margin"]
            bg,fg = palette[ans["states"]["diff"]]
            box(x,y,140,42,bg)
            text(x+70,y+28,fmt(ans["left"]["diff"],ans["right"]["diff"]),19,fg,600)
    for j,(kind,label) in enumerate(zip(palette,("两次都对","翻倍但都错","两次相同","其他变化","无效回答"),strict=True)):
        x = 43+210*j
        box(x,597,25,21,palette[kind][0])
        text(x+34,614,label,16,align="start")
    text(40,655,"同一行共享图形、目标和相对位置。相同回答可能有一次碰巧答对。",16,"#52647a",align="start")
    return ("\n".join(tags+["</g></svg>"])+"\n").encode("utf8")


def review(root,replay):
    score(root,True)
    folder = root/"scores"
    data = folder/"shift.jsonl"
    groups,rows = summary(read(data))
    report = dict(scope="Post hoc scale diagnostics on 8 geometries. A doubled wrong answer is not correct. "
                  "Unchanged includes zero twice. Nonpositive changes never count as successful doubling.",
                  script=sha(Path(__file__)),source=sha(data),groups=groups)
    archive(folder,{"scale.json":encode(report),"scale.jsonl":lines(rows),"scale.svg":graphic(rows)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    for key,group in review(args.root,args.replay)["groups"].items():
        print(key,group["models"]["margin"]["diff"])
