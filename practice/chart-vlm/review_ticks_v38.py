"""Descriptive audit, separate from the frozen v38 pass conditions."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from score_ticks_v38 import MODELS, observed, score, check, archive, encode, sha
from transfer_layout_v19 import read


def detail(rows):
    data=[]
    for n in range(1,17):
        part={q["position"]:q for q in rows[:48] if q["scene"]==n}
        check(len(part)==3, "missing question")
        q=part["inside"]
        answers={m:{k:observed(r,m) for k,r in part.items()} for m in MODELS}
        data.append(dict(scene=n,chart=q["chart_type"],unit=q["unit"],
                         target={k:r["expected"] for k,r in part.items()},answers=answers))
    return data


def patterns(data):
    inside=[q["target"]["inside"] for q in data]
    counts={}
    for m in MODELS:
        values=[q["answers"][m]["inside"] for q in data]
        active=[(a,b) for a,b in zip(inside,values) if type(b) is int]
        counts[m]=dict(n=len(active),multiple_of_five=sum(b%5==0 for a,b in active),
                       same_interval=sum(a//20==b//20 for a,b in active),
                       distance_le_two=sum(abs(a-b)<=2 for a,b in active),
                       lower=sum(b<a for a,b in active),higher=sum(b>a for a,b in active))
    return dict(scope="Descriptive only. Tick intervals are left-closed, right-open.",
                targets_multiple_of_five=sum(a%5==0 for a in inside),groups=counts,rows=data)


def figure(rows):
    width,height=1060,816
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
         '<title>新图的十六组逐题答案与真值</title>',
         '<desc>每组分别对照整刻度读数、格内读数和差值。三种模型的预测与每组真值并排显示。</desc>',
         '<rect width="100%" height="100%" fill="#f7f8fa"/>',
         '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" text-anchor="middle">']

    def txt(x,y,value,color="#25354b",size=16,weight=400,align="middle"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{value}</text>')

    txt(27,42,"同一张图，三种提问",size=25,weight=700,align="start")
    txt(1031,40,"v38  /  新数列诊断  /  每格 20",color="#455b74",align="end")
    txt(27,74,"每栏先列真值，随后是三组模型的独立回答。背景为绿色且带勾的数字与真值相等。",size=15,align="start")
    txt(54,152,"场景",weight=600)
    for j,heading in enumerate(("整刻度读数","格内读数","两点差值")):
        start=115+311*j
        out.append(f'<rect x="{start}" y="95" rx="5" width="300" height="33" fill="#253c56"/>')
        txt(start+150,118,heading,"#ffffff",17,600)
        for i,title in enumerate(("真值","v35","重复读数","刻度训练")):
            txt(start+36+75*i,152,title,"#52647c",14,600)
    for r,row in enumerate(rows):
        y=180+36*r
        if r%2==0:
            out.append(f'<rect x="18" y="{y-19}" width="1024" height="34" fill="#e9edf3"/>')
        if r==8:
            out.append(f'<path d="M18 {y-20} H1042" stroke="#9daaba"/>')
        label="折线" if row["chart"]=="line" else "柱状"
        txt(55,y+4,f"{r+1:02d} {label}",size=15)
        for j,k in enumerate(("tick","inside","mixed")):
            start=115+311*j
            a=row["target"][k]
            txt(start+36,y+5,a,weight=700)
            for i,m in enumerate(MODELS,1):
                x=start+36+75*i
                value=row["answers"][m][k]
                if value==a:
                    out.append(f'<rect x="{x-30}" y="{y-16}" width="60" height="27" rx="4" fill="#ccece2"/>')
                    txt(x,y+4,f"✓ {a}","#0d5748",15,600)
                else:
                    txt(x,y+4,value if value is not None else "—","#814931",15)
    txt(25,784,"每个场景由同一问题模板单图推理。此图只核对数字，完整的单位和格式判定见逐题表。",color="#455b74",size=15,align="start")
    out.append('</g></svg>')
    raw=("\n".join(out)+"\n").encode("utf8")
    ET.fromstring(raw)
    return raw


def run(root,replay):
    score(root,True)
    folder=root/"scores"
    data=detail(read(folder/"study.jsonl"))
    result=dict(source=sha(folder/"study.jsonl"),**patterns(data))
    archive(folder,{"patterns.json":encode(result),"answers.svg":figure(data)},replay)
    print(result["groups"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    run(args.root,args.replay)
