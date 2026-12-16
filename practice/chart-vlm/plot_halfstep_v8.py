"""Generate an offline SVG from the already scored one-unit triples."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from build_short_contrast import check, read
from score_halfstep_v8 import archive, run

ARMS = ("base","full","spread")


def matrix(folder):
    trials = {name:read(folder/(name+".jsonl")) for name in ARMS}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1010 820" width="1010" height="820" role="img" aria-labelledby="title desc">',
           '<title id="title">半格附近的 16 组差值回答</title>',
           '<desc id="desc">每组三幅图依次抬高一个点，真实差值每次加一。下划线表示直接回答错误。</desc>',
           '<rect width="1010" height="820" fill="#f8fafb"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x,y,label,size=16,color="#162c3a",weight=400,align="middle"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}">{escape(str(label))}</text>')

    text(25,39,"高点每次加一，直接差值怎样变化？",25,weight=700,align="start")
    text(25,68,"横向逐组比较三次回答。正确值用浅绿底，错误值加下划线。",16,"#496172",align="start")
    columns = (335,520,705,890)
    for x,label in zip((72,170,245,*columns),("图型与刻度","低点","标注","正确差值","基座","原分布","扩大分布")):
        text(x,109,label,16,"#3d5265",600)
    for idx,ref in enumerate(trials["base"]):
        top = 125 + 40*idx + 7*(idx//4)
        if idx%4==0:
            out.append(f'<path d="M22 {top-3}H986" stroke="#b6c9d1" stroke-width="1"/>')
        if idx%4 in (2,3):
            out.append(f'<rect x="20" y="{top}" width="968" height="39" fill="#eef3f6"/>')
        chart = ("柱图" if ref["chart"]=="bar" else "折线") + " · " + str(ref["step"])
        text(72,top+25,chart,15)
        text(170,top+25,ref["expected_low"])
        text(245,top+25,"有" if ref["labels"] else "无",15)
        truth = ref["direct"]["truth"]
        entries = [trials[k][idx] for k in ARMS]
        check(all(e["block"]==ref["block"] and e["direct"]["truth"]==truth for e in entries), "chart order")
        for j,vals in enumerate([truth]+[r["direct"]["values"] for r in entries]):
            for i,v in enumerate(vals):
                x = columns[j]+(i-1)*47
                ok = v==truth[i]
                bg,fg = (("#dfe9f4","#1c4665") if j==0 else
                         ("#d6f1e8","#095946") if ok else ("#fbe8e1","#8e3120"))
                out.append(f'<rect x="{x-21}" y="{top+4}" width="42" height="31" rx="5" fill="{bg}"/>')
                text(x,top+25,v if v is not None else "—",17,fg,600)
                if not ok:
                    out.append(f'<path d="M{x-10} {top+29}h20" stroke="{fg}" stroke-width="1.5"/>')
    text(25,809,"标注指图中是否显示每个点的数值。低点在同一组三张图内固定。",14,"#496172",align="start")
    out.append("</g></svg>")
    data = ("\n".join(out)+"\n").encode("utf8")
    ElementTree.fromstring(data)
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,True)
    archive(args.root/"scores",{"triples.svg":matrix(args.root/"scores")},args.replay)
