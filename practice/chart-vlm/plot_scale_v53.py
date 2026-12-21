"""Draw a self-contained, accessible SVG from the v50 parent diagnostic. No inference."""
import argparse
from html import escape
from xml.etree import ElementTree

from score_sprint_v52 import DAY, archive, check, load, read

ROOT = DAY/"scale-v53/text/parent"
INK, GRAY = "#142E44", "#455E73"
STYLES = {"hit": ("#D1F1E4", "#095D47"), "over": ("#FCE5D4", "#8A3B0E"),
          "under": ("#DBEAFD", "#194D8D"), "other": ("#E9EBEF", "#424952")}
ROWS = (("text", "direct", "文本求差"), ("coarse", "high", "粗轴 · 高点"),
        ("coarse", "low", "粗轴 · 低点"), ("coarse", "direct", "粗轴 · 求差"),
        ("dense", "high", "密轴 · 高点"), ("dense", "low", "密轴 · 低点"),
        ("dense", "direct", "密轴 · 求差"))


def cell(q, view, task):
    result = (q[view] if view == "text" else q[view][task])["formatted"]
    target = {"direct": q["difference"], "high": q["operands"][0], "low": q["operands"][1]}[task]
    value = result["observed"]
    if result["status"] == "correct":
        check(value == target and result["unit_correct"], "incorrect success flag")
        return "hit", "0"
    if type(value) is int and value != target and result["unit_correct"]:
        return ("over" if value > target else "under"), f"{value-target:+d}"
    return "other", "×"


def render(data, summary):
    check([q["scene"] for q in data] == list(range(1,33)), "unexpected order")
    check(all(q["operands"][0] - q["operands"][1] == q["difference"] for q in data), "bad pair")
    counts = {(v,t): sum(cell(q,v,t)[0] == "hit" for q in data) for v,t,_ in ROWS}
    check(counts["text","direct"] == summary["text_correct"], "text score changed")
    for view in ("coarse","dense"):
        check(counts[view,"high"] + counts[view,"low"] == summary[view]["reads"] and
              counts[view,"direct"] == summary[view]["direct"], "chart score changed")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="868" viewBox="0 0 1180 868" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">同一数对换成文字、粗轴图和密轴图后的回答偏差</title>',
           '<desc id="desc">每列对应一个场景，每格为回答减去真值。共 32 组，仅用于父权重诊断。</desc>',
           '<rect width="1180" height="868" fill="#F9FBFD"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x, y, label, size=16, fill=INK, weight=500, anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(str(label))}</text>')

    text(30,42,"同一组数字，换成图以后答对了吗？",27,INK,700,"start")
    text(30,74,"v50 第 132 步  /  32 个场景  /  224 个独立回答  /  训练来源诊断",17,GRAY,500,"start")
    for i,(style,desc) in enumerate(zip(STYLES,("0   正确","+   偏大","−   偏小","×   其他"),strict=True)):
        x = 716 + 111*i
        bg,fg = STYLES[style]
        svg.append(f'<rect x="{x}" y="30" width="100" height="36" rx="6" fill="{bg}"/>')
        text(x+50,54,desc,16,fg,600)

    for block in range(2):
        y = 118 + 359*block
        group = data[16*block:16*(block+1)]
        text(28,y,"场景",16,GRAY,600,"start")
        text(28,y+28,"真实差值",16,GRAY,600,"start")
        for k,q in enumerate(group):
            x = 176+57*k
            text(x,y,f'{q["scene"]:02}',16,GRAY)
            text(x,y+28,q["difference"],17,INK,700)
        text(1102,y+26,"本组答对",15,GRAY,600)
        for i,(view,task,label) in enumerate(ROWS):
            r = y+38+i*36+(8 if i>0 else 0)+(8 if i>3 else 0)
            text(28,r+22,label,16,INK,600 if task=="direct" else 500,"start")
            hits = 0
            for k,q in enumerate(group):
                cat,mark = cell(q,view,task)
                hits += cat == "hit"
                x = 176+57*k
                bg,fg = STYLES[cat]
                svg.append(f'<rect x="{x-26}" y="{r}" width="52" height="32" rx="4" fill="{bg}"/>')
                text(x,r+22,mark,16 if len(mark)<5 else 13,fg,600)
            text(1102,r+22,f"{hits} / 16",16,INK,600)
    text(28,837,"格内数字为回答减去真值。两种图共用柱顶或折线点位置，纵轴格距分别为 28 和 14 像素。",17,GRAY,500,"start")
    svg.append("</g></svg>")
    payload = ("\n".join(svg)+"\n").encode("utf8")
    check(len(ElementTree.fromstring(payload).findall(".//{*}rect")) == 229, "incomplete grid")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    payload = render(read(ROOT/"study.jsonl"), load(ROOT/"study.json"))
    archive(ROOT, {"paired.svg": payload}, args.replay)
    print("Verified 224 formatted answers")
