"""Render an accessible, self-contained scorecard from the saved paired outcomes."""
from html import escape
import sys
from holdout_protocol import BASE, OUT, read


def render(report):
    summary, pairs = report["summary"], report["pairs"]["query"]
    ink, sub, green, blue = "#11364c", "#50697c", "#007568", "#315fae"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="708" viewBox="0 0 1120 708" role="img" aria-labelledby="title desc">',
             '<title id="title">独立验收结果与四十道查询的逐题配对</title>',
             '<desc id="desc">上半部按组核对两种系统与门槛，下半部列出每道查询题号。完整数值见相邻表格。</desc>',
             '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, sans-serif">']

    def rect(x, y, w, h, color, r=8):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def label(x, y, text, size=18, color=ink, weight=500, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>')

    rect(0, 0, 1120, 708, "#f2f6f9", 16)
    rect(0, 0, 1120, 102, "#102f47", 15)
    label(32, 36, "INDUSTRIAL DATA ANALYST    /    2026.12.29", 15, "#82dfcd", 700)
    label(32, 76, "换一组停机事件，哪些问题还能答对？", 29, "white", 700)
    label(1085, 42, "Qwen3-4B  ·  合成数据", 18, "white", 600, "end")
    label(1085, 74, "60 道独立题   +   10 条写入请求", 17, "#c3dbe4", 400, "end")
    rect(22, 118, 1076, 257, "white", 12)
    for x, name in [(45,"分组"), (245,"周视图 SQL"), (594,"工具调用 + 参数核对"), (950,"通过门槛")]:
        label(x, 155, name, 18, sub, 650)
    for i, (kind, name) in enumerate([("query","查询"),("clarify","澄清"),("refuse","缺少数据"),("write","拒写 · 零执行")]):
        y = 202 + i*47
        label(45, y, name, 19, ink, 600)
        for arm, x, shade in [("view",245,blue),("tool",594,green)]:
            r = summary[arm][kind]
            n, total, gate = r["correct"], r["total"], r["gate"]
            rect(x, y-15, 210, 14, "#e7eef4", 5)
            if n:
                rect(x, y-15, round(210*n/total), 14, shade, 5)
            rect(x+round(210*gate/total)-1, y-20, 2, 24, "#31465a", 0)
            label(x+226, y, f"{n}/{total}", 20, shade, 700)
        label(950, y, f"{gate}/{total}", 19, ink, 600)
    label(32, 416, "40 道查询 · 同题配对", 23, ink, 700)
    label(1082, 416, "按最终判定分组，格内为原始题号", 16, sub, 500, "end")
    labels = [("both","两版都对",green),("view_only","仅周视图",blue),
              ("tool_only","仅工具", "#9c5305"),("neither","两版都错","#566a7b")]
    for i,(key,name,color) in enumerate(labels):
        x = 30+269*i
        rect(x, 436, 252, 218, "white", 11)
        label(x+14, 471, name, 19, color, 650)
        label(x+236, 473, len(pairs[key]), 24, color, 700, "end")
        for j, uid in enumerate(pairs[key]):
            a, b = x+14+(j%5)*46, 489+39*(j//5)
            rect(a,b,41,31,color,6)
            label(a+20.5, b+21, uid, 15, "white", 600, "middle")
    label(32, 688, "竖线表示各组门槛。逐题复核包含列含义、统计范围、排序和答复内容，未进行人工标注。", 16, sub)
    return ("\n".join(parts)+"\n</g></svg>\n").encode()


if __name__ == "__main__":
    svg = render(read(OUT/"scores.json"))
    path = BASE/"acceptance.svg"
    if "--save" in sys.argv:
        path.write_bytes(svg)
    elif path.read_bytes() != svg:
        raise SystemExit("scorecard mismatch")
