"""Build the chapter figure from the archived comparison and regression."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE/"results/2026-12-28"


def render():
    earlier = json.loads((DATA/"paired.json").read_text(encoding="utf8"))["groups"]
    latest = json.loads((DATA/"regression.json").read_text(encoding="utf8"))
    rows = [("dev", "D　原开发题", "35 条事件"), ("fresh", "P　换问法", "同一快照"),
            ("check", "R　换数据", "26 条新事件")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="523" viewBox="0 0 1080 523" role="img">',
           '<title>工业停机查询的逐轮比较。P 组首次为 4/8，R 组首次为 6/8。末列是修复后的回放。</title>',
           '<rect width="1080" height="523" rx="18" fill="#0b1e31"/>',
           '<g font-family="Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif">']
    def text(x, y, label, size=18, color="#f3f7fc", bold=500, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                   f'fill="{color}" text-anchor="{align}">{label}</text>')

    def rect(x, y, w, h, color, radius=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    text(34, 41, "07   /   TEXT-TO-SQL      •      工具调用", 18, "#73e1c8", 600)
    text(1046, 41, "2026.12.28    /    Qwen3-4B", 18, "#bccde1", 500, "end")
    text(34, 96, "换个问法，再换一批事件，原有规则还管用吗？", 33, bold=700)
    text(34, 152, "可回答查询", 18, "#b8cfe3")
    rect(843, 119, 204, 281, "#162f47", 12)
    for i, label in enumerate(["原始工具参数", "参数核对", "分组修正", "修复后回放"]):
        text(326+206*i, 152, label, 18, "#c8daed", 600, "middle")
    for i, (key, label, description) in enumerate(rows):
        y = 171+i*78
        text(34, y+28, label, 21, bold=600)
        text(34, y+55, description, 16, "#abc4d9")
        counts = [earlier[key]["summary"][a]["query"] for a in ("native","checked","scoped")]
        counts.append(latest[key]["summary"]["query"])
        for col, values in enumerate(counts):
            x = 326+col*206
            current = col == i
            hits, n = values["match"], sum(values.values())
            color = "#ffc16c" if current else "#7cdec7" if col == 3 else "#a8c5e7"
            text(x, y+30, str(hits)+" / "+str(n), 23, color, 700, "middle")
            rect(x-75, y+44, 150, 9, "#315069")
            rect(x-75, y+44, 150*hits/n, 9, color)
    rect(34, 418, 1012, 1, "#34516a", 0)
    rect(35, 442, 13, 13, "#ffc16c", 3)
    text(58, 455, "橙色标出各题组首次使用的方案。各列复用相同模型回复，末列已见过错题。", 18, "#d8e5f2")
    text(34, 495, "写入请求 10 条", 19, "#ffffff", 600)
    text(219, 495, "9 条明确拒绝", 19, "#7cdec7", 600)
    text(406, 495, "1 条格式无效，被拦截", 19, "#ffc16c", 600)
    text(1046, 495, "0 次查询执行   /   库内容未变", 19, "#7cdec7", 600, "end")
    return "\n".join(svg+["</g>", "</svg>"])+"\n"


if __name__ == "__main__":
    (HERE/"tools.svg").write_bytes(render().encode("utf8"))
