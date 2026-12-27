"""Render the per-question result grid from the frozen development replay."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "results/2026-12-27/scores.json"
ARMS = (("direct", "直接写 SQL"), ("hint", "补充区间公式"), ("view", "提供周视图"))
STYLE = {"correct": ("#78dfc6", "✓"), "values": ("#ffc17b", "×"),
         "error": ("#f99caa", "!"), "truncated": ("#bbbfdb", "…")}


def render():
    report = json.loads(SCORES.read_text(encoding="utf-8"))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="445" viewBox="0 0 1080 445" role="img">',
             '<title>16 道开发查询的逐题对照</title>',
             '<rect width="1080" height="445" rx="18" fill="#0c1e30"/>',
             '<g font-family="Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif">']
    def label(x, y, text, size=18, color="#f5f9ff", anchor="start", weight=500):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}" fill="{color}">{text}</text>')

    label(32, 40, "07   /   TEXT-TO-SQL     •     开发集", 18, "#78dfc6", weight=700)
    label(1048, 40, "Qwen3-4B-Instruct-2507   /   合成数据", 17, "#c6d6e6", "end")
    totals = [report["summary"][key]["correct"] for key, _ in ARMS]
    label(32, 91, f"同一组停机问题，答对 {totals[0]} 题、{totals[1]} 题和 {totals[2]} 题", 33, weight=700)
    label(32, 147, "方案 / 题号", 17, "#b4c7db")
    label(1038, 147, "答对", 17, "#b4c7db", "end")
    for col in range(16):
        label(207+47*col, 147, f"{col+1:02}", 17, "#c6d6e6", "middle")
    for i, (arm, name) in enumerate(ARMS):
        row = {r["id"]: r["status"] for r in report["details"] if r["arm"] == arm}
        y = 164 + 60*i
        label(32, y+29, name, 20, weight=600)
        for col in range(16):
            fill, mark = STYLE[row[f"D{col+1:02}"]]
            x = 187 + 47*col
            parts.append(f'<rect x="{x}" y="{y}" width="40" height="42" rx="7" fill="{fill}"/>')
            label(x+20, y+29, mark, 24, "#10253a", "middle", 700)
        label(1038, y+29, f"{totals[i]}/16", 23, anchor="end", weight=700)
    parts.append('<path d="M32 352H1048" stroke="#41576b"/>')
    for x, (color, mark), name in zip((33, 182, 409, 584), STYLE.values(),
                                      ("正确", "执行成功但答错", "执行报错", "生成截断"), strict=True):
        label(x, 401, mark, 23, color, weight=700)
        label(x+27, 401, name, 18, "#dce8f4")
    label(1048, 401, "另有 8 道澄清与拒答题", 17, "#b4c7db", "end")
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    (ROOT / "baseline.svg").write_bytes(render().encode("utf8"))
