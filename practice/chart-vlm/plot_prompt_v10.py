"""Draw paired changes for the two v10 prompts from the archived chart-level scores."""
import argparse
from html import escape
from itertools import product
from pathlib import Path
from xml.etree import ElementTree

from build_short_contrast import check, read
from score_response_v4 import archive

SCENES = range(1, 9)
MODELS = (("base", "基座"), ("local", "v8 LoRA"))
INK, MUTED = "#173348", "#486579"
LOSS, GAIN, KEPT, MISSED = "#bf4931", "#06796e", "#466781", "#c9d6df"


def groups(rows):
    """Require both label views and all three offsets for every batch and scene."""
    indexed, identifiers = {}, set()
    for row in rows:
        key = row["batch"], row["value_labels"], row["scene"], row["offset"]
        check(type(key[1]) is bool and type(key[2]) is int and type(key[3]) is int, "bad grouping key")
        check(key not in indexed and row["case_id"] not in identifiers, "duplicate chart")
        identifiers.add(row["case_id"])
        indexed[key] = row
    check(set(indexed) == set(product("AB", (False, True), SCENES, (-1, 0, 1))), "incomplete panel")
    for arm, _ in MODELS:
        for batch, labels in product("AB", (False, True)):
            states = []
            for scene, offset in product(SCENES, (-1, 0, 1)):
                item = indexed[batch, labels, scene, offset][arm]
                before, after = item["compare"]["correct"], item["subtract"]["correct"]
                check(type(before) is bool and type(after) is bool, "expected boolean correctness")
                states.append((before, after))
            yield batch, labels, states, states.count((True, False)), states.count((False, True))


def changes(folder):
    panels = list(groups(read(folder / "paired.jsonl")))
    limit = max(1, max(max(lost, gained) for _, _, _, lost, gained in panels))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 684" width="1040" height="684" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">从比较问句换成减法指令，答对题数怎样变化？</title>',
        '<desc id="desc">两批图按有无数值标注分组。左条为原先答对但改错的题，右条为原先答错但改对的题。'
        '右侧按场景逐题显示每次变化。</desc>',
        '<rect width="1040" height="684" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, value, size=16, color=INK, weight=400, anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')

    def rect(x, y, w, h, color, radius=2):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    text(22, 36, "从比较问句换成减法指令，答对题数怎样变化？", 24, INK, 700, "start")
    text(22, 67, "每行比较同一组 24 张图。两种问法均保留类别名，不提供读数。净变化等于改对数减去改错数。",
         16, MUTED, 400, "start")
    text(42, 107, "批次", 16, MUTED)
    text(106, 107, "标注", 16, MUTED)
    text(204, 107, "原问 → 减法", 16, MUTED)
    text(342, 107, "改错", 17, LOSS, 700)
    text(514, 107, "改对", 17, GAIN, 700)
    text(645, 107, "净变化", 16, MUTED)
    text(860, 94, "各场景的三道题", 16, MUTED)
    for scene in SCENES:
        text(734 + 36 * (scene - 1), 115, f"{scene:02d}", 14, MUTED)

    palette = {(True, False): LOSS, (False, True): GAIN, (True, True): KEPT, (False, False): MISSED}
    for model_index, (_, name) in enumerate(MODELS):
        top = 125 + model_index * 239
        rect(20, top, 1000, 33, "#e3edf3", 4)
        text(34, top + 23, name, 18, INK, 700, "start")
        rect(427, top + 39, 2, 184, "#96acba", 0)
        for i, (batch, labels, states, lost, gained) in enumerate(panels[4*model_index:4*model_index+4]):
            y = top + 59 + i * 48
            if i == 2:
                rect(20, y - 24, 1000, 1, "#ccdae2", 0)
            text(42, y + 6, batch, 17, INK, 600)
            text(106, y + 6, "有标注" if labels else "无标注")
            before = sum(a for a, _ in states)
            after = sum(b for _, b in states)
            text(204, y + 6, f"{before} → {after}", 18, INK, 600)
            for count, side, color in ((lost, -1, LOSS), (gained, 1, GAIN)):
                width = round(131 * count / limit)
                if width:
                    rect(426 - width if side < 0 else 430, y - 9, width, 18, color)
                text(428 + side * (width + 18), y + 6, count, 17, color if count else MUTED, 600)
            net = gained - lost
            text(645, y + 7, f"{net:+d}" if net else "0", 20,
                 GAIN if net > 0 else LOSS if net < 0 else MUTED, 700)
            for j, state in enumerate(states):
                x = 720 + 36 * (j // 3) + 10 * (j % 3)
                h = 24 if state[0] != state[1] else 12
                rect(x, y - h // 2, 8, h, palette[state])

    rect(20, 604, 1000, 1, "#c0d2de", 0)
    for i, (label, color) in enumerate((("改错", LOSS), ("改对", GAIN), ("一直对", KEPT), ("一直错", MISSED))):
        rect(22 + i * 100, 624, 14, 14, color)
        text(44 + i * 100, 637, label, 16, INK, 400, "start")
    text(442, 637, "每个场景从左到右依次为半格少 1、半格、半格多 1。", 16, MUTED, 400, "start")
    text(22, 666, "图上印出数值的归入有标注组。左右条形使用同一比例，条旁数字为题数。", 15, MUTED, 400, "start")
    svg.append("</g></svg>")
    data = ("\n".join(svg) + "\n").encode("utf-8")
    ElementTree.fromstring(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    folder = args.root / "scores"
    archive(folder, {"changes.svg": changes(folder)}, args.replay)
