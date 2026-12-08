"""Generate the second, independently scoped chart holdout."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import random

import PIL

from build_release_data import Layout, Source, TASKS, make_pair, render


SEED = 531047
PALETTE = ("#14594B", "#9E3C25")
LAYOUTS = (
    Layout("confirm-right-ivory80", (768, 490), (129, 142, 715, 394), 10, 80, False, True, "#FFF9EF"),
    Layout("confirm-center-blue160-labels", (708, 432), (92, 113, 661, 340), 20, 160, True, False, "#EDF3FF"),
)
SOURCES = {
    "bar": (
        Source("confirm-birds", "湿地观察点鸟类记录", "只", ("鹭栖台", "沙洲点", "青芦湾", "南沼区", "岛林边")),
        Source("confirm-packaging", "转运耗材领用量", "卷", ("隔层带", "封边带", "气泡膜", "内衬箔", "防潮纸")),
        Source("confirm-seeds", "冷藏种源样本数量", "袋", ("荞麦", "莜麦", "黍米", "高粱", "苜蓿")),
    ),
    "line": (
        Source("confirm-robotics", "演示操作累计记录", "次", ("上电", "巡线", "举升", "归仓", "停机")),
        Source("confirm-market", "集市筹备时段箱数", "箱", ("晨市前", "清点时", "布摊后", "午盘前", "收档时")),
        Source("confirm-hiking", "徒步活动各环节登记人数", "人", ("预选", "面核", "签到", "步测", "合队")),
    ),
}


def build(output: Path, font: Path):
    rng = random.Random(SEED)
    folder = output / "holdout"
    (folder / "images").mkdir(parents=True)
    rows = []
    figures = set()
    for chart, sources in SOURCES.items():
        for kind in ("value_change", "palette_change"):
            for task_index, task in enumerate(TASKS):
                for layout_index, layout in enumerate(LAYOUTS):
                    source = sources[(task_index + layout_index + (kind == "palette_change")) % len(sources)]
                    while True:
                        question, values, changed, answer, changed_answer = make_pair(rng, "holdout", source, layout, task)
                        first = (values, PALETTE[0], answer)
                        second = (changed, PALETTE[0], changed_answer) if kind == "value_change" else (values, PALETTE[1], answer)
                        pair_figures = {(chart, source.group, layout.family, tuple(data), color)
                                        for data, color, _ in (first, second)}
                        if not figures.intersection(pair_figures):
                            figures.update(pair_figures)
                            break
                    if task == "highest":
                        question = "找出图里读数最大的项目，回答其横轴标签。"
                    pair_id = f"confirm-{len(rows) // 2 + 1:02d}"
                    for suffix, (data, color, expected) in zip(("a", "b"), (first, second), strict=True):
                        case_id = f"{pair_id}-{suffix}"
                        image_path = f"images/{case_id}.png"
                        image = folder / image_path
                        render(image, chart, source, layout, data, color, font)
                        rows.append({
                            "case_id": case_id, "pair_id": pair_id, "split": "holdout", "pair_kind": kind,
                            "chart_type": chart, "question": question,
                            "answer_type": "integer" if isinstance(expected, int) else "label",
                            "expected": expected, "unit": source.unit if isinstance(expected, int) else None,
                            "image_path": image_path, "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                            "template_family": layout.family, "source_group": source.group, "task": task,
                            "value_labels": layout.annotate,
                        })
    manifest = folder / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
                        encoding="utf-8", newline="\n")
    receipt = {
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "renderer_sha256": hashlib.sha256(Path(__file__).with_name("build_release_data.py").read_bytes()).hexdigest(),
        "font_sha256": hashlib.sha256(font.read_bytes()).hexdigest(),
        "font_filename": font.name, "python": platform.python_version(), "pillow": PIL.__version__,
        "seed": SEED, "series_palette": list(PALETTE), "axis_limits": [layout.top_tick for layout in LAYOUTS],
        "case_count": len(rows), "pair_count": len(rows) // 2,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "template_families": dict(Counter(row["template_family"] for row in rows)),
        "source_groups": dict(Counter(row["source_group"] for row in rows)),
        "by_chart_type": dict(Counter(row["chart_type"] for row in rows)),
        "by_pair_kind": dict(Counter(row["pair_kind"] for row in rows)),
        "by_task": dict(Counter(row["task"] for row in rows)),
    }
    (output / "data-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8", newline="\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"choose a new output folder: {args.output}")
    if not args.font.is_file():
        parser.error("a readable Simplified Chinese font is required")
    receipt = build(args.output, args.font)
    print("confirmation", receipt["case_count"], receipt["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()
