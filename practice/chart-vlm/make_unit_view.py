"""Bundle exact unit-shift PNGs, both answers and reference values for local inspection."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

from build_unit_shift import ROOT, SPECS
from score_unit_shift import NAMES, PROJECT, check, check_hash, evaluate, load_json, prepare


def render(root, fixtures, compact=False):
    files = evaluate(root, True)
    for filename, data in files.items():
        check((root / "scores" / filename).read_bytes() == data, f"stale scores: {filename}")
    records = prepare()[2]["micro"]
    edges = {m: [json.loads(line) for line in files[m + "-pairs.jsonl"].splitlines()] for m in NAMES}
    images = load_json(ROOT / "inputs.json")["micro"]["images"]
    payload = {}
    for spec in load_json(SPECS["micro"][0])["scenes"]:
        sid = spec["scene_id"].replace("point-dev-", "unit-dev-")
        high, low, other = spec["indices"]
        target, fixed = (high, low) if spec["target_role"] == "high" else (low, high)
        source = spec["source"]
        layout = spec["layout"]
        left, _, right, _ = layout["plot"]
        xs = [left + round((i + .5) * ((right - left) / 5)) for i in range(5)]
        suffix = "带标注" if layout["annotate"] else "无标注"
        payload[sid] = dict(name=f'{sid[-2:]} · {source["title"]} · {suffix}', chart=spec["chart_type"],
                            x=xs, labels=source["labels"], unit=source["unit"], target=target, fixed=fixed,
                            images={}, pairs={})
        entry = payload[sid]
        for i, e in enumerate(edges["base"]):
            if e["scene_id"] != sid:
                continue
            a, b = e["case_ids"]
            kind = e["kind"]
            if compact and (kind == "distractor" or a[-1] == "1"):
                continue
            for k in (a, b):
                if k in entry["images"]:
                    continue
                case = records[k]
                path = fixtures / case["image_path"]
                check_hash(path, case["image_sha256"])
                entry["images"][k] = dict(src="data:image/png;base64," + b64encode(path.read_bytes()).decode(),
                                          v=case["values"], y=images[k]["y"])
            if kind == "distractor":
                title = "只移动无关点 · " + {"0": "原始", "1": "扩大后", "2": "缩小后"}[a[-2]]
            else:
                title = "差值" + ("扩大 1" if kind == "widen" else "缩小 1")
                if not compact:
                    title += " · " + ("原背景" if a[-1] == "0" else "无关点已移动")
            answers = {}
            for name in NAMES:
                row = edges[name][i]
                check(row["case_ids"] == [a, b] and row["truth"] == e["truth"], "unmatched cases")
                answers[name] = row["observed"]
            entry["pairs"][a[-2:] + "-" + b[-2:]] = dict(
                label=title, kind=kind, ids=[a, b], index=other if kind == "distractor" else target,
                truth=e["truth"], **answers)
        check(len(entry["pairs"]) == (2 if compact else 7), "pair coverage")
    template = (PROJECT / "unit_view.html").read_text("utf8")
    check(template.count("__UNIT_PAYLOAD__") == 1, "template mismatch")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    view = template.replace("__UNIT_PAYLOAD__", encoded)
    if compact:
        check(len(view.encode()) < 1_000_000, "compact preview too large")
        return view
    shell = (PROJECT / "tick_view.html").read_text("utf8")
    head = shell.split("<!-- comparison-start -->")[0]
    tail = shell.split("<!-- comparison-end -->")[-1]
    return head.replace("图表刻度对照", "单点移动对照") + view + tail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "fixtures", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    html = render(args.root, args.fixtures, args.compact)
    with args.output.open("xb") as handle:
        handle.write(html.encode())
    print("Verified original images and all archived results.")
