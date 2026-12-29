"""Build a static, synthetic dashboard in a new directory. Does not upload anything."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from case_replay import CASES, replay
from dashboard_data import CAUSES, DAYS, LINES, build_dashboard


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "space.html"
CARD = """---
title: Industrial Downtime Analyst
emoji: 📊
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
short_description: Explore synthetic downtime and 16 archived tool calls
---

# 产线停机分析

静态演示 · 合成数据 · 16 个固定开发案例。页面不调用模型，不连接数据库，也不执行 SQL。

**运行看板**　浏览器根据筛选条件重新汇总合成事件。全周涉及 32 次停机，累计 1,475 产线分钟。两次跨日停机使各日涉及次数相加得到 34。

**问答回放**　案例、模型输出、SQL、执行次数和结果均为只读存档。页面显示的是打包前核验的结果。看板筛选不会改变案例的原始快照。先选 P07 查看 B 线分组统计，再比较 D14 的一行两个零和 D16 的空名单。

[项目源码、运行步骤和复验](https://github.com/YueranCao2001/learning-record/tree/main/practice/industrial-data-analyst)
"""
PRIVATE = re.compile(
    r"(?<!\w)[a-z]:[\\/]|/(?:users|home)/[^/\s]+/|"
    r"hf_[a-z0-9]{18,}|gh[pousr]_\w{16,}|github_pat_\w{20,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|Authorization\s*:\s*Bearer\s+\S+|"
    r"\bREPORT_(?:SNAPSHOT|PYTHON)\b|\bholdout(?:_events)?\.json\b", re.I)


def payload():
    """Validate the original responses locally. Only frozen results reach the client."""
    events = json.loads((ROOT / "data/dev_events.json").read_text(encoding="utf-8"))
    week = build_dashboard(events, DAYS[0], DAYS[-1], LINES, CAUSES)
    if len(CASES) != 16 or len(set(CASES)) != 16:
        raise ValueError("Review the fixed sample list before publishing")
    cases = [replay(uid) for uid in CASES]
    if any(r["snapshot"] not in ("dev_events.json", "check28_events.json") for r in cases):
        raise ValueError("Unexpected source in public cases")
    return {"week": week, "cases": cases}


def build(destination: Path):
    # Only these named assets are exported. Normalize platform-specific newlines before hashing.
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    files = {
        "index.html": PAGE.read_text(encoding="utf-8").encode("utf-8"),
        "data.js": ("window.REPORT = " + data + ";\n").encode("utf-8"),
        "README.md": CARD.encode("utf-8"),
    }
    for name, content in files.items():
        if PRIVATE.search(content.decode("utf-8")):
            raise ValueError(f"Unexpected private marker in {name}")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode("ascii")
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (destination / name).write_bytes(content)
    return sorted(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    for filename in build(parser.parse_args().destination):
        print(filename)
