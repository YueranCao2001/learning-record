"""Audit the primary note catalog with Python's standard library."""

import re
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = re.compile(r"^- (\d{4}-\d\d-\d\d)　\[(.+?)\]\(([^)]+\.md)\)$")
HEADER = re.compile(r"^# (\d{4})[-年](\d{1,2})[-月](\d{1,2})日?[ ：:]+(.+)$")


def entries(file, section):
    text = file.read_text(encoding="utf-8")
    if section:
        if text.count("\n## " + section + "\n") != 1:
            raise ValueError(f"{file.name}: expected one {section} section")
        text = text.split("\n## " + section + "\n", 1)[1].split("\n## ", 1)[0]
    for line in text.splitlines():
        match = ENTRY.fullmatch(line)
        if not match:
            if line.startswith("- ") and "daily/" in line:
                raise ValueError(f"unrecognized entry in {file.name}: {line}")
            continue
        stamp, title, link = match.groups()
        path = (file.parent / link).resolve()
        if not path.is_relative_to(ROOT / "daily") or not path.is_file():
            raise ValueError(f"invalid note target: {link}")
        key = path.relative_to(ROOT)
        d = date.fromisoformat(stamp)
        if key.parent != Path(d.strftime("daily/%Y/%m")) or not path.name.startswith(stamp + "-"):
            raise ValueError(f"date/path mismatch: {key}")
        h = HEADER.fullmatch(path.read_text(encoding="utf-8-sig").splitlines()[0])
        if not h or date(*map(int, h.groups()[:3])) != d or title != h[4].strip():
            raise ValueError(f"date/title mismatch: {key}")
        yield key


def audit(label, actual, expected):
    counts = Counter(actual)
    duplicates = [str(p) for p, n in counts.items() if n > 1]
    missing = sorted(map(str, expected - counts.keys()))
    extra = sorted(map(str, counts.keys() - expected))
    if duplicates or missing or extra:
        raise ValueError(f"{label}: missing={missing}, duplicates={duplicates}, extra={extra}")
    print(f"{label}: {len(counts)} unique, 0 missing, 0 duplicates")


def main():
    notes = {p.relative_to(ROOT) for p in (ROOT / "daily").rglob("*.md")}
    if not notes:
        raise ValueError("no notes found")
    audit("monthly index", entries(ROOT / "README.md", "当前主题"), notes)
    basics = list(entries(ROOT / "topics/foundations.md", None))
    projects = []
    for guide in sorted((ROOT / "practice").glob("*/engineering.md")):
        group = list(entries(guide, "实验索引"))
        if not group:
            raise ValueError(f"empty project index: {guide.parent.name}")
        projects.extend(group)
        print(f"{guide.parent.name}: {len(group)}")
    audit("primary categories", basics + projects, notes)
    print(f"methods={len(basics)}, projects={len(projects)}, dates={len({p.name[:10] for p in notes})}")


if __name__ == "__main__":
    main()
