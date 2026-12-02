"""Freeze a split for the NIST Nestor v0.3 excavator work order CSV."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata


SOURCE_REVISION = "d5928c312e072760e39d1b1b2d24f37c32166756"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/usnistgov/nestor/{SOURCE_REVISION}/"
    "nestor/datasets/excavators.csv"
)
SOURCE_SHA256 = "9f788e2ef393e9f98595b4dfa40c3b75e5f4b4ec8e91d44fcfb6c4302a34890e"
SOURCE_COLUMNS = ["BscStartDate", "Asset", "OriginalShorttext", "PMType", "Cost"]
ASSETS = {"train": "ABC", "dev": "D", "test": "E"}
PRIORITY = ("test", "dev", "train")


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def read_source(source_path):
    """Return source records keyed by one-based logical record ID."""
    raw = Path(source_path).read_bytes()
    if digest(raw) != SOURCE_SHA256:
        raise ValueError("Source SHA-256 differs from the pinned Nestor CSV")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if reader.fieldnames != SOURCE_COLUMNS:
        raise ValueError("Unexpected Nestor CSV columns")
    records = {}
    for source_row, row in enumerate(reader, 1):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV record {source_row}")
        sample_id = f"nestor:{source_row}"
        records[sample_id] = {
            "sample_id": sample_id,
            "source_row": source_row,
            "asset": row["Asset"],
            "text": row["OriginalShorttext"],
        }
    if {row["asset"] for row in records.values()} != set("ABCDE"):
        raise ValueError("Unexpected set of Nestor assets")
    return records


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def trigrams(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def split_records(records):
    splits = {name: [] for name in ASSETS}
    excluded = {name: Counter() for name in ASSETS}
    higher_exact = set()
    higher_sorted_tokens = set()
    higher_grams = {}
    gram_index = defaultdict(set)

    for split in PRIORITY:
        current_exact = set()
        for row in records.values():
            if row["asset"] not in ASSETS[split]:
                continue
            normalized = normalize(row["text"])
            if not normalized:
                excluded[split]["empty_normalized_text"] += 1
                continue
            if normalized in higher_exact:
                excluded[split]["exact_in_higher_priority_split"] += 1
                continue
            if normalized in current_exact:
                excluded[split]["exact_in_same_split"] += 1
                continue
            tokens = tuple(sorted(normalized.split()))
            grams = trigrams(normalized)
            candidates = set().union(*(gram_index.get(gram, ()) for gram in grams))
            if tokens in higher_sorted_tokens or any(
                4 * len(grams & higher_grams[other]) >= 3 * len(grams | higher_grams[other])
                for other in candidates
            ):
                excluded[split]["near_in_higher_priority_split"] += 1
                continue
            current_exact.add(normalized)
            splits[split].append({
                "sample_id": row["sample_id"],
                "source_row": row["source_row"],
                "asset": row["asset"],
                "normalized_sha256": digest(normalized.encode("utf-8")),
            })
        for normalized in current_exact:
            higher_exact.add(normalized)
            higher_sorted_tokens.add(tuple(sorted(normalized.split())))
            grams = trigrams(normalized)
            higher_grams[normalized] = grams
            for gram in grams:
                gram_index[gram].add(normalized)

    if not all(splits.values()):
        raise ValueError("One or more splits are empty")
    if sum(len(rows) for rows in splits.values()) + sum(
        sum(counts.values()) for counts in excluded.values()
    ) != len(records):
        raise ValueError("Split counts do not account for all source records")
    return splits, excluded


def build_manifest(records):
    splits, excluded = split_records(records)
    return {
        "schema_version": 1,
        "source": {
            "name": "NIST Nestor v0.3 bundled raw excavator maintenance work orders",
            "revision": SOURCE_REVISION,
            "url": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "documentation": "https://nestor.readthedocs.io/en/latest/how_to_guide/tutorial.html",
            "encoding": "utf-8-sig",
            "columns": SOURCE_COLUMNS,
            "source_row_base": 1,
            "rows": len(records),
            "asset_counts": dict(sorted(Counter(row["asset"] for row in records.values()).items())),
        },
        "split_policy": {
            "assets": {name: list(assets) for name, assets in ASSETS.items()},
            "priority": list(PRIORITY),
            "normalization": "Unicode NFKC and casefold. Join alphanumeric runs with single spaces.",
            "exact": "Keep first source record per split and prefer retained higher-priority matches.",
            "near": "Across splits only. Compare to retained higher-priority records. "
                    "Same sorted tokens or character trigram set Jaccard >= 0.75.",
        },
        "counts": {
            name: {
                "retained": len(rows),
                "by_asset": dict(sorted(Counter(row["asset"] for row in rows).items())),
                "excluded": dict(sorted(excluded[name].items())),
            }
            for name, rows in splits.items()
        },
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned Nestor raw CSV")
    parser.add_argument("--manifest", type=Path, required=True, help="Text-free JSON split manifest")
    parser.add_argument("--dev-rows", type=Path, help="Optional local-only JSONL dev records for annotation")
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.source, args.manifest, args.dev_rows) if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("Source, manifest and dev rows must use different paths")

    records = read_source(args.source)
    manifest = build_manifest(records)
    rendered = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_bytes(rendered)
    if args.dev_rows:
        args.dev_rows.parent.mkdir(parents=True, exist_ok=True)
        with args.dev_rows.open("w", encoding="utf-8", newline="\n") as out:
            for row in manifest["splits"]["dev"]:
                out.write(json.dumps(records[row["sample_id"]], ensure_ascii=False) + "\n")
    print(json.dumps({"manifest_sha256": digest(rendered), "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
