"""Freeze a fresh intent-routing confirmation set from the pinned CLINC150 source."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_manifest import Candidate, SAME_DOMAIN_INTENTS, SOURCE_SHA256, deduplicate, normalize_query
from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE

SEED = "20261201-confirm-v2"
PROJECT = Path(__file__).resolve().parent
PRIOR_MANIFEST_SHA256 = "34b834a8797b8703eab8ca9d31312e17593d1aa87ba85e0bbf010a8d6bae32d1"
GROUPS = {
    "test": {"train": dict.fromkeys(IN_SCOPE_INTENTS, 30), "oos_test": {"oos": 200}},
    "same_domain_oos": {"test": dict.fromkeys(SAME_DOMAIN_INTENTS, 10)},
}


def prior_coverage(corpus: dict, prior: dict) -> tuple[set[str], set[str]]:
    ids = set()
    texts = set()
    for split in prior["splits"].values():
        for row in split["samples"]:
            sample_id = row["sample_id"]
            source_split, index = sample_id.split(":")
            query, source_intent = corpus[source_split][int(index)]
            if source_intent != row["source_intent"]:
                raise ValueError(f"Prior manifest source label mismatch: {sample_id}")
            ids.add(sample_id)
            texts.add(normalize_query(query))
    if len(ids) != 1540 or len(texts) != 1540 or "" in texts:
        raise ValueError("Expected 1540 prior accepted IDs with unique, nonempty normalized text")
    return ids, texts


def collect_unused(corpus: dict, prior_ids: set[str], prior_texts: set[str]) -> tuple[list[Candidate], Counter]:
    candidates = []
    excluded = Counter()
    for group, source_quotas in GROUPS.items():
        for source_split, quotas in source_quotas.items():
            for index, (query, label) in enumerate(corpus[source_split]):
                if label not in quotas:
                    continue
                sample_id = f"{source_split}:{index}"
                normalized = normalize_query(query)
                if not normalized:
                    raise ValueError(f"Empty normalized text: {sample_id}")
                if sample_id in prior_ids:
                    excluded["prior_id"] += 1
                    continue
                if normalized in prior_texts:
                    excluded["prior_normalized_text"] += 1
                    continue
                expected = label if label in IN_SCOPE_INTENTS else OUT_OF_SCOPE
                candidates.append(Candidate(group, sample_id, label, expected, normalized))
    return candidates, excluded


def sample_rank(row: Candidate) -> tuple[str, str]:
    return hashlib.sha256(f"{SEED}:{row.sample_id}".encode("utf-8")).hexdigest(), row.sample_id


def build_confirmation_manifest(raw: bytes, prior_raw: bytes) -> dict:
    raw_sha = hashlib.sha256(raw).hexdigest()
    prior_sha = hashlib.sha256(prior_raw).hexdigest()
    if prior_sha != PRIOR_MANIFEST_SHA256:
        raise ValueError(f"Prior manifest SHA-256 mismatch: {prior_sha}")
    prior = json.loads(prior_raw)
    if raw_sha != SOURCE_SHA256 or raw_sha != prior["source"]["sha256"]:
        raise ValueError(f"Pinned CLINC150 source SHA-256 mismatch: {raw_sha}")
    corpus = json.loads(raw)
    prior_ids, prior_texts = prior_coverage(corpus, prior)
    candidates, excluded = collect_unused(corpus, prior_ids, prior_texts)
    retained, duplicate_details = deduplicate(candidates)
    for item in duplicate_details:
        excluded[item["reason"]] += len(item["excluded_sample_ids"])

    strata = defaultdict(list)
    for row in retained:
        strata[row.group, row.source_intent].append(row)
    splits = {}
    for group, source_quotas in GROUPS.items():
        selected, source_counts = [], {}
        for quotas in source_quotas.values():
            for label, quota in quotas.items():
                rows = sorted(strata[group, label], key=sample_rank)
                if len(rows) < quota:
                    raise ValueError(f"Shortfall for {group}/{label}: need {quota}, found {len(rows)}")
                selected.extend(rows[:quota])
                source_counts[label] = quota
        splits[group] = {
            "count": len(selected),
            "counts": dict(sorted(Counter(row.expected_intent for row in selected).items())),
            "source_intent_counts": source_counts,
            "samples": [row.sample() for row in selected],
        }

    return {
        "schema_version": 1,
        "source": prior["source"],
        "prior_manifest": {
            "path": "data_manifest.json",
            "sha256": prior_sha,
            "accepted_rows": len(prior_ids),
            "normalized_texts": len(prior_texts),
        },
        "protocol": {
            "seed": SEED,
            "sample_id": "original_split:zero_based_row_index",
            "rank": "SHA-256(seed:sample_id) ascending within confirmation split and source label",
            "normalization": "Unicode NFKC, casefold, collapse whitespace",
            "prior_exclusion": "Union of IDs and normalized text from all four prior manifest splits",
            "duplicate_priority": list(GROUPS),
            "label_conflict": "Exclude all occurrences of a normalized text with different project labels",
            "quotas_by_source_split": GROUPS,
        },
        "deduplication": {
            "eligible_after_prior_exclusion": len(candidates),
            "eligible_after_deduplication": len(retained),
            "excluded_rows_by_reason": {
                reason: excluded[reason] for reason in (
                    "prior_id", "prior_normalized_text", "duplicate_query", "label_conflict",
                )
            },
            "duplicate_details": duplicate_details,
        },
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned CLINC150 data_full.json")
    parser.add_argument("--prior-manifest", type=Path, default=PROJECT / "data_manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_confirmation_manifest(args.source.read_bytes(), args.prior_manifest.read_bytes())
    rendered = (json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(rendered)
    print(json.dumps({
        "output": str(args.output),
        "sha256": hashlib.sha256(rendered).hexdigest(),
        "counts": {split: part["count"] for split, part in manifest["splits"].items()},
        "excluded_rows_by_reason": manifest["deduplication"]["excluded_rows_by_reason"],
    }))


if __name__ == "__main__":
    main()
