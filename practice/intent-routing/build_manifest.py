"""Rebuild the intent-routing split manifest from the pinned CLINC150 source."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE

REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
SOURCE_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
SEED = "20261130"
SAME_DOMAIN_INTENTS = ("freeze_account", "pin_change", "new_card", "damaged_card")

# The order sets the precedence of a duplicate before sampling the quotas.
GROUPS = {
    "test": {"test": dict.fromkeys(IN_SCOPE_INTENTS, 30), "oos_test": {"oos": 200}},
    "same_domain_oos": {"test": dict.fromkeys(SAME_DOMAIN_INTENTS, 10)},
    "validation": {"val": dict.fromkeys(IN_SCOPE_INTENTS, 20), "oos_val": {"oos": 100}},
    "train": {"train": dict.fromkeys(IN_SCOPE_INTENTS, 50), "oos_train": {"oos": 100}},
}


@dataclass(frozen=True)
class Candidate:
    group: str
    sample_id: str
    source_intent: str
    expected_intent: str
    normalized_text: str

    def sample(self) -> dict[str, str]:
        return {
            "sample_id": self.sample_id,
            "expected_intent": self.expected_intent,
            "source_intent": self.source_intent,
        }


def normalize_query(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def collect_candidates(corpus: dict[str, list]) -> list[Candidate]:
    candidates = []
    for group, quotas in GROUPS.items():
        for source_split, label_quotas in quotas.items():
            for index, (query, label) in enumerate(corpus[source_split]):
                if label not in label_quotas:
                    continue
                sample_id = f"{source_split}:{index}"
                normalized_text = normalize_query(query)
                if not normalized_text:
                    raise ValueError(f"Empty normalized text: {sample_id}")
                expected = label if label in IN_SCOPE_INTENTS else OUT_OF_SCOPE
                candidates.append(Candidate(group, sample_id, label, expected, normalized_text))
    return candidates


def deduplicate(candidates: list[Candidate]) -> tuple[list[Candidate], list[dict]]:
    by_text = defaultdict(list)
    for candidate in candidates:
        by_text[candidate.normalized_text].append(candidate)
    retained, exclusions = [], []
    for matches in by_text.values():
        first, *duplicates = matches
        if len({match.expected_intent for match in matches}) > 1:
            exclusions.append({
                "reason": "label_conflict",
                "excluded_sample_ids": [match.sample_id for match in matches],
            })
            continue
        retained.append(first)
        if duplicates:
            exclusions.append({
                "reason": "duplicate_query",
                "retained_sample_id": first.sample_id,
                "excluded_sample_ids": [duplicate.sample_id for duplicate in duplicates],
            })
    return retained, exclusions


def sample_rank(candidate: Candidate) -> tuple[str, str]:
    digest = hashlib.sha256(f"{SEED}:{candidate.sample_id}".encode("utf-8")).hexdigest()
    return digest, candidate.sample_id


def build_manifest(raw: bytes) -> dict:
    source_hash = hashlib.sha256(raw).hexdigest()
    if source_hash != SOURCE_SHA256:
        raise ValueError(f"Source SHA-256 mismatch: expected {SOURCE_SHA256}, got {source_hash}")

    raw_candidates = collect_candidates(json.loads(raw))
    deduplicated, exclusions = deduplicate(raw_candidates)
    by_label = defaultdict(list)
    for candidate in deduplicated:
        by_label[candidate.group, candidate.source_intent].append(candidate)

    splits = {}
    for group, source_quotas in GROUPS.items():
        quotas = {label: count for counts in source_quotas.values() for label, count in counts.items()}
        selected, source_counts, shortfalls = [], {}, {}
        for label, quota in quotas.items():
            group_candidates = sorted(by_label[group, label], key=sample_rank)
            rows = group_candidates[:quota]
            selected.extend(rows)
            source_counts[label] = len(rows)
            if len(rows) < quota:
                shortfalls[label] = quota - len(rows)
        splits[group] = {
            "count": len(selected),
            "counts": dict(sorted(Counter(row.expected_intent for row in selected).items())),
            "source_intent_counts": source_counts,
            "shortfalls": shortfalls,
            "samples": [row.sample() for row in selected],
        }

    exclusion_counts = Counter()
    for exclusion in exclusions:
        exclusion_counts[exclusion["reason"]] += len(exclusion["excluded_sample_ids"])
    return {
        "schema_version": 1,
        "source": {
            "dataset": "CLINC150",
            "authors": [
                "Stefan Larson", "Anish Mahendran", "Joseph J. Peper", "Christopher Clarke",
                "Andrew Lee", "Parker Hill", "Jonathan K. Kummerfeld", "Kevin Leach",
                "Michael A. Laurenzano", "Lingjia Tang", "Jason Mars",
            ],
            "citation_url": "https://aclanthology.org/D19-1131/",
            "revision": REVISION,
            "path": "data/data_full.json",
            "url": f"https://raw.githubusercontent.com/clinc/oos-eval/{REVISION}/data/data_full.json",
            "sha256": source_hash,
            "license": "CC BY 3.0",
            "license_url": f"https://github.com/clinc/oos-eval/blob/{REVISION}/LICENSE",
        },
        "protocol": {
            "seed": SEED,
            "sample_id": "original_split:zero_based_row_index",
            "rank": "SHA-256(20261130:sample_id) ascending within split and source intent",
            "normalization": "Unicode NFKC, casefold, collapse whitespace",
            "duplicate_priority": list(GROUPS),
            "same_group_duplicate": "Keep the first candidate in original source order.",
            "label_conflict": "Exclude every occurrence when normalized text has differing project labels.",
            "mapped_to_out_of_scope": ["oos", *SAME_DOMAIN_INTENTS],
            "quotas_by_source_split": GROUPS,
        },
        "deduplication": {
            "eligible_before": len(raw_candidates),
            "eligible_after": len(deduplicated),
            "excluded_rows_by_reason": {
                reason: exclusion_counts[reason] for reason in ("duplicate_query", "label_conflict")
            },
            "exclusions": exclusions,
        },
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned CLINC150 data_full.json")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest JSON")
    args = parser.parse_args()

    manifest = build_manifest(args.source.read_bytes())
    rendered = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
    args.output.write_bytes((rendered + "\n").encode("utf-8"))
    print(json.dumps({
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "counts": {group: split["count"] for group, split in manifest["splits"].items()},
        "excluded_rows_by_reason": manifest["deduplication"]["excluded_rows_by_reason"],
    }))


if __name__ == "__main__":
    main()
