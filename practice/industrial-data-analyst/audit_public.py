"""Verify a published CSV and report aggregates only. No operator text is exported."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path

URL = "https://zenodo.org/records/17855209/files/DowntimeDataset.csv?download=1"
DIGEST = "4664bc533007cf3058759da9540b80280f681a4c71f75c703b8e7385c208950e"
ARTIFACT = Path(__file__).resolve().parent / "results/2026-12-27/public.json"


def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected source revision")
    events, locations, kinds = [], set(), Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            start = datetime.fromisoformat(row["StopStartTime"])
            end = datetime.fromisoformat(row["StopEndTime"])
            duration = Decimal(row["StopDuration(min)"])
            events.append((start, end, duration))
            locations.add(row["StopLocation"])
            kinds[row["StopType"]] += 1
    gaps = [duration - Decimal(int((end-start).total_seconds()))/60 for start, end, duration in events]
    total = sum(duration for _, _, duration in events)
    return {
        "source": URL, "sha256": DIGEST,
        "credit": "Panos Ntoas, Overall Equipment Effectiveness and Downtime datasets in Heavy Clay production line, Zenodo. DOI 10.5281/zenodo.17855209. CC BY 4.0.",
        "scope": "one published line; only aggregate measurements; no free text or model evaluation",
        "rows": len(events), "locations": len(locations), "by_type": dict(sorted(kinds.items())),
        "start": min(a for a, _, _ in events).isoformat(), "end": max(b for _, b, _ in events).isoformat(),
        "reported_minutes": str(total), "timestamp_minutes": int(total - sum(gaps)),
        "delta_reported_minus_timestamp": str(sum(gaps)),
        "different_rows": sum(g != 0 for g in gaps),
        "min_delta": str(min(gaps)), "max_delta": str(max(gaps)),
        "different_calendar_days": sum(a.date() != b.date() for a, b, _ in events),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = audit(args.csv)
    if args.save:
        ARTIFACT.write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode())
    elif result != json.loads(ARTIFACT.read_text(encoding="utf8")):
        raise SystemExit("public data summary differs")
    print(json.dumps(result, ensure_ascii=False, indent=2))
