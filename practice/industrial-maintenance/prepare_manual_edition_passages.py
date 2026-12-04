"""Rebuild the older support corpus from its pinned publisher PDF."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_manual_passages import build_passages, encode_passages


def build_edition_passages(pdf_path, extraction):
    data = build_passages(pdf_path, extraction)
    return {"source": extraction["source"], **data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pdf", "index", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads(args.index.read_bytes())
    extraction = index["older_extraction"]
    edition = extraction["source"]["edition"]
    expected = index["editions"][edition]["source_passages_sha256"]
    content = encode_passages(build_edition_passages(args.pdf, extraction))
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Rebuilt passages differ from the frozen older edition corpus")
    with args.output.open("xb") as file:
        file.write(content)
    print(f"Verified {len(extraction['extraction']['passage_specs'])} passages for {edition}")


if __name__ == "__main__":
    main()
