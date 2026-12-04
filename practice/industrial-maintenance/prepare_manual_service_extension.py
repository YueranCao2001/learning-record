"""Rebuild the same-topic fault history extension from the two frozen PDFs."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_manual_passages import build_passages, encode_passages


EDITIONS = ("01/2018", "03/2024")


def build_service_extension(manifest, pdf_paths):
    passages = []
    for edition in EDITIONS:
        entry = manifest["editions"][edition]
        document_id = entry["source"]["document_id"]
        rows = build_passages(pdf_paths[edition], entry)["passages"]
        passages.extend({**row, "document_id": document_id} for row in rows)
    return {"passages": passages}


def load_service_extension(path, manifest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["passages_sha256"]:
        raise ValueError("Fault history passage bundle differs from the frozen source manifest")
    passages = json.loads(content)["passages"]
    specs = {
        spec["id"]: (entry["source"], spec)
        for entry in manifest["editions"].values()
        for spec in entry["extraction"]["passage_specs"]
    }
    if len(passages) != len(specs) or set(specs) != {row["id"] for row in passages}:
        raise ValueError("Fault history passage identifiers differ from the frozen source list")
    for row in passages:
        source, spec = specs[row["id"]]
        if any(row[key] != source[key] for key in ("model", "edition", "document_id")) or any(
            row[key] != spec[key] for key in ("page", "printed_page", "section")
        ):
            raise ValueError(f"Fault history metadata differs for {row['id']}")
        if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != spec["text_sha256"]:
            raise ValueError(f"Fault history text fingerprint differs for {row['id']}")
    return passages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("older-pdf", "current-pdf", "manifest", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    documents = dict(zip(EDITIONS, (args.older_pdf, args.current_pdf), strict=True))
    bundle = build_service_extension(manifest, documents)
    content = encode_passages(bundle)
    if hashlib.sha256(content).hexdigest() != manifest["passages_sha256"]:
        raise ValueError("Rebuilt fault history passages differ from the frozen bundle")
    with args.output.open("xb") as file:
        file.write(content)
    print(f"Verified {len(bundle['passages'])} same-topic fault history passages")


if __name__ == "__main__":
    main()
