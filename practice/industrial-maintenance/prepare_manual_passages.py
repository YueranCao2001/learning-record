"""Build locally indexed text from the frozen manual's page and line ranges."""

import argparse
import hashlib
import json
from pathlib import Path


def normalize_line(line):
    return " ".join(line.split())


def build_passages(pdf_path, protocol):
    import pdfplumber

    source = protocol["source"]
    extraction = protocol["extraction"]
    if pdfplumber.__version__ != extraction["pdfplumber_version"]:
        raise ValueError("Use the frozen pdfplumber version")
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != source["pdf_sha256"]:
        raise ValueError("Manual PDF bytes differ from the frozen source")
    results = []
    page_lines = {}
    left, top, right_inset, bottom_inset = extraction["crop_points"]
    with pdfplumber.open(pdf_path) as pdf:
        if len(pdf.pages) != source["pdf_pages"]:
            raise ValueError("Unexpected PDF page count")
        for spec in extraction["passage_specs"]:
            number = spec["page"]
            if number not in page_lines:
                page = pdf.pages[number - 1]
                body = page.crop((left, top, page.width - right_inset, page.height - bottom_inset))
                extracted = body.extract_text(x_tolerance=2, y_tolerance=3)
                page_lines[number] = extracted.splitlines() if extracted else []
            start, end = spec["lines"]
            lines = page_lines[number]
            if not 1 <= start <= end <= len(lines):
                raise ValueError(f"Invalid page line range for {spec['id']}")
            content = "\n".join(normalize_line(line) for line in lines[start - 1:end])
            if not content.strip() or len(content) > protocol["retrieval"]["max_passage_chars"]:
                raise ValueError(f"Passage empty or too long: {spec['id']}")
            results.append({
                "id": spec["id"], "model": source["model"], "edition": source["edition"],
                "page": number, "printed_page": spec["printed_page"], "section": spec["section"],
                "text": content,
            })
    if len({row["id"] for row in results}) != len(results):
        raise ValueError("Passage IDs must be distinct")
    return {"passages": results}


def encode_passages(payload):
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pdf", "protocol", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_bytes())
    data = encode_passages(build_passages(args.pdf, protocol))
    if hashlib.sha256(data).hexdigest() != protocol["passages_sha256"]:
        raise ValueError("Rebuilt passage bytes differ from the frozen corpus")
    with args.output.open("xb") as file:
        file.write(data)
    print(f"Verified {len(protocol['extraction']['passage_specs'])} passages")


if __name__ == "__main__":
    main()
