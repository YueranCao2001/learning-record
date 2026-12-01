"""Verify downloaded release bytes and replay archived validation batches offline."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, sha256, write_json


RESULTS = PROJECT / "results" / "2026-12-01"
PROBE_ANCHORS = ("val:744", "oos_val:99")
GITHUB_EVALUATION_COMMIT = "13e2e10e61c10697ee2ac58b556eb47158c63bc0"
GITHUB_MODEL_CARD_COMMIT = "28901c10f47fd447432182057fe03679b09cfd62"


def verify_files(downloaded, receipt, protocol):
    repo_id = receipt.get("repo_id")
    revision = receipt.get("revision")
    if not isinstance(repo_id, str) or not re.fullmatch(r"[^/\s]+/[^/\s]+", repo_id):
        raise ValueError("Receipt must identify a repository as owner/name")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Receipt must contain a full Hugging Face commit SHA")
    if receipt.get("private") is not True or receipt.get("verified_remote_tree") is not True:
        raise ValueError("Receipt must verify the private repository and its pinned file tree")

    train = RESULTS / "candidate" / "train_summary.json"
    validation = RESULTS / "candidate" / "candidate-dev-summary.json"
    fixed = RESULTS / "fixed-test" / "eval_summary.json"
    training, development, evaluation = (json.loads(path.read_bytes()) for path in (train, validation, fixed))
    adapter_hashes = training["adapter_sha256"]
    if set(adapter_hashes) != set(ADAPTER_FILES):
        raise ValueError("Training archive must describe both adapter files")
    frozen = {
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "protocol_sha256": sha256(PROJECT / "protocol.json"),
        "manifest_sha256": sha256(PROJECT / "data_manifest.json"),
        "adapter_sha256": adapter_hashes,
    }
    for record in (training, development, evaluation):
        if any(record.get(key) != value for key, value in frozen.items()):
            raise ValueError("Training, validation and fixed test must identify the same frozen adapter")
    if (
        development["train_summary_sha256"] != sha256(train)
        or evaluation["train_summary_sha256"] != sha256(train)
        or evaluation["candidate_validation_sha256"] != sha256(validation)
    ):
        raise ValueError("Evaluation summaries do not link to the frozen training and validation records")
    expected = {
        **adapter_hashes,
        "README.md": sha256(PROJECT / "model-card-draft.md"),
        "eval_summary.json": sha256(fixed),
    }
    if receipt.get("files_sha256") != expected:
        raise ValueError("Remote receipt differs from the frozen release files")
    for name, digest in expected.items():
        if sha256(downloaded / name) != digest:
            raise ValueError(f"Downloaded SHA-256 mismatch for {name}")
    return frozen, development, evaluation


def select_batches(development, batch_size):
    archive = RESULTS / "candidate" / "candidate-dev.jsonl"
    if sha256(archive) != development["candidate_predictions_sha256"]:
        raise ValueError("Archived validation replies differ from their recorded SHA-256")
    rows = [json.loads(line) for line in archive.read_bytes().splitlines()]
    manifest = json.loads((PROJECT / "data_manifest.json").read_bytes())
    expected = [
        (row["sample_id"], row["expected_intent"])
        for row in manifest["splits"]["validation"]["samples"]
    ]
    if [(row["sample_id"], row["expected_intent"]) for row in rows] != expected:
        raise ValueError("Archived validation subjects and references differ from the original order")
    positions = {row["sample_id"]: index for index, row in enumerate(rows)}
    starts = sorted({positions[sample_id] // batch_size * batch_size for sample_id in PROBE_ANCHORS})
    batches = [rows[start:start + batch_size] for start in starts]
    if any(len(batch) != batch_size for batch in batches):
        raise ValueError("Release probes must preserve complete original validation batches")
    return [row for batch in batches for row in batch], [[start + 1, start + batch_size] for start in starts]


def replay_download(args, probes, frozen):
    probe_ids = [row["sample_id"] for row in probes]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="hf-release-", dir=args.work_dir) as directory:
        workspace = Path(directory)
        request = workspace / "reload-request.json"
        output = workspace / "reload-result.json"
        write_json(request, {
            "probe_sample_ids": probe_ids,
            "in_process_probes": probes,
            "adapter_sha256": frozen["adapter_sha256"],
        })
        subprocess.run([
            sys.executable, "-B", str(PROJECT / "reload_qlora_smoke.py"),
            "--source", str(args.source), "--cache-dir", str(args.cache_dir),
            "--adapter", str(args.downloaded), "--request", str(request), "--output", str(output),
        ], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        reload = json.loads(output.read_bytes())
    if (
        reload["pid"] == os.getpid()
        or reload["exact_match"] is not True
        or reload["format_valid_probes"] != len(probes)
        or reload["probe_sample_ids"] != probe_ids
        or reload["probes"] != probes
        or any(reload[key] != frozen[key] for key in ("model_id", "model_revision", "adapter_sha256"))
    ):
        raise RuntimeError("Fresh process did not reproduce the original validation probes")
    return reload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "downloaded", "receipt", "work-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    protocol = json.loads((PROJECT / "protocol.json").read_bytes())
    frozen, development, evaluation = verify_files(args.downloaded, receipt, protocol)
    probes, batch_ranges = select_batches(development, protocol["decoding"]["batch_size"])
    reload = replay_download(args, probes, frozen)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        **{key: receipt[key] for key in ("repo_id", "revision", "private", "verified_remote_tree", "files_sha256")},
        **{key: frozen[key] for key in ("model_id", "model_revision", "protocol_sha256", "manifest_sha256")},
        "github_evaluation_commit": GITHUB_EVALUATION_COMMIT,
        "github_model_card_commit": GITHUB_MODEL_CARD_COMMIT,
        "verified_download": True,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": {
            "status": "experimental",
            "all_gates_passed": evaluation["all_gates_passed"],
            "gates": evaluation["gates"],
            "metric_deltas_pp": evaluation["metric_deltas_pp"],
        },
        "reload": {
            **reload,
            "probe_count": len(probes),
            "anchor_sample_ids": list(PROBE_ANCHORS),
            "archive_batch_line_ranges": batch_ranges,
            "archive_predictions_sha256": development["candidate_predictions_sha256"],
        },
    })
    print(f"Verified {receipt['repo_id']} at {receipt['revision']} with {len(probes)} exact probes")


if __name__ == "__main__":
    main()
