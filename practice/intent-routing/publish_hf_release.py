"""Publish the frozen experimental adapter privately and download its exact revision."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, ModelCard, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

from run_baseline import PROJECT, sha256, write_json

ENDPOINT = "https://huggingface.co"
REPO_ID = "YueranCao2001/qwen3-4b-clinc-intent-qlora"
RESULTS = PROJECT / "results" / "2026-12-01"
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
RELEASE_FILES = (WEIGHTS, CONFIG, "README.md", "eval_summary.json")


class ReleaseError(RuntimeError):
    """A verified release precondition did not hold."""


def frozen_artifacts(adapter):
    paths = {
        WEIGHTS: adapter / WEIGHTS, CONFIG: adapter / CONFIG,
        "README.md": PROJECT / "model-card-draft.md",
        "eval_summary.json": RESULTS / "fixed-test" / "eval_summary.json",
    }
    hashes = {name: sha256(path) for name, path in paths.items()}
    training = RESULTS / "candidate" / "train_summary.json"
    evaluation = json.loads(paths["eval_summary.json"].read_bytes())
    adapter_hashes = {name: hashes[name] for name in (WEIGHTS, CONFIG)}
    if (
        evaluation["train_summary_sha256"] != sha256(training)
        or adapter_hashes != evaluation["adapter_sha256"]
        or adapter_hashes != json.loads(training.read_bytes())["adapter_sha256"]
    ):
        raise ReleaseError("Selected adapter does not match the frozen training and evaluation")
    if evaluation["all_gates_passed"] or evaluation["gates"]["official_oos_recall_loss"]["passed"]:
        raise ReleaseError("Evaluation differs from the experimental release rationale")
    card = ModelCard.load(paths["README.md"])
    if (
        card.data.base_model != evaluation["model_id"]
        or card.data.base_model_relation != "adapter"
        or "experimental" not in (card.data.tags or [])
        or any(value not in card.text for value in adapter_hashes.values())
    ):
        raise ReleaseError("Model card is inconsistent with the frozen adapter")
    return paths, hashes


def private_revision(api, revision):
    info = api.repo_info(REPO_ID, repo_type="model", revision=revision, token=True, timeout=30)
    if info.private is not True or not info.sha or info.id.casefold() != REPO_ID.casefold():
        raise ReleaseError("Hugging Face repository identity or private visibility could not be verified")
    return info.sha


def frozen_tree_files(api, revision):
    return {
        row.path for row in api.list_repo_tree(
            REPO_ID, repo_type="model", revision=revision, recursive=True, token=True,
        )
    }


def publish_or_find(api, paths):
    account = api.whoami(token=True)
    if account.get("name", "").casefold() != REPO_ID.split("/")[0].casefold():
        raise ReleaseError("The saved Hugging Face account does not match the target owner")
    print("Hugging Face account verified", flush=True)
    try:
        parent = private_revision(api, "main")
    except RepositoryNotFoundError:
        print("creating the planned private model repository", flush=True)
        try:
            api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=False, token=True)
        except HfHubHTTPError as error:
            if error.response is None or error.response.status_code != 409:
                raise
        parent = private_revision(api, "main")
    existing = frozen_tree_files(api, parent)
    print(f"private target verified at {parent}", flush=True)
    if existing - (set(paths) | {".gitattributes"}):
        raise ReleaseError("The private repository already has other files and needs review")
    recorded = existing & set(paths)
    if recorded == set(paths):
        return parent, False
    if recorded:
        raise ReleaseError("The private repository contains a partial release that needs review")

    print(f"uploading {len(paths)} frozen release files", flush=True)
    commit = api.create_commit(
        REPO_ID, [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in paths.items()],
        repo_type="model", revision="main", parent_commit=parent, token=True,
        commit_message="Publish the frozen experimental intent-routing adapter",
        commit_description="Experimental checkpoint. The fixed official OOS recall gate did not pass.",
        num_threads=2, create_pr=False,
    )
    return commit.oid, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    paths, hashes = frozen_artifacts(args.adapter)
    args.work_dir.mkdir(parents=True, exist_ok=False)
    api = HfApi(endpoint=ENDPOINT)
    revision, wrote = publish_or_find(api, paths)
    print(f"release revision {revision}", flush=True)
    remote = frozen_tree_files(api, revision)
    if private_revision(api, revision) != revision or remote - {".gitattributes"} != set(RELEASE_FILES):
        raise ReleaseError("The published private revision has unexpected files")

    download_dir = args.work_dir / "downloaded"
    download_dir.mkdir(exist_ok=False)
    print("downloading that revision into a new empty directory", flush=True)
    snapshot_download(
        REPO_ID, repo_type="model", revision=revision, local_dir=download_dir,
        endpoint=ENDPOINT, allow_patterns=list(RELEASE_FILES), max_workers=2,
        token=True, force_download=True, etag_timeout=25,
    )
    readback = {name: sha256(download_dir / name) for name in RELEASE_FILES}
    if readback != hashes:
        raise ReleaseError("Downloaded files do not match the frozen release bytes")
    receipt = {
        "repo_id": REPO_ID, "revision": revision, "private": True,
        "verified_remote_tree": True, "verified_download": True,
        "published_new_commit": wrote, "files_sha256": readback,
    }
    write_json(args.work_dir / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    try:
        main()
    except ReleaseError as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        response = getattr(error, "response", None)
        status = response.status_code if response is not None else None
        raise SystemExit(f"Hugging Face release failed: {type(error).__name__}, HTTP {status}") from None
