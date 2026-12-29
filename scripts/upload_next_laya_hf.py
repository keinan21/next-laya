#!/usr/bin/env python3
"""Reproducible Hugging Face uploader for the Next-Laya arm 2 checkpoint.

Policy (docs/06-sota-hardening-protocol.md section 7; see also NOTICE.md):
  - historical safety guard retained: private repo by default, and public
    mode still requires BOTH --public and --i-have-license-clearance;
  - the flags do NOT represent license clearance: the actual public upload on
    2026-12-28 was an explicit user override with the DecisionBank license
    unresolved (mixed/unknown/non-commercial; no derived-weight redistribution
    clearance). The block/warning text below is retained; passing the flag
    only asserts the caller takes responsibility and is not a clearance;
  - never print tokens.

Dry-run mode (--dry-run) validates local files and prints the model.safetensors
SHA-256 without importing huggingface_hub or touching the network.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

DEFAULT_REPO_ID = "keinan21/next-laya"
DEFAULT_MODEL_DIR = "results/arm2-decisionbank-nextera-full/model"
DEFAULT_CARD = "huggingface/README.md"

REQUIRED_FILES = (
    "model.safetensors",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
)

# Files that must not be uploaded from the checkpoint folder.
IGNORE_PATTERNS = [
    "README.md",
    "*.md",
    ".git*",
    "__pycache__/*",
    "*.pyc",
    "*.log",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Upload the Next-Laya arm 2 checkpoint to Hugging Face."
    )
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HF model repo id")
    p.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="Local checkpoint directory",
    )
    p.add_argument(
        "--card",
        default=DEFAULT_CARD,
        help="Local model card uploaded as README.md",
    )
    p.add_argument(
        "--token",
        default=None,
        help="HF token (default: HF_TOKEN env or cached HF credentials)",
    )
    p.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Create/keep repo private (default)",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Request a public repo (still requires --i-have-license-clearance)",
    )
    p.add_argument(
        "--i-have-license-clearance",
        action="store_true",
        help=(
            "Explicit caller assertion required for --public; NOT a license "
            "clearance determination (DecisionBank terms remain unresolved)"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local files and compute sha256; no network, no HF import",
    )
    return p.parse_args(argv)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_local(model_dir: Path, card: Path) -> None:
    missing = [rel for rel in REQUIRED_FILES if not (model_dir / rel).is_file()]
    if missing:
        raise SystemExit(
            "ERROR: missing required checkpoint file(s) in "
            f"{model_dir}: {', '.join(missing)}"
        )
    if not card.is_file():
        raise SystemExit(f"ERROR: model card not found: {card}")


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.public and not args.i_have_license_clearance:
        print(
            "ERROR: refusing public release without license clearance.\n"
            "DecisionBank is mixed-license including unknown/non-commercial "
            "subsets; public redistribution is not cleared.\n"
            "See docs/06-sota-hardening-protocol.md section 7 (License and "
            "release). Keep the repo private, or pass "
            "--i-have-license-clearance only after a completed audit.",
            file=sys.stderr,
        )
        return 2

    private = not args.public
    model_dir = Path(args.model_dir)
    card = Path(args.card)
    validate_local(model_dir, card)

    weights = model_dir / "model.safetensors"
    digest = sha256_file(weights)
    size = weights.stat().st_size
    print(f"model_dir   : {model_dir.resolve()}")
    print(f"card        : {card.resolve()}")
    print(f"repo_id     : {args.repo_id}")
    print(
        "visibility  : "
        + (
            "private"
            if private
            else "PUBLIC (--public + --i-have-license-clearance asserted; not a clearance)"
        )
    )
    print(f"model.safetensors size   : {size} bytes")
    print(f"model.safetensors sha256 : {digest}")
    print("upload list :")
    for rel in REQUIRED_FILES:
        print(f"  - {rel}")
    print(f"  - README.md  (from {card})")

    if args.dry_run:
        print("DRY RUN: validation and SHA-256 complete; no network calls made.")
        return 0

    # Lazy import so --dry-run works without huggingface_hub installed.
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        print(
            "ERROR: huggingface_hub is not installed. Install it with "
            "`pip install huggingface_hub` or run with --dry-run.",
            file=sys.stderr,
        )
        return 1

    token = args.token
    if token is None:
        import os

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)

    try:
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        info = api.repo_info(repo_id=args.repo_id, repo_type="model")
        remote_private = bool(getattr(info, "private", False))
        if remote_private != private:
            print(
                "ERROR: remote repo visibility does not match policy "
                f"(remote private={remote_private}, required private={private}). "
                "Change the repo visibility in the HF UI and re-run; refusing to "
                "upload under mismatched policy.",
                file=sys.stderr,
            )
            return 3

        folder_commit = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(model_dir),
            path_in_repo="",
            commit_message=(
                "Upload Next-Laya arm 2 checkpoint "
                f"(model.safetensors sha256 {digest[:12]})"
            ),
            ignore_patterns=IGNORE_PATTERNS,
        )
        card_commit = api.upload_file(
            repo_id=args.repo_id,
            repo_type="model",
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            commit_message="Update model card README.md",
        )
    except Exception as exc:  # noqa: BLE001
        # Avoid printing credentials if the exception text contains them.
        msg = str(exc)
        if token:
            msg = msg.replace(token, "***")
        print(f"ERROR: upload failed: {type(exc).__name__}: {msg}", file=sys.stderr)
        return 1

    for label, commit in (("folder", folder_commit), ("card", card_commit)):
        url = getattr(commit, "commit_url", None) or getattr(commit, "pr_url", None)
        oid = getattr(commit, "oid", None)
        print(f"{label} commit : {url}")
        print(f"{label} sha    : {oid}")
    print(f"repo url    : https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
