"""
scripts/verify_assets.py
========================
Verifies required external video and ONNX model assets against ASSET_MANIFEST.json.
Read-only: never modifies or downloads files. Exits nonzero on missing or mismatched assets.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(REPO_ROOT, "ASSET_MANIFEST.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not os.path.exists(MANIFEST_PATH):
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 2

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    failures = 0
    for asset in manifest.get("assets", []):
        rel_path = asset["path"]
        full_path = os.path.join(REPO_ROOT, rel_path)
        required = asset.get("required", True)
        if not os.path.exists(full_path):
            tag = "MISSING (REQUIRED)" if required else "MISSING (OPTIONAL)"
            print(f"[FAIL] {tag}: {rel_path}")
            if required:
                failures += 1
            continue

        actual_size = os.path.getsize(full_path)
        actual_hash = sha256_file(full_path)
        if actual_size != asset["size_bytes"] or actual_hash != asset["sha256"]:
            print(
                f"[FAIL] HASH/SIZE MISMATCH: {rel_path} "
                f"(size={actual_size} vs {asset['size_bytes']}, sha256={actual_hash})"
            )
            if required:
                failures += 1
        else:
            print(f"[OK]   {rel_path} ({actual_size} bytes, sha256={actual_hash[:16]}...)")

    if failures:
        print(f"\nAsset verification FAILED ({failures} required asset(s) missing or mismatched).", file=sys.stderr)
        return 1
    print("\nAll required external assets verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
