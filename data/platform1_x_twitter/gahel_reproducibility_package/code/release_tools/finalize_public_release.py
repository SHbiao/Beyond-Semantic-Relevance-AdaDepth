#!/usr/bin/env python3
"""Finalize the public GA-HEL release manifest, hashes, and basic secret audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


EXCLUDED_PARTS = {".git", ".venv", "venv", "__pycache__"}
PRIVATE_WORKING_FILES = {
    "datasets/expansion/annotation_reliability/primary_reviewer_650_reannotated_v2.csv",
    "datasets/expansion/annotation_reliability/secondary_reviewer_200_reannotated_v2.csv",
    "datasets/expansion/annotation_reliability/reannotation_v2_validation_errors.csv",
    "datasets/expansion/annotation_reliability/reannotation_v2_validation_report.json",
    "datasets/expansion/annotation_reliability/reannotation_v2_validation_report.md",
}
HASH_FILE = "release_file_hashes.csv"
MANIFEST_FILE = "release_manifest.json"
SCAN_FILE = "release_secret_scan.csv"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in EXCLUDED_PARTS for part in path.parts):
            continue
        if path.relative_to(root).as_posix() in PRIVATE_WORKING_FILES:
            continue
        yield path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--version", default="gahel_release_v1.0-eswa-submission")
    args = parser.parse_args()
    root = args.repo_root.resolve()

    findings: list[dict[str, str]] = []
    secret_pattern = re.compile(r"(?i)(?:api[_-]?key\s*[=:]\s*['\"]?[a-z0-9_-]{16,}|authorization:\s*bearer\s+[a-z0-9._-]{16,}|sk-[a-z0-9]{16,})")
    data_text_fields = {"text", "text_raw", "text_normalized"}

    for path in public_files(root):
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".cff", ".csv"}:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = path.read_text(encoding="utf-8-sig", errors="replace")
            if secret_pattern.search(content):
                findings.append({"path": relative, "kind": "possible_secret", "detail": "pattern_match"})
        if relative.startswith("datasets/") and path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                header = next(csv.reader(handle), [])
            leaked = sorted({name for name in header if name.lower() in data_text_fields})
            if leaked:
                findings.append({"path": relative, "kind": "unredacted_text_column", "detail": ",".join(leaked)})

    with (root / SCAN_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "kind", "detail"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(findings)

    file_count = len(list(public_files(root)))
    manifest = {
        "version": args.version,
        "status": "public_release_eswa_submission",
        "released_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "release_root": root.name,
        "source_text_policy": "source social-media text, media, profiles, raw crawler output, and raw LLM responses are excluded",
        "licenses": {"code": "MIT", "curated_nontext_data": "CC-BY-4.0"},
        "secret_scan_findings": len(findings),
        "hash_file": HASH_FILE,
        "redaction_report": "datasets/PUBLIC_TEXT_REDACTION_REPORT.json",
        "notes": [
            "The public package contains frozen derived artifacts and does not redistribute source social-media text.",
            "Text-dependent reruns require lawful rehydration under the relevant platform terms.",
            "The public main branch is intentionally a clean history snapshot.",
            "Local v2 reannotation working files are excluded from the public release; the formal v3 validation summary is released instead.",
            "Post-Gold comparator aggregates are released for transparency and are labelled supplementary."
        ],
    }
    # The hash file is intentionally excluded from its own contents. The
    # manifest is finalized before hashing so its recorded digest is stable.
    manifest["file_count"] = file_count
    manifest["hashed_file_count"] = file_count - 1
    # Use bytes to make the manifest hash independent of the host OS newline mode.
    (root / MANIFEST_FILE).write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )

    hash_rows = []
    for path in public_files(root):
        if path.name == HASH_FILE:
            continue
        hash_rows.append({"sha256": file_hash(path), "path": path.relative_to(root).as_posix()})
    with (root / HASH_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sha256", "path"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(hash_rows)

    if len(hash_rows) != manifest["hashed_file_count"]:
        raise RuntimeError("Unexpected release file count while writing hashes")


if __name__ == "__main__":
    main()
