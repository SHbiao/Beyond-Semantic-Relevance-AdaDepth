#!/usr/bin/env python3
"""Create the public, non-text GA-HEL dataset view.

The script removes source social-media text and unstructured evidence excerpts
from CSV and JSONL artifacts while adding a SHA-256 text hash for rows that
contained a released text field. It is intentionally deterministic and writes
an audit report under datasets/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


TEXT_FIELDS = {"text", "text_raw", "text_normalized"}
UNSTRUCTURED_FIELDS = {
    "evidence_span",
    "a_evidence_span",
    "b_evidence_span",
    "review_notes",
    "expert_reason",
    "adjudication_reason",
}


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def replace_atomically(path: Path, payload: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", delete=False, dir=path.parent
    ) as handle:
        handle.write(payload)
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def redact_csv(path: Path) -> dict | None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return None
        original_fields = reader.fieldnames
        drop_fields = [
            field
            for field in original_fields
            if field.lower() in TEXT_FIELDS | UNSTRUCTURED_FIELDS
        ]
        if not drop_fields:
            return None
        keep_fields = [field for field in original_fields if field not in drop_fields]
        text_fields = [field for field in original_fields if field.lower() in TEXT_FIELDS]
        if text_fields and "text_sha256" not in keep_fields:
            insert_at = keep_fields.index("tweet_id") + 1 if "tweet_id" in keep_fields else len(keep_fields)
            keep_fields.insert(insert_at, "text_sha256")
        rows = list(reader)

    rendered: list[str] = []
    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=keep_fields, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        if text_fields:
            text_value = "\n".join(row.get(field, "") for field in text_fields if row.get(field, ""))
            row["text_sha256"] = sha256(text_value) if text_value else ""
        writer.writerow({field: row.get(field, "") for field in keep_fields})
    replace_atomically(path, buffer.getvalue())
    return {"path": str(path), "rows": len(rows), "dropped_fields": drop_fields}


def redact_jsonl(path: Path) -> dict | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict] = []
    changed = False
    dropped: set[str] = set()
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            records.append(record)
            continue
        text_fields = [field for field in record if field.lower() in TEXT_FIELDS]
        if text_fields:
            text_value = "\n".join(str(record.get(field, "")) for field in text_fields if record.get(field))
            record["text_sha256"] = sha256(text_value) if text_value else ""
        for field in list(record):
            if field.lower() in TEXT_FIELDS | UNSTRUCTURED_FIELDS:
                record.pop(field, None)
                dropped.add(field)
                changed = True
        records.append(record)
    if not changed:
        return None
    replace_atomically(path, "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records))
    return {"path": str(path), "rows": len(records), "dropped_fields": sorted(dropped)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Apply the deterministic redaction.")
    args = parser.parse_args()
    if not args.apply:
        raise SystemExit("Refusing to modify files without --apply.")

    dataset_root = args.repo_root.resolve() / "datasets"
    if not dataset_root.is_dir():
        raise SystemExit(f"Missing datasets directory: {dataset_root}")

    report: list[dict] = []
    for path in sorted(dataset_root.rglob("*.csv")):
        result = redact_csv(path)
        if result:
            result["path"] = path.relative_to(args.repo_root).as_posix()
            report.append(result)
    for path in sorted(dataset_root.rglob("*.jsonl")):
        result = redact_jsonl(path)
        if result:
            result["path"] = path.relative_to(args.repo_root).as_posix()
            report.append(result)

    output = {
        "policy": "public release excludes source social-media text and unstructured evidence excerpts",
        "text_hash": "SHA-256 over the released record's original text field(s), UTF-8 encoded",
        "files_redacted": report,
        "file_count": len(report),
    }
    (dataset_root / "PUBLIC_TEXT_REDACTION_REPORT.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
