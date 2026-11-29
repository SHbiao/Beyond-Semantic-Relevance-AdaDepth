from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
DRAFT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
DIST_DIR = DATASET_ROOT / "annotation" / "round_B_reviewer_distribution"
ADJ_DIR = DIST_DIR / "Round_B_Adjudication_Package"

FILES_TO_SEND = [
    "round_B_disagreement_queue.csv",
    "storylines_v2_draft.csv",
    "episodes_v2_draft.csv",
    "atomic_events_v2_draft.csv",
    "authoritative_sources_round_A.csv",
]

INTERNAL_REFERENCE_FILES = [
    "round_B_disagreement_queue_report.md",
    "round_B_double_review_agreement_summary.csv",
    "round_B_disagreement_queue_manifest.json",
]


PROTOCOL = """
# Round B Adjudication Protocol

You are adjudicating disagreements from Round B social-media coverage review.

Only review records listed in `round_B_disagreement_queue.csv`. Do not re-review the full dataset.

Use the provided v2 Event Cards and the post text to decide the final label. Reviewer fields are anonymized as Reviewer A and Reviewer B. Do not assume either reviewer is more reliable.

## Fill Only These Fields

- `adjudicated_label`
- `adjudication_confidence`
- `adjudication_reason`
- `systematic_boundary_error_final`

Do not edit Event IDs, Tweet IDs, post text, reviewer labels, evidence spans, notes, or Event Card files.

## Label Set

`adjudicated_label` must be one of:

- `exact_candidate_support`
- `parent_level_only_support`
- `background_mention`
- `out_of_scope`
- `noise`

`adjudication_confidence` must be one of:

- `high`
- `medium`
- `low`

`systematic_boundary_error_final` must be:

- `true`
- `false`

## Label Definitions

`exact_candidate_support`: the post's main claim directly supports the current candidate event.

`parent_level_only_support`: the post supports only the parent level, not this exact candidate. For Atomic candidates, the parent level is Episode. For Episode candidates, the parent level is Storyline.

`background_mention`: the candidate is only context or background; the post's main claim is elsewhere.

`out_of_scope`: the post is meaningful, but outside the current Event Card space.

`noise`: spam, broken text, meaningless text, or unusable for event judgment.

## Systematic Boundary Error

Set `systematic_boundary_error_final=true` only when the candidate Event Card definition itself seems structurally flawed, ambiguous, too broad, too narrow, or repeatedly misleading. Do not set it to true merely because one post is difficult.

Do not directly modify Event Cards during adjudication. Structural changes are applied later after all adjudication is complete.
"""


README = """
# Round B Adjudication Package

Send this package to Reviewer C / adjudicator.

It contains:

- disagreement queue only;
- adjudication protocol;
- v2 draft Event Cards;
- Round A authoritative source table.

It does not contain:

- full primary reviewer file;
- full second reviewer file;
- second reviewer key;
- candidate-retention decisions.

After completion, save the filled queue as:

`round_B_disagreement_queue_adjudicated.csv`
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def zip_dir(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(source_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(source_dir.parent))


def write_hashes(package_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for path in sorted(package_dir.rglob("*")):
        if path.is_file():
            rows.append({
                "relative_path": path.relative_to(package_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    out = package_dir / "adjudication_package_file_hashes.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if ADJ_DIR.exists():
        shutil.rmtree(ADJ_DIR)
    ADJ_DIR.mkdir(parents=True, exist_ok=True)

    for name in FILES_TO_SEND:
        src = DRAFT_DIR / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, ADJ_DIR / name)

    (ADJ_DIR / "round_B_adjudication_protocol.md").write_text(PROTOCOL.strip() + "\n", encoding="utf-8")
    (ADJ_DIR / "README.md").write_text(README.strip() + "\n", encoding="utf-8")

    write_hashes(ADJ_DIR)

    zip_path = DIST_DIR / "Round_B_Adjudication_Package.zip"
    zip_dir(ADJ_DIR, zip_path)

    manifest = {
        "version": "round_B_adjudication_package_v1.0",
        "status": "ready_to_send_to_reviewer_C",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "package_dir": "annotation/round_B_reviewer_distribution/Round_B_Adjudication_Package",
        "zip": "annotation/round_B_reviewer_distribution/Round_B_Adjudication_Package.zip",
        "zip_sha256": sha256_file(zip_path),
        "queue_rows": read_csv_count(ADJ_DIR / "round_B_disagreement_queue.csv"),
        "sent_files": FILES_TO_SEND + ["round_B_adjudication_protocol.md", "README.md", "adjudication_package_file_hashes.csv"],
        "not_sent": [
            "round_B_primary_reviewer.csv",
            "round_B_primary_reviewer_completed.csv",
            "round_B_second_reviewer.csv",
            "round_B_second_reviewer_key.csv",
            "round_B_reviewer_package_manifest.json",
            "candidate retention decisions",
        ],
        "internal_reference_files_not_sent": INTERNAL_REFERENCE_FILES,
    }
    manifest_path = DIST_DIR / "round_B_adjudication_package_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "package_dir": manifest["package_dir"],
        "zip": manifest["zip"],
        "zip_sha256": manifest["zip_sha256"],
        "queue_rows": manifest["queue_rows"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
