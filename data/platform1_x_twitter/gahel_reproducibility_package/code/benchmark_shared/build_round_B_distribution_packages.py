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
SOURCE_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
DIST_DIR = DATASET_ROOT / "annotation" / "round_B_reviewer_distribution"

PRIMARY_DIR = DIST_DIR / "Round_B_Primary_Package"
SECOND_DIR = DIST_DIR / "Round_B_Second_Package"
ADJUDICATOR_DIR = DIST_DIR / "Round_B_Adjudicator_Package_DEFERRED"
INTERNAL_DIR = DIST_DIR / "Coordinator_Internal_Do_Not_Send"


COMMON_FILES = [
    "round_B_social_coverage_protocol_v1.0.md",
    "storylines_v2_draft.csv",
    "episodes_v2_draft.csv",
    "atomic_events_v2_draft.csv",
    "authoritative_sources_round_A.csv",
]

PRIMARY_FILES = ["round_B_primary_reviewer.csv", *COMMON_FILES]
SECOND_FILES = ["round_B_second_reviewer.csv", *COMMON_FILES]
INTERNAL_FILES = [
    "round_B_second_reviewer_key.csv",
    "round_B_reviewer_package_manifest.json",
    "round_B_reviewer_package_report.md",
    "round_B_social_coverage_protocol_manifest.json",
    "split_child_sampling_audit.csv",
    "split_child_sampling_audit_report.md",
    "split_child_sampling_audit_manifest.json",
    "event_card_v2_draft_manifest.json",
    "event_card_v2_draft_report.md",
    "event_id_change_log.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(DATASET_ROOT).as_posix()


def copy_files(file_names: list[str], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for file_name in file_names:
        src = SOURCE_DIR / file_name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, target_dir / file_name)


def write_text(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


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


def file_table(directory: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rows.append({
                "package": directory.name,
                "relative_path": path.relative_to(directory).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = list(rows[0].keys()) if rows else ["package"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


PRIMARY_INSTRUCTIONS = """
# Reviewer A / Primary Reviewer Instructions

This is the Round B social-media coverage review for the expansion hierarchical event-linking dataset.

You must complete all 1,484 records in `round_B_primary_reviewer.csv`.
Each row contains one social-media post and one candidate Event Card. Your task is to judge how the post supports the candidate.

Only edit these five columns:

- `reviewer_label`
- `review_confidence`
- `evidence_span`
- `systematic_boundary_error`
- `review_notes`

Do not modify Event ID, Tweet ID, candidate fields, post text, source fields, sample order, or protocol files.

Allowed `reviewer_label` values:

- `exact_candidate_support`: the post's main claim directly supports the current candidate event.
- `parent_level_only_support`: the post supports only the parent event, not this exact candidate.
- `background_mention`: the candidate is only background; the post's main claim is elsewhere.
- `out_of_scope`: the post is meaningful but outside the current Event Card space.
- `noise`: spam, broken text, meaningless text, or completely irrelevant content.

For Atomic candidates, the parent level is the Episode. For Episode candidates, the parent level is the Storyline.

`review_confidence` must be one of:

- `high`
- `medium`
- `low`

`evidence_span` should contain the shortest text span in the post that supports your judgment. It may be blank if there is no clear evidence span.

`systematic_boundary_error` must be `true` or `false`. Use `true` only when the candidate definition itself appears systematically problematic, not merely when one post is hard to judge. Explain in `review_notes`.

Work independently. Do not discuss specific samples or labels with the second reviewer. Do not change the label definitions or Event Cards between batches.
"""


SECOND_INSTRUCTIONS = """
# Reviewer B / Second Reviewer Instructions

This is the independent second-review task for Round B.

You must complete all 1,011 records in `round_B_second_reviewer.csv`.
The sample consists of all split-child candidates, all EU AI Act candidates, and a deterministic 20% sample of the remaining candidates.

Your task is not to decide whether the real-world event exists. That was handled in Round A. Your task is to judge whether the current social-media post independently supports the given candidate Event Card.

Only edit these five columns:

- `reviewer_label`
- `review_confidence`
- `evidence_span`
- `systematic_boundary_error`
- `review_notes`

Do not modify Event ID, Tweet ID, candidate fields, post text, source fields, sample order, or protocol files. Do not ask for or inspect the primary reviewer's results.

Allowed `reviewer_label` values:

- `exact_candidate_support`: the post's main claim directly supports the current candidate event.
- `parent_level_only_support`: the post supports only the parent event, not this exact candidate.
- `background_mention`: the candidate is only background.
- `out_of_scope`: the post is meaningful but outside the current Event Card space.
- `noise`: spam, broken text, meaningless text, or unusable for event judgment.

EU AI Act is naturally sparse. Low density does not automatically mean `noise` or `out_of_scope`; judge by the actual meaning of the post.

For uncertain cases, choose the closest label, set `review_confidence` to `low`, and briefly explain in `review_notes`.
"""


ADJUDICATOR_INSTRUCTIONS = """
# Reviewer C / Adjudicator Instructions - Deferred

Do not start adjudication yet.

You should not receive Round B primary or second-review files at this stage.

After the primary and second reviewers finish, the coordinator will generate a `round_B_disagreement_queue.csv`.
At that point, the adjudicator package will include only records requiring adjudication:

- primary/second reviewer label disagreements;
- records where either reviewer marked `systematic_boundary_error=true`;
- records where both reviewers used low confidence;
- boundary samples that may affect candidate retention.

The final adjudication package will include anonymized reviewer fields as Reviewer A and Reviewer B. Do not assume the primary reviewer is more reliable.

The adjudicator will fill:

- `adjudicated_label`
- `adjudication_reason`
- `systematic_boundary_error_final`

Event Cards must not be edited directly during adjudication. Structural updates happen only after all adjudication is complete.
"""


README = """
# Round B Reviewer Distribution

This directory separates files by reviewer role.

- `Round_B_Primary_Package`: send only to Reviewer A / primary reviewer.
- `Round_B_Second_Package`: send only to Reviewer B / second reviewer.
- `Round_B_Adjudicator_Package_DEFERRED`: role description only; do not send Round B data to Reviewer C yet.
- `Coordinator_Internal_Do_Not_Send`: internal mapping, manifests, and audit files. Do not send to reviewers.

The formal Round C boundary review remains blocked until Round B completion, disagreement adjudication, and candidate retention decisions.
"""


def main() -> None:
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    for directory in [PRIMARY_DIR, SECOND_DIR, ADJUDICATOR_DIR, INTERNAL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    copy_files(PRIMARY_FILES, PRIMARY_DIR)
    copy_files(SECOND_FILES, SECOND_DIR)
    copy_files(INTERNAL_FILES, INTERNAL_DIR)

    write_text(PRIMARY_DIR / "reviewer_instructions_primary.md", PRIMARY_INSTRUCTIONS)
    write_text(SECOND_DIR / "reviewer_instructions_second.md", SECOND_INSTRUCTIONS)
    write_text(ADJUDICATOR_DIR / "adjudicator_C_role_deferred.md", ADJUDICATOR_INSTRUCTIONS)
    write_text(DIST_DIR / "README.md", README)

    zip_paths = {
        "primary_zip": DIST_DIR / "Round_B_Primary_Package.zip",
        "second_zip": DIST_DIR / "Round_B_Second_Package.zip",
        "adjudicator_deferred_zip": DIST_DIR / "Round_B_Adjudicator_Package_DEFERRED.zip",
        "internal_zip": DIST_DIR / "Coordinator_Internal_Do_Not_Send.zip",
    }
    zip_dir(PRIMARY_DIR, zip_paths["primary_zip"])
    zip_dir(SECOND_DIR, zip_paths["second_zip"])
    zip_dir(ADJUDICATOR_DIR, zip_paths["adjudicator_deferred_zip"])
    zip_dir(INTERNAL_DIR, zip_paths["internal_zip"])

    file_rows = []
    for directory in [PRIMARY_DIR, SECOND_DIR, ADJUDICATOR_DIR, INTERNAL_DIR]:
        file_rows.extend(file_table(directory))
    write_csv(file_rows, DIST_DIR / "package_file_hashes.csv")

    manifest = {
        "version": "round_B_three_reviewer_distribution_v1.0",
        "status": "ready_to_distribute_primary_and_second_only",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": "E:/blue_bird/download_data/<dataset_root_with_chinese_name>",
        "source_dir": rel(SOURCE_DIR),
        "distribution_dir": rel(DIST_DIR),
        "packages": {
            "primary": {
                "path": rel(PRIMARY_DIR),
                "zip": rel(zip_paths["primary_zip"]),
                "zip_sha256": sha256_file(zip_paths["primary_zip"]),
                "review_rows": read_csv_count(PRIMARY_DIR / "round_B_primary_reviewer.csv"),
                "send_to_reviewer": True,
            },
            "second": {
                "path": rel(SECOND_DIR),
                "zip": rel(zip_paths["second_zip"]),
                "zip_sha256": sha256_file(zip_paths["second_zip"]),
                "review_rows": read_csv_count(SECOND_DIR / "round_B_second_reviewer.csv"),
                "send_to_reviewer": True,
            },
            "adjudicator_deferred": {
                "path": rel(ADJUDICATOR_DIR),
                "zip": rel(zip_paths["adjudicator_deferred_zip"]),
                "zip_sha256": sha256_file(zip_paths["adjudicator_deferred_zip"]),
                "send_to_reviewer_now": False,
                "note": "Do not send Round B data to Reviewer C until disagreement queue is generated.",
            },
            "internal_do_not_send": {
                "path": rel(INTERNAL_DIR),
                "zip": rel(zip_paths["internal_zip"]),
                "zip_sha256": sha256_file(zip_paths["internal_zip"]),
                "send_to_reviewer": False,
            },
        },
        "forbidden_distribution": {
            "second_reviewer_must_not_receive": [
                "round_B_primary_reviewer.csv",
                "round_B_second_reviewer_key.csv",
                "round_B_reviewer_package_manifest.json",
                "primary completed labels",
                "candidate retention decisions",
            ],
            "adjudicator_must_not_receive_now": [
                "round_B_primary_reviewer.csv",
                "round_B_second_reviewer.csv",
                "round_B_second_reviewer_key.csv",
            ],
        },
    }
    manifest_path = DIST_DIR / "round_B_three_reviewer_distribution_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "distribution_dir": rel(DIST_DIR),
            "primary_rows": manifest["packages"]["primary"]["review_rows"],
            "second_rows": manifest["packages"]["second"]["review_rows"],
            "primary_zip_sha256": manifest["packages"]["primary"]["zip_sha256"],
            "second_zip_sha256": manifest["packages"]["second"]["zip_sha256"],
            "adjudicator_send_now": manifest["packages"]["adjudicator_deferred"]["send_to_reviewer_now"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
