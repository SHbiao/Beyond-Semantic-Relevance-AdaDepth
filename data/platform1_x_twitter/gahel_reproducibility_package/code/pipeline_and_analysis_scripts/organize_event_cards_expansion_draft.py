from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")

FOLDER_MAP = {
    "00_initial_coverage_audit_v1": [
        "storylines.csv",
        "episodes.csv",
        "atomic_events.csv",
        "event_card_coverage_matrix.csv",
        "event_card_boundary_notes.md",
        "coverage_audit_report.md",
        "semantic_validation_protocol.md",
        "social_coverage_review_round_B.csv",
        "boundary_conflict_round_C.csv",
    ],
    "01_round_A_authoritative_review": [
        "semantic_validation_round_A.csv",
        "semantic_validation_round_A_completed.csv",
        "authoritative_sources_round_A.csv",
        "round_A_authoritative_review_report.md",
        "round_A_authoritative_review_manifest.json",
    ],
    "02_event_card_v2_draft": [
        "storylines_v2_draft.csv",
        "episodes_v2_draft.csv",
        "atomic_events_v2_draft.csv",
        "event_id_change_log.csv",
        "event_card_coverage_matrix_v2.csv",
        "event_card_v2_draft_report.md",
        "event_card_v2_draft_manifest.json",
    ],
    "03_round_B_preparation": [
        "round_BC_deferred_until_v2.md",
        "round_BC_v2_generation_report.md",
        "round_BC_v2_generation_manifest.json",
        "social_coverage_review_round_B_v2.csv",
        "boundary_conflict_round_C_v2.csv",
        "split_child_sampling_audit.csv",
        "split_child_sampling_audit_report.md",
        "split_child_sampling_audit_manifest.json",
        "round_B_social_coverage_protocol_v1.0.md",
        "round_B_social_coverage_protocol_manifest.json",
        "round_B_primary_reviewer.csv",
        "round_B_second_reviewer.csv",
        "round_B_second_reviewer_key.csv",
        "round_B_reviewer_package_report.md",
        "round_B_reviewer_package_manifest.json",
    ],
    "04_round_B_adjudication": [
        "round_B_double_review_agreement_summary.csv",
        "round_B_disagreement_queue.csv",
        "round_B_disagreement_queue_report.md",
        "round_B_disagreement_queue_manifest.json",
        "round_B_disagreement_queue_adjudicated.csv",
        "round_B_adjudication_report.md",
        "round_B_adjudication_manifest.json",
    ],
    "05_round_B_finalization": [
        "round_B_final_labels.csv",
        "round_B_reviewer_agreement_report.md",
        "round_B_agreement_confusion_matrix.csv",
        "round_B_adjudication_transition_matrix.csv",
        "round_B_candidate_coverage_summary.csv",
        "round_B_candidate_retention_decisions.csv",
        "round_B_finalization_report.md",
        "round_B_finalization_manifest.json",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_within_root(path: Path) -> Path:
    resolved = path.resolve()
    root = ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"Refusing to touch path outside root: {resolved}")
    return resolved


def write_readme() -> None:
    readme = ROOT / "README.md"
    content = """# event_cards_expansion_draft

This folder is organized by processing stage. File contents were not rewritten; files were moved into stage folders for traceability.

## Folders

- `00_initial_coverage_audit_v1/`: initial v1 coverage audit and pre-Round-A draft materials.
- `01_round_A_authoritative_review/`: authoritative-source semantic validation inputs and completed Round A outputs.
- `02_event_card_v2_draft/`: Event Card v2 structural draft generated after Round A decisions.
- `03_round_B_preparation/`: Round B protocol, reviewer inputs, split-child audit, and deferred Round C v2 drafts.
- `04_round_B_adjudication/`: double-review agreement summary, disagreement queue, and completed adjudication outputs.
- `05_round_B_finalization/`: consolidated final labels, candidate coverage summary, and provisional retention decisions.

## Current Status

Round B final-label consolidation is complete. Event Card v3 is not frozen yet. Formal Round C remains blocked until v3 provisional decisions are reviewed and applied.

## Reorganization Records

- `file_reorganization_map.csv`: old and new relative paths with SHA-256 hashes.
- `file_reorganization_manifest.json`: timestamped manifest for this folder cleanup.
"""
    readme.write_text(content, encoding="utf-8")


def main() -> None:
    ensure_within_root(ROOT)
    ROOT.mkdir(parents=True, exist_ok=True)

    move_records = []
    configured_names = {name for names in FOLDER_MAP.values() for name in names}

    for folder, filenames in FOLDER_MAP.items():
        target_dir = ensure_within_root(ROOT / folder)
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            src = ensure_within_root(ROOT / filename)
            dst = ensure_within_root(target_dir / filename)
            if src.exists():
                digest = sha256_file(src)
                size = src.stat().st_size
                if dst.exists():
                    dst_digest = sha256_file(dst)
                    if dst_digest != digest:
                        raise RuntimeError(f"Target exists with different hash: {dst}")
                    src.unlink()
                    action = "removed_duplicate_source_after_existing_target_hash_match"
                else:
                    shutil.move(str(src), str(dst))
                    action = "moved"
                move_records.append(
                    {
                        "filename": filename,
                        "old_relative_path": filename,
                        "new_relative_path": f"{folder}/{filename}",
                        "sha256": digest,
                        "bytes": size,
                        "action": action,
                    }
                )
            elif dst.exists():
                move_records.append(
                    {
                        "filename": filename,
                        "old_relative_path": filename,
                        "new_relative_path": f"{folder}/{filename}",
                        "sha256": sha256_file(dst),
                        "bytes": dst.stat().st_size,
                        "action": "already_in_target",
                    }
                )
            else:
                move_records.append(
                    {
                        "filename": filename,
                        "old_relative_path": filename,
                        "new_relative_path": f"{folder}/{filename}",
                        "sha256": "",
                        "bytes": 0,
                        "action": "missing",
                    }
                )

    top_level_files = [
        p.name
        for p in ROOT.iterdir()
        if p.is_file()
        and p.name
        not in {
            "README.md",
            "file_reorganization_manifest.json",
            "file_reorganization_map.csv",
        }
    ]
    unmatched_top_level_files = sorted(name for name in top_level_files if name not in configured_names)

    map_path = ROOT / "file_reorganization_map.csv"
    with map_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "old_relative_path",
                "new_relative_path",
                "sha256",
                "bytes",
                "action",
            ],
        )
        writer.writeheader()
        writer.writerows(move_records)

    write_readme()

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "operation": "organize_event_cards_expansion_draft_by_stage",
        "content_policy": "move files only; no dataset content rewritten",
        "folder_count": len(FOLDER_MAP),
        "configured_file_count": len(configured_names),
        "records_written": len(move_records),
        "moved_count": sum(1 for r in move_records if r["action"] == "moved"),
        "already_in_target_count": sum(1 for r in move_records if r["action"] == "already_in_target"),
        "missing_count": sum(1 for r in move_records if r["action"] == "missing"),
        "unmatched_top_level_files": unmatched_top_level_files,
        "map_sha256": sha256_file(map_path),
        "status": "complete" if not unmatched_top_level_files else "complete_with_unmatched_files",
    }
    manifest_path = ROOT / "file_reorganization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
