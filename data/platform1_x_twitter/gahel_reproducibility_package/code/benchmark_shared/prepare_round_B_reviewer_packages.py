from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
AUDIT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
ROUND_B_V2 = AUDIT_DIR / "social_coverage_review_round_B_v2.csv"
PROTOCOL = AUDIT_DIR / "round_B_social_coverage_protocol_v1.0.md"
SPLIT_AUDIT = AUDIT_DIR / "split_child_sampling_audit.csv"

PRIMARY_OUT = AUDIT_DIR / "round_B_primary_reviewer.csv"
SECOND_OUT = AUDIT_DIR / "round_B_second_reviewer.csv"
SECOND_KEY_OUT = AUDIT_DIR / "round_B_second_reviewer_key.csv"
PACKAGE_REPORT = AUDIT_DIR / "round_B_reviewer_package_report.md"
PACKAGE_MANIFEST = AUDIT_DIR / "round_B_reviewer_package_manifest.json"

SPLIT_CHILDREN = {
    "AE31_05A_CROWDSTRIKE_REMEDIATION_GUIDANCE",
    "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE",
    "AE32_01A_VISION_PRO_PRICE_ANNOUNCED",
    "AE32_01B_VISIONOS_INTRODUCED",
    "AE32_02A_VISIONOS_SDK_AVAILABLE",
    "AE32_02B_DEVELOPER_KIT_AND_LABS_ANNOUNCED",
    "AE33_04A_IFT2_SUPER_HEAVY_LOSS",
    "AE33_04B_IFT2_SHIP_LOSS",
    "AE33_05A_IFT3_PAYLOAD_DOOR_DEMO",
    "AE33_05B_IFT3_PROPELLANT_TRANSFER_DEMO",
}

REVIEW_FIELDS = [
    "reviewer_label",
    "review_confidence",
    "evidence_span",
    "systematic_boundary_error",
    "review_notes",
]

LABEL_OPTIONS = "exact_candidate_support|parent_level_only_support|background_mention|out_of_scope|noise"
CONFIDENCE_OPTIONS = "high|medium|low"
BOUNDARY_OPTIONS = "true|false"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def deterministic_twenty_percent(row: dict[str, str]) -> bool:
    key = f"{row.get('event_id')}|{row.get('tweet_id')}"
    value = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return value % 5 == 0


def second_reviewer_reason(row: dict[str, str]) -> str:
    if row["event_id"] in SPLIT_CHILDREN:
        return "split_child_all"
    if row["storyline_id"] == "SL24_EU_AI_ACT":
        return "eu_ai_act_all"
    if deterministic_twenty_percent(row):
        return "deterministic_20pct_other"
    return ""


def strip_existing_manual_fields(row: dict[str, str]) -> dict[str, str]:
    out = row.copy()
    # Preserve the generated option field for traceability, but remove the old
    # empty generated label field to avoid confusing it with reviewer output.
    out.pop("manual_support_label", None)
    return out


def add_blank_review_fields(row: dict[str, str]) -> dict[str, str]:
    out = strip_existing_manual_fields(row)
    out["label_options"] = LABEL_OPTIONS
    out["confidence_options"] = CONFIDENCE_OPTIONS
    out["systematic_boundary_error_options"] = BOUNDARY_OPTIONS
    for field in REVIEW_FIELDS:
        out[field] = ""
    return out


def main() -> None:
    rows = read_csv(ROUND_B_V2)
    if len(rows) != 1484:
        raise RuntimeError(f"Expected 1484 Round B rows, found {len(rows)}")

    primary = [add_blank_review_fields(row) for row in rows]
    second = []
    second_key = []
    for row in rows:
        reason = second_reviewer_reason(row)
        if not reason:
            continue
        package_row = add_blank_review_fields(row)
        package_row["second_review_reason"] = reason
        second.append(package_row)
        second_key.append({
            "event_id": row["event_id"],
            "tweet_id": row["tweet_id"],
            "event_level": row["event_level"],
            "storyline_id": row["storyline_id"],
            "second_review_reason": reason,
        })

    primary_fields = list(primary[0].keys())
    second_fields = list(second[0].keys())
    key_fields = ["event_id", "tweet_id", "event_level", "storyline_id", "second_review_reason"]
    write_csv(primary, PRIMARY_OUT, primary_fields)
    write_csv(second, SECOND_OUT, second_fields)
    write_csv(second_key, SECOND_KEY_OUT, key_fields)

    reason_counts: dict[str, int] = {}
    for row in second_key:
        reason_counts[row["second_review_reason"]] = reason_counts.get(row["second_review_reason"], 0) + 1
    event_ids_second = sorted({row["event_id"] for row in second})
    duplicate_pairs = len(rows) - len({(row["event_id"], row["tweet_id"]) for row in rows})

    report = [
        "# Round B Reviewer Package Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Round B v2 input SHA-256: `{sha256_file(ROUND_B_V2)}`",
        f"- Protocol SHA-256: `{sha256_file(PROTOCOL)}`",
        f"- Split audit SHA-256: `{sha256_file(SPLIT_AUDIT)}`",
        "",
        "## Counts",
        "",
        f"- Primary reviewer rows: {len(primary)}",
        f"- Second reviewer rows: {len(second)}",
        f"- Unique Event IDs in second review: {len(event_ids_second)}",
        f"- Duplicate `(event_id, tweet_id)` pairs in input: {duplicate_pairs}",
        "",
        "## Second Reviewer Composition",
        "",
        "| Reason | Rows |",
        "| --- | ---: |",
    ]
    for reason, count in sorted(reason_counts.items()):
        report.append(f"| {reason} | {count} |")
    report.extend(
        [
            "",
            "## Instructions",
            "",
            "- Do not modify Event Card IDs, candidate titles, sample order, or source fields.",
            "- Fill only `reviewer_label`, `review_confidence`, `evidence_span`, `systematic_boundary_error`, and `review_notes`.",
            "- `reviewer_label` must be one of: `exact_candidate_support`, `parent_level_only_support`, `background_mention`, `out_of_scope`, `noise`.",
            "- `review_confidence` must be one of: `high`, `medium`, `low`.",
            "- `systematic_boundary_error` must be `true` or `false`; use `review_notes` for details.",
            "- Formal Round C remains blocked until Round B completion and retention decisions are applied.",
        ]
    )
    PACKAGE_REPORT.write_text("\n".join(report), encoding="utf-8")

    manifest = {
        "version": "round_B_reviewer_packages_v1.0",
        "status": "ready_for_manual_round_B_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "round_B_v2": str(ROUND_B_V2),
            "round_B_v2_sha256": sha256_file(ROUND_B_V2),
            "protocol": str(PROTOCOL),
            "protocol_sha256": sha256_file(PROTOCOL),
            "split_audit": str(SPLIT_AUDIT),
            "split_audit_sha256": sha256_file(SPLIT_AUDIT),
        },
        "outputs": {
            "primary": str(PRIMARY_OUT),
            "primary_sha256": sha256_file(PRIMARY_OUT),
            "second": str(SECOND_OUT),
            "second_sha256": sha256_file(SECOND_OUT),
            "second_key": str(SECOND_KEY_OUT),
            "second_key_sha256": sha256_file(SECOND_KEY_OUT),
            "report": str(PACKAGE_REPORT),
            "report_sha256": sha256_file(PACKAGE_REPORT),
        },
        "counts": {
            "primary_rows": len(primary),
            "second_rows": len(second),
            "second_reason_counts": reason_counts,
            "duplicate_event_tweet_pairs": duplicate_pairs,
        },
    }
    PACKAGE_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
