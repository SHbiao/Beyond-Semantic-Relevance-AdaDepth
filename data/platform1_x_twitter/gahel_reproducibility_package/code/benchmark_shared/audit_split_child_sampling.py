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
ATOMIC_V2 = AUDIT_DIR / "atomic_events_v2_draft.csv"
OUT_CSV = AUDIT_DIR / "split_child_sampling_audit.csv"
REPORT = AUDIT_DIR / "split_child_sampling_audit_report.md"
MANIFEST = AUDIT_DIR / "split_child_sampling_audit_manifest.json"

SPLIT_GROUPS = {
    "AE31_05_WORKAROUND_GUIDANCE_ISSUED": [
        "AE31_05A_CROWDSTRIKE_REMEDIATION_GUIDANCE",
        "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE",
    ],
    "AE32_01_PRICE_AND_VISIONOS_ANNOUNCED": [
        "AE32_01A_VISION_PRO_PRICE_ANNOUNCED",
        "AE32_01B_VISIONOS_INTRODUCED",
    ],
    "AE32_02_EARLY_AVAILABILITY_DISCUSSION": [
        "AE32_02A_VISIONOS_SDK_AVAILABLE",
        "AE32_02B_DEVELOPER_KIT_AND_LABS_ANNOUNCED",
    ],
    "AE33_04_IFT2_VEHICLE_LOSSES": [
        "AE33_04A_IFT2_SUPER_HEAVY_LOSS",
        "AE33_04B_IFT2_SHIP_LOSS",
    ],
    "AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES": [
        "AE33_05A_IFT3_PAYLOAD_DOOR_DEMO",
        "AE33_05B_IFT3_PROPELLANT_TRANSFER_DEMO",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0].keys()) if rows else ["id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_keywords(value: str) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return [str(x).lower() for x in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return [part.strip().lower() for part in value.split("|") if part.strip()]


def keyword_hit_count(rows: list[dict[str, str]], keywords: list[str]) -> int:
    count = 0
    for row in rows:
        text = (row.get("text_clean") or "").lower()
        if any(keyword in text for keyword in keywords):
            count += 1
    return count


def main() -> None:
    round_b = read_csv(ROUND_B_V2)
    atom_rows = {row["atomic_event_id"]: row for row in read_csv(ATOMIC_V2)}
    by_event: dict[str, list[dict[str, str]]] = {}
    for row in round_b:
        by_event.setdefault(row["event_id"], []).append(row)

    audit_rows = []
    needs_attention = []
    for old_event_id, children in SPLIT_GROUPS.items():
        if len(children) != 2:
            raise RuntimeError(f"Only sibling pairs are supported: {old_event_id}")
        a, b = children
        rows_a = by_event.get(a, [])
        rows_b = by_event.get(b, [])
        tweets_a = {row["tweet_id"] for row in rows_a}
        tweets_b = {row["tweet_id"] for row in rows_b}
        shared = tweets_a & tweets_b
        union = tweets_a | tweets_b
        keywords_a = parse_keywords(atom_rows[a].get("keywords_for_coverage_audit", ""))
        keywords_b = parse_keywords(atom_rows[b].get("keywords_for_coverage_audit", ""))
        jaccard = round(len(shared) / len(union), 4) if union else 0.0
        row_ab = {
            "old_event_id": old_event_id,
            "child_event_id": a,
            "sibling_event_id": b,
            "sample_n": len(rows_a),
            "sibling_sample_n": len(rows_b),
            "shared_tweet_n": len(shared),
            "jaccard_overlap": jaccard,
            "child_keyword_hit_n": keyword_hit_count(rows_a, keywords_a),
            "sibling_keyword_hit_n": keyword_hit_count(rows_a, keywords_b),
            "child_keywords": json.dumps(keywords_a, ensure_ascii=False),
            "sibling_keywords": json.dumps(keywords_b, ensure_ascii=False),
            "audit_status": "needs_resampling" if jaccard >= 0.8 else "ok",
        }
        row_ba = {
            "old_event_id": old_event_id,
            "child_event_id": b,
            "sibling_event_id": a,
            "sample_n": len(rows_b),
            "sibling_sample_n": len(rows_a),
            "shared_tweet_n": len(shared),
            "jaccard_overlap": jaccard,
            "child_keyword_hit_n": keyword_hit_count(rows_b, keywords_b),
            "sibling_keyword_hit_n": keyword_hit_count(rows_b, keywords_a),
            "child_keywords": json.dumps(keywords_b, ensure_ascii=False),
            "sibling_keywords": json.dumps(keywords_a, ensure_ascii=False),
            "audit_status": "needs_resampling" if jaccard >= 0.8 else "ok",
        }
        audit_rows.extend([row_ab, row_ba])
        if jaccard >= 0.8:
            needs_attention.append(old_event_id)

    write_csv(audit_rows, OUT_CSV)

    report_lines = [
        "# Split-child Sampling Audit",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Round B v2 input: `{ROUND_B_V2.name}`",
        f"- Round B v2 SHA-256: `{sha256_file(ROUND_B_V2)}`",
        f"- Atomic v2 input: `{ATOMIC_V2.name}`",
        f"- Atomic v2 SHA-256: `{sha256_file(ATOMIC_V2)}`",
        "",
        "## Summary",
        "",
        f"- Split parent groups checked: {len(SPLIT_GROUPS)}",
        f"- Split child rows: {len(audit_rows)}",
        f"- Groups needing resampling by Jaccard >= 0.8: {len(set(needs_attention))}",
        "",
        "## Pair Results",
        "",
        "| Old event | Child A | Child B | Shared tweets | Jaccard | Status |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for old_event_id, children in SPLIT_GROUPS.items():
        a, b = children
        rows_a = by_event.get(a, [])
        rows_b = by_event.get(b, [])
        tweets_a = {row["tweet_id"] for row in rows_a}
        tweets_b = {row["tweet_id"] for row in rows_b}
        shared = len(tweets_a & tweets_b)
        union = len(tweets_a | tweets_b)
        jaccard = round(shared / union, 4) if union else 0.0
        status = "needs_resampling" if jaccard >= 0.8 else "ok"
        report_lines.append(f"| {old_event_id} | {a} | {b} | {shared} | {jaccard} | {status} |")
    report_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Moderate overlap is acceptable because a post may discuss both sibling events.",
            "- Jaccard close to 1 indicates mechanical reuse of the same sample pool and should be resampled before Round B.",
        ]
    )
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "version": "split_child_sampling_audit_v1.0",
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "round_B_v2": str(ROUND_B_V2),
        "round_B_v2_sha256": sha256_file(ROUND_B_V2),
        "atomic_v2": str(ATOMIC_V2),
        "atomic_v2_sha256": sha256_file(ATOMIC_V2),
        "output": str(OUT_CSV),
        "output_sha256": sha256_file(OUT_CSV),
        "groups_checked": len(SPLIT_GROUPS),
        "groups_needing_resampling": sorted(set(needs_attention)),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "groups_checked": len(SPLIT_GROUPS),
        "rows": len(audit_rows),
        "groups_needing_resampling": sorted(set(needs_attention)),
        "output": str(OUT_CSV),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
