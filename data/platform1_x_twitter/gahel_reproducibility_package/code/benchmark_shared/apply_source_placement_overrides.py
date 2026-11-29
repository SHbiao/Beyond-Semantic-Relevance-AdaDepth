from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
DEDUP_DIR = DATASET_ROOT / "deduplicated_expansion"
INPUT_JSONL = DEDUP_DIR / "dedup_mentions.jsonl"

OVERRIDE_CSV = DEDUP_DIR / "source_placement_overrides.csv"
CORRECTED_JSONL = DEDUP_DIR / "dedup_mentions_placement_corrected.jsonl"
CORRECTED_CSV = DEDUP_DIR / "dedup_mentions_placement_corrected.csv"
CORRECTED_STORY_SUMMARY = DEDUP_DIR / "placement_corrected_storyline_summary.csv"
CORRECTED_QUERY_SUMMARY = DEDUP_DIR / "placement_corrected_query_summary.csv"
AUDIT_REPORT = DEDUP_DIR / "source_placement_audit_report.md"

MISPLACED_STARSHIP_QUERIES = {
    "Q33-04A_STARSHIP_IFT4_EPISODE",
    "Q33-04B_STARSHIP_IFT4_SPLASHDOWN_ATOMIC",
}
OLD_STORYLINE = "SL23_STARSHIP_FLIGHT_TESTS"
CANONICAL_STORYLINE = "SL24_EU_AI_ACT"


def query_level_hint(query_id: str) -> str:
    if query_id.startswith("QH-"):
        return "hard_pool"
    if "A_" in query_id:
        return "episode"
    if "B_" in query_id:
        return "atomic"
    return "unknown"


def query_priority(query_id: str) -> tuple[int, str]:
    rank = {"atomic": 0, "episode": 1, "hard_pool": 2}.get(query_level_hint(query_id), 3)
    return rank, query_id


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = sorted({key for row in rows for key in row.keys()}) if rows else ["tweet_id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in fields:
                value = row.get(field)
                if isinstance(value, (list, dict)):
                    out[field] = json.dumps(value, ensure_ascii=False)
                else:
                    out[field] = value
            writer.writerow(out)


def is_confirmed_misplacement(row: dict[str, Any]) -> bool:
    query_ids = set(row.get("source_query_ids") or [])
    story_ids = set(row.get("source_storyline_ids") or [])
    return (
        row.get("primary_storyline_id") == OLD_STORYLINE
        and CANONICAL_STORYLINE in story_ids
        and bool(query_ids & MISPLACED_STARSHIP_QUERIES)
    )


def canonical_query_id(row: dict[str, Any]) -> str:
    candidates = [q for q in row.get("source_query_ids", []) if q.startswith("Q34-")]
    if not candidates:
        raise ValueError(f"No EU AI Act query found for tweet_id={row.get('tweet_id')}")
    return sorted(candidates, key=query_priority)[0]


def summarize(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row.get(key) or "", []).append(row)
    summary = []
    for value, part in sorted(grouped.items()):
        summary.append(
            {
                key: value,
                "records": len(part),
                "unique_tweet_ids": len({r.get("tweet_id") for r in part}),
                "placement_corrected_records": sum(1 for r in part if r.get("placement_status") == "corrected_misplacement"),
                "hard_pool_source_records": sum(1 for r in part if "HARD_POOL" in (r.get("source_storyline_ids") or [])),
                "source_cross_storyline_records": sum(1 for r in part if len(r.get("source_storyline_ids") or []) > 1),
                "canonical_cross_storyline_records": sum(1 for r in part if r.get("canonical_cross_storyline_hit")),
                "media_present_records": sum(1 for r in part if r.get("media_present")),
            }
        )
    return summary


def main() -> None:
    rows = read_jsonl(INPUT_JSONL)
    corrected: list[dict[str, Any]] = []
    overrides: list[dict[str, Any]] = []

    for row in rows:
        out = row.copy()
        out["old_primary_storyline_id"] = row.get("primary_storyline_id")
        out["old_primary_query_id"] = row.get("primary_query_id")
        out["canonical_storyline_id"] = row.get("primary_storyline_id")
        out["canonical_query_id"] = row.get("primary_query_id")
        out["placement_status"] = "unchanged"
        out["placement_reason"] = ""
        out["affected_query_ids"] = []

        if is_confirmed_misplacement(row):
            affected = sorted(set(row.get("source_query_ids") or []) & MISPLACED_STARSHIP_QUERIES)
            new_query = canonical_query_id(row)
            out["primary_storyline_id"] = CANONICAL_STORYLINE
            out["primary_query_id"] = new_query
            out["query_level_hint"] = query_level_hint(new_query)
            out["canonical_storyline_id"] = CANONICAL_STORYLINE
            out["canonical_query_id"] = new_query
            out["placement_status"] = "corrected_misplacement"
            out["placement_reason"] = "EU AI Act records duplicated into Q33-04A/B Starship directories"
            out["affected_query_ids"] = affected
            overrides.append(
                {
                    "tweet_id": row.get("tweet_id"),
                    "old_primary_storyline_id": row.get("primary_storyline_id"),
                    "canonical_storyline_id": CANONICAL_STORYLINE,
                    "old_primary_query_id": row.get("primary_query_id"),
                    "canonical_query_id": new_query,
                    "affected_query_ids": json.dumps(affected, ensure_ascii=False),
                    "placement_status": "corrected_misplacement",
                    "placement_reason": "EU AI Act records duplicated into Q33-04A/B directories",
                }
            )

        # This canonical flag excludes the known Starship/EUAI placement error but
        # preserves HARD_POOL overlap as a source-level signal.
        source_stories = set(out.get("source_storyline_ids") or [])
        remaining_source_stories = set(source_stories)
        if out["placement_status"] == "corrected_misplacement":
            remaining_source_stories.discard(OLD_STORYLINE)
        out["canonical_cross_storyline_hit"] = len(remaining_source_stories) > 1
        out["canonical_cross_storyline_count"] = len(remaining_source_stories)
        corrected.append(out)

    if len(overrides) != 124:
        raise RuntimeError(f"Expected 124 placement overrides, found {len(overrides)}")

    corrected = sorted(corrected, key=lambda r: (r["primary_storyline_id"], query_priority(r["primary_query_id"]), r.get("tweet_id") or r.get("mention_id")))

    write_csv(overrides, OVERRIDE_CSV, fields=[
        "tweet_id",
        "old_primary_storyline_id",
        "canonical_storyline_id",
        "old_primary_query_id",
        "canonical_query_id",
        "affected_query_ids",
        "placement_status",
        "placement_reason",
    ])
    write_jsonl(corrected, CORRECTED_JSONL)
    write_csv(corrected, CORRECTED_CSV)
    write_csv(summarize(corrected, "primary_storyline_id"), CORRECTED_STORY_SUMMARY)
    write_csv(summarize(corrected, "primary_query_id"), CORRECTED_QUERY_SUMMARY)

    old_counts = Counter(row["primary_storyline_id"] for row in rows)
    new_counts = Counter(row["primary_storyline_id"] for row in corrected)
    affected_query_counts = Counter()
    affected_query_overlap = 0
    for row in overrides:
        affected_ids = json.loads(row["affected_query_ids"])
        if len(affected_ids) > 1:
            affected_query_overlap += 1
        for query_id in affected_ids:
            affected_query_counts[query_id] += 1

    residual_pairs = Counter()
    for row in corrected:
        if row["canonical_cross_storyline_hit"]:
            source_stories = set(row.get("source_storyline_ids") or [])
            if row["placement_status"] == "corrected_misplacement":
                source_stories.discard(OLD_STORYLINE)
            residual_pairs[tuple(sorted(source_stories))] += 1

    report_lines = [
        "# Source Placement Audit Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Input: `{INPUT_JSONL.name}`",
        f"- Input SHA-256: `{sha256_file(INPUT_JSONL)}`",
        f"- Override count: {len(overrides)}",
        "",
        "## Override Rule",
        "",
        "A record is corrected when all of the following hold:",
        "",
        f"- `primary_storyline_id = {OLD_STORYLINE}`",
        f"- `source_storyline_ids` includes `{CANONICAL_STORYLINE}`",
        "- `source_query_ids` includes `Q33-04A_STARSHIP_IFT4_EPISODE` or `Q33-04B_STARSHIP_IFT4_SPLASHDOWN_ATOMIC`",
        "",
        "The raw provenance fields are preserved. Only canonical primary placement fields are corrected in the placement-corrected view.",
        "",
        "## Storyline Count Shift",
        "",
        "| Storyline | Original Dedup N | Placement-corrected N | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for story in sorted(set(old_counts) | set(new_counts)):
        report_lines.append(f"| {story} | {old_counts[story]} | {new_counts[story]} | {new_counts[story] - old_counts[story]:+d} |")
    report_lines.extend(
        [
            "",
            "## Affected Starship Queries",
            "",
            f"- Unique corrected Tweet IDs: {len(overrides)}",
            f"- Records that appeared in both Q33-04A and Q33-04B source paths: {affected_query_overlap}",
            "",
            "| Query | Corrected records |",
            "| --- | ---: |",
        ]
    )
    for query_id, count in sorted(affected_query_counts.items()):
        report_lines.append(f"| {query_id} | {count} |")
    report_lines.extend(
        [
            "",
            "## Residual Canonical Cross-storyline Sources",
            "",
            "| Source storyline set | Records |",
            "| --- | ---: |",
        ]
    )
    for pair, count in residual_pairs.most_common():
        report_lines.append(f"| {', '.join(pair)} | {count} |")
    report_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The 124 corrected records are treated as EU AI Act canonical records, not Starship IFT4 records.",
            "- `source_storyline_ids`, `source_query_ids`, and `source_paths` remain unchanged for provenance.",
            "- The corrected canonical counts are `SL23_STARSHIP_FLIGHT_TESTS = 684` and `SL24_EU_AI_ACT = 376`.",
            "- Starship IFT4 should not be considered covered by the current raw collection; use IFT1-IFT3 unless a targeted IFT4 crawl is added later.",
            "",
            "## Output Hashes",
            "",
            f"- `{OVERRIDE_CSV.name}`: `{sha256_file(OVERRIDE_CSV)}`",
            f"- `{CORRECTED_JSONL.name}`: `{sha256_file(CORRECTED_JSONL)}`",
            f"- `{CORRECTED_CSV.name}`: `{sha256_file(CORRECTED_CSV)}`",
            f"- `{CORRECTED_STORY_SUMMARY.name}`: `{sha256_file(CORRECTED_STORY_SUMMARY)}`",
            f"- `{CORRECTED_QUERY_SUMMARY.name}`: `{sha256_file(CORRECTED_QUERY_SUMMARY)}`",
        ]
    )
    AUDIT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps({
        "input_records": len(rows),
        "corrected_records": len(corrected),
        "override_count": len(overrides),
        "old_storyline_counts": dict(sorted(old_counts.items())),
        "placement_corrected_storyline_counts": dict(sorted(new_counts.items())),
        "affected_query_counts": dict(sorted(affected_query_counts.items())),
        "residual_canonical_cross_storyline_records": sum(residual_pairs.values()),
        "outputs": [
            str(OVERRIDE_CSV),
            str(CORRECTED_JSONL),
            str(CORRECTED_CSV),
            str(AUDIT_REPORT),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
