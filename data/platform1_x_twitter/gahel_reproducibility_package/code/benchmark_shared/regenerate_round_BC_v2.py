from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
AUDIT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
CANONICAL_JSONL = DATASET_ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
EPISODES_V2 = AUDIT_DIR / "episodes_v2_draft.csv"
ATOMIC_V2 = AUDIT_DIR / "atomic_events_v2_draft.csv"
COVERAGE_V2 = AUDIT_DIR / "event_card_coverage_matrix_v2.csv"
ROUND_B_V2 = AUDIT_DIR / "social_coverage_review_round_B_v2.csv"
ROUND_C_V2 = AUDIT_DIR / "boundary_conflict_round_C_v2.csv"
REPORT = AUDIT_DIR / "round_BC_v2_generation_report.md"
MANIFEST = AUDIT_DIR / "round_BC_v2_generation_manifest.json"

ROUND_B_LABELS = ["exact_candidate_support", "parent_level_only_support", "background_mention", "out_of_scope", "noise"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = sorted({key for row in rows for key in row}) if rows else ["id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in fields:
                value = row.get(field, "")
                out[field] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
            writer.writerow(out)


def parse_jsonish_list(value: str) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return [part.strip() for part in value.split("|") if part.strip()]


def date_key(value: str | None) -> str:
    if not value:
        return ""
    match = re.search(r"(\d{4}-\d{2}-\d{2})", value)
    return match.group(1) if match else value[:10]


def row_matches_keywords(row: dict[str, Any], keywords: list[str]) -> bool:
    text = (row.get("text_clean") or row.get("text_raw") or "").lower()
    return any(keyword.lower() in text for keyword in keywords if keyword)


def support_rows(rows: list[dict[str, Any]], storyline_id: str, query_ids: list[str], keywords: list[str]) -> list[dict[str, Any]]:
    query_set = set(query_ids)
    out = []
    seen = set()
    for row in rows:
        if row.get("primary_storyline_id") != storyline_id:
            continue
        query_hit = bool(query_set & set(row.get("source_query_ids") or []))
        keyword_hit = row_matches_keywords(row, keywords)
        if not query_hit and not keyword_hit:
            continue
        tweet_id = row.get("tweet_id")
        if tweet_id in seen:
            continue
        seen.add(tweet_id)
        if query_hit and keyword_hit:
            reason = "query_and_keyword"
        elif query_hit:
            reason = "query"
        else:
            reason = "keyword"
        out.append({
            "tweet_id": tweet_id,
            "text_clean": row.get("text_clean"),
            "created_at": row.get("created_at"),
            "media_present": row.get("media_present"),
            "primary_query_id": row.get("primary_query_id"),
            "source_query_ids": row.get("source_query_ids"),
            "heuristic_support_reason": reason,
            "exact_text_duplicate_group_id": row.get("exact_text_duplicate_group_id"),
        })
    return out


def status(storyline_id: str, level: str, support_n: int) -> str:
    if storyline_id == "SL24_EU_AI_ACT" and level == "atomic_event":
        if support_n >= 20:
            return "sparse_but_usable"
        return "insufficient_for_atomic"
    if support_n >= 150:
        return "well_covered"
    if support_n >= 80:
        return "moderately_covered"
    if support_n >= 20:
        return "sparse_but_usable"
    return "insufficient"


def sample_limit(candidate_status: str) -> int | None:
    if candidate_status == "well_covered":
        return 30
    if candidate_status == "moderately_covered":
        return 20
    return None


def stable_sample(rows: list[dict[str, Any]], event_id: str, limit: int | None) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"{event_id}|{r.get('tweet_id')}".encode("utf-8")).hexdigest())
    return ordered if limit is None else ordered[:limit]


def build_round_c(episodes: list[dict[str, str]], atoms: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    atoms_by_episode: dict[str, list[dict[str, str]]] = {}
    episodes_by_story: dict[str, list[dict[str, str]]] = {}
    for atom in atoms:
        atoms_by_episode.setdefault(atom["episode_id"], []).append(atom)
    for ep in episodes:
        episodes_by_story.setdefault(ep["storyline_id"], []).append(ep)
    for episode_id, part in atoms_by_episode.items():
        for i, a in enumerate(part):
            for b in part[i + 1:]:
                out.append({
                    "event_id_a": a["atomic_event_id"],
                    "event_id_b": b["atomic_event_id"],
                    "relation_type": "same_episode_different_atomic",
                    "conflict_focus": "Distinguish atomic boundaries inside the same Episode.",
                    "manual_pair_decision": "",
                    "reviewer_notes": "",
                })
    for story_id, part in episodes_by_story.items():
        for i, a in enumerate(part):
            for b in part[i + 1:]:
                out.append({
                    "event_id_a": a["episode_id"],
                    "event_id_b": b["episode_id"],
                    "relation_type": "same_storyline_different_episode",
                    "conflict_focus": "Distinguish temporally adjacent or semantically similar Episodes.",
                    "manual_pair_decision": "",
                    "reviewer_notes": "",
                })
    for atom in atoms:
        out.append({
            "event_id_a": atom["atomic_event_id"],
            "event_id_b": atom["episode_id"],
            "relation_type": "atomic_vs_whole_episode_discussion",
            "conflict_focus": "Decide whether a post supports the Atomic event or only the parent Episode.",
            "manual_pair_decision": "",
            "reviewer_notes": "",
        })
    for a, b, focus in [
        ("SL23_STARSHIP_FLIGHT_TESTS", "SL24_CROWDSTRIKE_OUTAGE", "failure/outage terminology"),
        ("SL23_VISION_PRO_ROLLOUT", "SL24_EU_AI_ACT", "technology and AI discourse"),
        ("SL23_STARSHIP_FLIGHT_TESTS", "SL24_EU_AI_ACT", "confirmed placement-error boundary"),
    ]:
        out.append({
            "event_id_a": a,
            "event_id_b": b,
            "relation_type": "cross_storyline_similar_entity_or_discourse",
            "conflict_focus": focus,
            "manual_pair_decision": "",
            "reviewer_notes": "",
        })
    return out


def main() -> None:
    rows = read_jsonl(CANONICAL_JSONL)
    episodes = read_csv(EPISODES_V2)
    atoms = read_csv(ATOMIC_V2)

    coverage = []
    round_b = []
    for ep in episodes:
        query_ids = parse_jsonish_list(ep.get("source_query_ids", ""))
        keywords = [ep.get("episode_title", "")]
        support = support_rows(rows, ep["storyline_id"], query_ids, keywords)
        dates = [date_key(r["created_at"]) for r in support if date_key(r["created_at"])]
        candidate_status = status(ep["storyline_id"], "episode", len(support))
        coverage.append({
            "event_id": ep["episode_id"],
            "event_level": "episode",
            "storyline_id": ep["storyline_id"],
            "episode_id": ep["episode_id"],
            "atomic_event_id": "",
            "canonical_summary": ep.get("episode_title", ""),
            "heuristic_support_records": len(support),
            "candidate_coverage_status": candidate_status,
            "observation_window_start": min(dates) if dates else "",
            "observation_window_end": max(dates) if dates else "",
            "manual_confirmed_support_records": "",
            "manual_precision_estimate": "",
            "final_boundary_decision": "",
        })
        for item in stable_sample(support, ep["episode_id"], sample_limit(candidate_status)):
            round_b.append({
                "event_id": ep["episode_id"],
                "event_level": "episode",
                "storyline_id": ep["storyline_id"],
                "episode_id": ep["episode_id"],
                "atomic_event_id": "",
                **item,
                "manual_support_label": "",
                "manual_support_label_options": "|".join(ROUND_B_LABELS),
                "reviewer_notes": "",
            })

    for atom in atoms:
        query_ids = parse_jsonish_list(atom.get("source_query_ids", ""))
        keywords = parse_jsonish_list(atom.get("keywords_for_coverage_audit", ""))
        support = support_rows(rows, atom["storyline_id"], query_ids, keywords)
        dates = [date_key(r["created_at"]) for r in support if date_key(r["created_at"])]
        candidate_status = status(atom["storyline_id"], "atomic_event", len(support))
        coverage.append({
            "event_id": atom["atomic_event_id"],
            "event_level": "atomic_event",
            "storyline_id": atom["storyline_id"],
            "episode_id": atom["episode_id"],
            "atomic_event_id": atom["atomic_event_id"],
            "canonical_summary": atom.get("canonical_summary", ""),
            "heuristic_support_records": len(support),
            "candidate_coverage_status": candidate_status,
            "observation_window_start": min(dates) if dates else "",
            "observation_window_end": max(dates) if dates else "",
            "manual_confirmed_support_records": "",
            "manual_precision_estimate": "",
            "final_boundary_decision": "",
        })
        for item in stable_sample(support, atom["atomic_event_id"], sample_limit(candidate_status)):
            round_b.append({
                "event_id": atom["atomic_event_id"],
                "event_level": "atomic_event",
                "storyline_id": atom["storyline_id"],
                "episode_id": atom["episode_id"],
                "atomic_event_id": atom["atomic_event_id"],
                **item,
                "manual_support_label": "",
                "manual_support_label_options": "|".join(ROUND_B_LABELS),
                "reviewer_notes": "",
            })

    round_c = build_round_c(episodes, atoms)
    write_csv(coverage, COVERAGE_V2)
    write_csv(round_b, ROUND_B_V2)
    write_csv(round_c, ROUND_C_V2)

    status_counts = Counter(row["candidate_coverage_status"] for row in coverage)
    report = [
        "# Round B/C v2 Generation Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        "- Status: empty manual-review tables regenerated from v2 draft Event Cards",
        f"- Canonical input SHA-256: `{sha256_file(CANONICAL_JSONL)}`",
        f"- Episodes v2 SHA-256: `{sha256_file(EPISODES_V2)}`",
        f"- Atomic v2 SHA-256: `{sha256_file(ATOMIC_V2)}`",
        "",
        "## Counts",
        "",
        f"- Coverage candidates: {len(coverage)}",
        f"- Round B review rows: {len(round_b)}",
        f"- Round C conflict rows: {len(round_c)}",
        "",
        "## Coverage Status Counts",
        "",
        "| Status | Count |",
        "| --- | ---: |",
    ]
    for key, value in sorted(status_counts.items()):
        report.append(f"| {key} | {value} |")
    report.extend([
        "",
        "## Round B Label Set",
        "",
        "`exact_candidate_support`, `parent_level_only_support`, `background_mention`, `out_of_scope`, `noise`",
    ])
    REPORT.write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "version": "round_BC_v2_after_round_A",
        "status": "empty_review_tables_not_completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "coverage_v2": str(COVERAGE_V2),
        "coverage_v2_sha256": sha256_file(COVERAGE_V2),
        "round_B_v2": str(ROUND_B_V2),
        "round_B_v2_sha256": sha256_file(ROUND_B_V2),
        "round_C_v2": str(ROUND_C_V2),
        "round_C_v2_sha256": sha256_file(ROUND_C_V2),
        "counts": {
            "coverage_candidates": len(coverage),
            "round_B_review_rows": len(round_b),
            "round_C_conflict_rows": len(round_c),
        },
        "label_set": ROUND_B_LABELS,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["counts"] | {"status_counts": dict(status_counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
