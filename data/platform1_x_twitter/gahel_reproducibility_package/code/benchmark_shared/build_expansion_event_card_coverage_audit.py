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
CANONICAL_JSONL = DATASET_ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
OVERRIDE_CSV = DATASET_ROOT / "deduplicated_expansion" / "source_placement_overrides.csv"
OUTPUT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
STANDARDIZATION_REPORT_DIR = DATASET_ROOT / "reports" / "expansion_standardization"
CANONICAL_MANIFEST = STANDARDIZATION_REPORT_DIR / "expansion_canonical_dataset_v1.0_manifest.json"


STORYLINES = [
    {
        "storyline_id": "SL24_CROWDSTRIKE_OUTAGE",
        "storyline_name": "CrowdStrike July 2024 global Windows outage",
        "description": "CrowdStrike's July 2024 defective Falcon content update, the resulting global Windows disruption, and recovery process.",
        "density_type": "high_burst_density",
        "event_card_decision": "audit_first_keep_all_raw",
    },
    {
        "storyline_id": "SL23_VISION_PRO_ROLLOUT",
        "storyline_name": "Apple Vision Pro announcement and rollout",
        "description": "Apple Vision Pro's announcement and initial US rollout.",
        "density_type": "medium_product_rollout",
        "event_card_decision": "audit_first",
    },
    {
        "storyline_id": "SL23_STARSHIP_FLIGHT_TESTS",
        "storyline_name": "SpaceX Starship integrated flight tests 1-3",
        "description": "SpaceX Starship's first three integrated flight tests from April 2023 to March 2024.",
        "density_type": "recurring_high_similarity_engineering_tests",
        "event_card_decision": "exclude_ift4_current_version",
    },
    {
        "storyline_id": "SL24_EU_AI_ACT",
        "storyline_name": "EU AI Act legislative milestones",
        "description": "The EU AI Act's political agreement, parliamentary approval, council adoption, and entry into force.",
        "density_type": "naturally_sparse_storyline",
        "event_card_decision": "do_not_recrawl_adapt_granularity_to_evidence",
    },
]


EPISODES = [
    {
        "episode_id": "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE",
        "storyline_id": "SL24_CROWDSTRIKE_OUTAGE",
        "episode_title": "Defective Falcon content update and initial Windows outage",
        "source_query_ids": ["Q31-01A_CROWDSTRIKE_INITIAL_OUTAGE_EPISODE", "Q31-01B_CROWDSTRIKE_FALCON_UPDATE_ATOMIC"],
        "boundary_note": "Covers the faulty content update and the first visible Windows host failures.",
    },
    {
        "episode_id": "EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION",
        "storyline_id": "SL24_CROWDSTRIKE_OUTAGE",
        "episode_title": "Airline and travel disruption",
        "source_query_ids": ["Q31-02A_CROWDSTRIKE_AIRLINES_EPISODE", "Q31-02B_CROWDSTRIKE_FLIGHT_DISRUPTION_ATOMIC"],
        "boundary_note": "Covers flight delays, cancellations, airport disruption, and airline operational impacts.",
    },
    {
        "episode_id": "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS",
        "storyline_id": "SL24_CROWDSTRIKE_OUTAGE",
        "episode_title": "Public services and operational failures",
        "source_query_ids": ["Q31-03A_CROWDSTRIKE_PUBLIC_SERVICES_EPISODE", "Q31-03B_CROWDSTRIKE_SERVICE_FAILURES_ATOMIC"],
        "boundary_note": "Covers public services, healthcare, emergency systems, banking, and other operational failures.",
    },
    {
        "episode_id": "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX",
        "storyline_id": "SL24_CROWDSTRIKE_OUTAGE",
        "episode_title": "Recovery, workaround, and root-cause explanation",
        "source_query_ids": ["Q31-04A_CROWDSTRIKE_CAUSE_RECOVERY_EPISODE", "Q31-04B_CROWDSTRIKE_FIX_STATEMENT_ATOMIC"],
        "boundary_note": "Covers workaround guidance, recovery process, Channel File 291, and root-cause statements.",
    },
    {
        "episode_id": "EP32_01_VISION_PRO_ANNOUNCEMENT",
        "storyline_id": "SL23_VISION_PRO_ROLLOUT",
        "episode_title": "Vision Pro announcement",
        "source_query_ids": ["Q32-01A_VISION_PRO_ANNOUNCEMENT_EPISODE", "Q32-01B_VISION_PRO_PRICE_VISIONOS_ATOMIC"],
        "boundary_note": "Covers Apple's announcement, price, platform naming, and launch positioning.",
    },
    {
        "episode_id": "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION",
        "storyline_id": "SL23_VISION_PRO_ROLLOUT",
        "episode_title": "Vision Pro early availability and prelaunch discussion",
        "source_query_ids": ["Q32-02A_VISION_PRO_PREORDER_EPISODE", "Q32-02B_VISION_PRO_ORDER_STATUS_ATOMIC"],
        "boundary_note": "Covers early availability, possible pre-order discussion, developer preparation, and prelaunch purchase intent; manual review must verify whether actual pre-orders are present.",
    },
    {
        "episode_id": "EP32_03_VISION_PRO_US_LAUNCH",
        "storyline_id": "SL23_VISION_PRO_ROLLOUT",
        "episode_title": "Vision Pro US launch",
        "source_query_ids": ["Q32-03A_VISION_PRO_US_LAUNCH_EPISODE", "Q32-03B_VISION_PRO_FIRST_DAY_ATOMIC"],
        "boundary_note": "Covers the US retail launch, first-day pickup, demos, and early owner reactions.",
    },
    {
        "episode_id": "EP33_01_STARSHIP_IFT1",
        "storyline_id": "SL23_STARSHIP_FLIGHT_TESTS",
        "episode_title": "Starship integrated flight test 1",
        "source_query_ids": ["Q33-01A_STARSHIP_IFT1_EPISODE", "Q33-01B_STARSHIP_IFT1_FAILURE_ATOMIC"],
        "boundary_note": "Covers the April 2023 first integrated flight test and vehicle loss.",
    },
    {
        "episode_id": "EP33_02_STARSHIP_IFT2",
        "storyline_id": "SL23_STARSHIP_FLIGHT_TESTS",
        "episode_title": "Starship integrated flight test 2",
        "source_query_ids": ["Q33-02A_STARSHIP_IFT2_EPISODE", "Q33-02B_STARSHIP_IFT2_HOT_STAGING_ATOMIC"],
        "boundary_note": "Covers the November 2023 second integrated flight test, including hot staging and vehicle losses.",
    },
    {
        "episode_id": "EP33_03_STARSHIP_IFT3",
        "storyline_id": "SL23_STARSHIP_FLIGHT_TESTS",
        "episode_title": "Starship integrated flight test 3",
        "source_query_ids": ["Q33-03A_STARSHIP_IFT3_EPISODE", "Q33-03B_STARSHIP_IFT3_FLIGHT_EVENTS_ATOMIC"],
        "boundary_note": "Covers the March 2024 third integrated flight test and major flight milestones.",
    },
    {
        "episode_id": "EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT",
        "storyline_id": "SL24_EU_AI_ACT",
        "episode_title": "EU AI Act political agreement",
        "source_query_ids": ["Q34-01A_EU_AI_ACT_POLITICAL_AGREEMENT_EPISODE", "Q34-01B_EU_AI_ACT_TRILOGUE_DEAL_ATOMIC"],
        "boundary_note": "Covers the December 2023 trilogue and political agreement.",
    },
    {
        "episode_id": "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL",
        "storyline_id": "SL24_EU_AI_ACT",
        "episode_title": "European Parliament approval",
        "source_query_ids": ["Q34-02A_EU_AI_ACT_PARLIAMENT_APPROVAL_EPISODE", "Q34-02B_EU_AI_ACT_PARLIAMENT_VOTE_ATOMIC"],
        "boundary_note": "Covers parliamentary approval, adoption, and voting discussion.",
    },
    {
        "episode_id": "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION",
        "storyline_id": "SL24_EU_AI_ACT",
        "episode_title": "Council final adoption",
        "source_query_ids": ["Q34-03A_EU_AI_ACT_COUNCIL_ADOPTION_EPISODE", "Q34-03B_EU_AI_ACT_COUNCIL_FINAL_APPROVAL_ATOMIC"],
        "boundary_note": "Covers Council adoption and final approval references.",
    },
    {
        "episode_id": "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE",
        "storyline_id": "SL24_EU_AI_ACT",
        "episode_title": "Entry into force and obligations timeline",
        "source_query_ids": ["Q34-04A_EU_AI_ACT_ENTRY_INTO_FORCE_EPISODE", "Q34-04B_EU_AI_ACT_OBLIGATIONS_TIMELINE_ATOMIC"],
        "boundary_note": "Covers entry into force and phased compliance or obligations timeline discussion.",
    },
]


ATOMIC_EVENTS = [
    ("AE31_01_FALCON_UPDATE_RELEASED", "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "faulty_update", "CrowdStrike released or deployed a defective Falcon content update.", ["falcon", "content update", "sensor"], ["Q31-01B_CROWDSTRIKE_FALCON_UPDATE_ATOMIC"]),
    ("AE31_02_WINDOWS_HOSTS_BSOD_LOOP", "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "system_failure", "Windows hosts entered blue-screen, crash, or reboot-loop failures.", ["bsod", "blue screen", "reboot", "crash", "windows hosts"], ["Q31-01A_CROWDSTRIKE_INITIAL_OUTAGE_EPISODE"]),
    ("AE31_03_AIRLINE_DELAYS_CANCELLATIONS", "EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION", "travel_disruption", "Airlines delayed or cancelled flights because of the outage.", ["flight", "airline", "airport", "cancel", "delay"], ["Q31-02A_CROWDSTRIKE_AIRLINES_EPISODE", "Q31-02B_CROWDSTRIKE_FLIGHT_DISRUPTION_ATOMIC"]),
    ("AE31_04_PUBLIC_SERVICE_FAILURES", "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS", "service_disruption", "Public services or critical operations reported outage-related failures.", ["911", "hospital", "health", "bank", "public service", "emergency"], ["Q31-03A_CROWDSTRIKE_PUBLIC_SERVICES_EPISODE", "Q31-03B_CROWDSTRIKE_SERVICE_FAILURES_ATOMIC"]),
    ("AE31_05_WORKAROUND_GUIDANCE_ISSUED", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", "workaround", "CrowdStrike or Microsoft issued workaround or recovery guidance.", ["workaround", "recovery", "fix", "guidance", "safe mode"], ["Q31-04A_CROWDSTRIKE_CAUSE_RECOVERY_EPISODE", "Q31-04B_CROWDSTRIKE_FIX_STATEMENT_ATOMIC"]),
    ("AE31_06_CHANNEL_FILE_291_IDENTIFIED", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", "root_cause", "Channel File 291 was identified as part of the technical cause.", ["channel file 291", "file 291"], ["Q31-04B_CROWDSTRIKE_FIX_STATEMENT_ATOMIC"]),
    ("AE31_07_ROOT_CAUSE_PUBLISHED", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", "root_cause", "CrowdStrike published a root-cause or post-incident explanation.", ["root cause", "post incident", "preliminary post incident", "rca"], ["Q31-04A_CROWDSTRIKE_CAUSE_RECOVERY_EPISODE"]),
    ("AE32_01_PRICE_AND_VISIONOS_ANNOUNCED", "EP32_01_VISION_PRO_ANNOUNCEMENT", "product_announcement", "Apple announced Vision Pro's price and visionOS positioning.", ["$3499", "3,499", "visionos", "price"], ["Q32-01B_VISION_PRO_PRICE_VISIONOS_ATOMIC"]),
    ("AE32_02_EARLY_AVAILABILITY_DISCUSSION", "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION", "prelaunch_availability", "Posts discussed Vision Pro early availability, possible pre-orders, order status, or prelaunch purchase intent.", ["preorder", "pre-order", "preorders", "order", "developer", "availability"], ["Q32-02A_VISION_PRO_PREORDER_EPISODE", "Q32-02B_VISION_PRO_ORDER_STATUS_ATOMIC"]),
    ("AE32_03_FIRST_DAY_US_LAUNCH", "EP32_03_VISION_PRO_US_LAUNCH", "product_launch", "Vision Pro launched in the United States with first-day pickups or demos.", ["first day", "launch day", "pickup", "demo", "apple store"], ["Q32-03A_VISION_PRO_US_LAUNCH_EPISODE", "Q32-03B_VISION_PRO_FIRST_DAY_ATOMIC"]),
    ("AE33_01_IFT1_LIFTOFF", "EP33_01_STARSHIP_IFT1", "launch", "Starship lifted off in the first integrated flight test.", ["ift1", "first flight test", "liftoff", "lifted off"], ["Q33-01A_STARSHIP_IFT1_EPISODE"]),
    ("AE33_02_IFT1_VEHICLE_LOSS", "EP33_01_STARSHIP_IFT1", "flight_failure", "The first integrated flight test ended with vehicle loss or flight termination.", ["exploded", "flight termination", "rapid unscheduled", "failure", "lost"], ["Q33-01B_STARSHIP_IFT1_FAILURE_ATOMIC"]),
    ("AE33_03_IFT2_HOT_STAGING", "EP33_02_STARSHIP_IFT2", "flight_milestone", "Starship performed hot staging during the second integrated flight test.", ["hot staging", "hot-stage", "stage separation"], ["Q33-02B_STARSHIP_IFT2_HOT_STAGING_ATOMIC"]),
    ("AE33_04_IFT2_VEHICLE_LOSSES", "EP33_02_STARSHIP_IFT2", "flight_failure", "The booster and ship were lost during or after the second integrated flight test.", ["booster", "ship", "lost", "exploded", "flight termination"], ["Q33-02A_STARSHIP_IFT2_EPISODE"]),
    ("AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES", "EP33_03_STARSHIP_IFT3", "flight_milestone", "Starship achieved major flight milestones during the third integrated flight test.", ["ift3", "third flight test", "payload door", "propellant transfer", "space"], ["Q33-03A_STARSHIP_IFT3_EPISODE", "Q33-03B_STARSHIP_IFT3_FLIGHT_EVENTS_ATOMIC"]),
    ("AE33_06_IFT3_REENTRY_LOSS", "EP33_03_STARSHIP_IFT3", "flight_failure", "The third integrated flight test ended with loss during re-entry or late flight.", ["reentry", "re-entry", "lost", "splashdown", "plasma"], ["Q33-03B_STARSHIP_IFT3_FLIGHT_EVENTS_ATOMIC"]),
    ("AE34_01_TRILOGUE_POLITICAL_DEAL", "EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT", "political_agreement", "EU institutions reached a political agreement on the AI Act after trilogue negotiations.", ["trilogue", "political agreement", "deal", "we have a deal"], ["Q34-01A_EU_AI_ACT_POLITICAL_AGREEMENT_EPISODE", "Q34-01B_EU_AI_ACT_TRILOGUE_DEAL_ATOMIC"]),
    ("AE34_02_PARLIAMENT_APPROVAL_VOTE", "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL", "legislative_vote", "The European Parliament approved or adopted the EU AI Act.", ["parliament", "approved", "adopted", "vote", "passed"], ["Q34-02A_EU_AI_ACT_PARLIAMENT_APPROVAL_EPISODE", "Q34-02B_EU_AI_ACT_PARLIAMENT_VOTE_ATOMIC"]),
    ("AE34_03_COUNCIL_FINAL_ADOPTION", "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION", "legislative_adoption", "The Council gave final approval or adopted the EU AI Act.", ["council", "final approval", "adopted", "final adoption"], ["Q34-03A_EU_AI_ACT_COUNCIL_ADOPTION_EPISODE", "Q34-03B_EU_AI_ACT_COUNCIL_FINAL_APPROVAL_ATOMIC"]),
    ("AE34_04_ENTRY_INTO_FORCE", "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE", "entry_into_force", "The EU AI Act entered into force.", ["entered into force", "entry into force", "august 1", "in force"], ["Q34-04A_EU_AI_ACT_ENTRY_INTO_FORCE_EPISODE"]),
    ("AE34_05_OBLIGATIONS_TIMELINE", "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE", "compliance_timeline", "Posts discussed the AI Act's phased obligations or compliance timeline.", ["obligations", "compliance", "timeline", "phased", "apply"], ["Q34-04B_EU_AI_ACT_OBLIGATIONS_TIMELINE_ATOMIC"]),
]


REVIEW_RISKS = {
    "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION": (
        "highest",
        "Verify whether Q32-02 records are true pre-orders, developer preparation, prelaunch expectations, or query/content mismatch.",
        "keep_or_rename_after_manual_review",
    ),
    "AE32_01_PRICE_AND_VISIONOS_ANNOUNCED": (
        "high",
        "Candidate may combine two independently mentionable facts: product price and visionOS introduction.",
        "split_or_demote",
    ),
    "AE33_04_IFT2_VEHICLE_LOSSES": (
        "high",
        "Candidate combines booster loss and ship loss; generic ship/booster/lost terms overestimate support.",
        "split_or_demote",
    ),
    "AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES": (
        "highest",
        "Major milestones is an aggregate of payload-door, propellant-transfer, coast, re-entry, and other milestones rather than one clear atomic event.",
        "split_or_remove",
    ),
    "AE34_04_ENTRY_INTO_FORCE": (
        "highest",
        "Sparse EU AI Act event; likely better represented at Episode level unless posts clearly anchor entry into force.",
        "demote_or_remove",
    ),
    "AE34_05_OBLIGATIONS_TIMELINE": (
        "highest",
        "Obligations timeline is policy-discussion-like and may not be a single occurrence event.",
        "demote",
    ),
    "AE31_04_PUBLIC_SERVICE_FAILURES": (
        "high",
        "Candidate may be a collection of parallel consequences across hospitals, emergency services, banking, and public services.",
        "split_or_demote",
    ),
    "AE31_05_WORKAROUND_GUIDANCE_ISSUED": (
        "high",
        "Candidate conflates CrowdStrike and Microsoft guidance; authoritative source must identify actor, time, and concrete action.",
        "split_or_rewrite",
    ),
}


FINAL_BOUNDARY_DECISIONS = ["keep", "split", "merge", "demote", "remove"]
ROUND_A_DECISIONS = ["keep", "split", "merge", "demote_to_episode", "remove"]
ROUND_B_LABELS = ["exact_candidate_support", "parent_level_only_support", "background_mention", "out_of_scope", "noise"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(DATASET_ROOT).as_posix()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in fields:
                value = row.get(field)
                out[field] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
            writer.writerow(out)


def date_key(value: str | None) -> str:
    if not value:
        return ""
    match = re.search(r"(\d{4}-\d{2}-\d{2})", value)
    return match.group(1) if match else value[:10]


def row_matches_keywords(row: dict[str, Any], keywords: list[str]) -> bool:
    text = (row.get("text_clean") or row.get("text_raw") or "").lower()
    return any(keyword.lower() in text for keyword in keywords)


def support_stats(rows: list[dict[str, Any]], storyline_id: str, query_ids: list[str], keywords: list[str]) -> dict[str, Any]:
    story_rows = [r for r in rows if r["primary_storyline_id"] == storyline_id]
    query_set = set(query_ids)
    query_supported = [r for r in story_rows if query_set & set(r.get("source_query_ids") or [])]
    keyword_supported = [r for r in story_rows if row_matches_keywords(r, keywords)]
    support_union = {r["tweet_id"]: r for r in query_supported + keyword_supported}
    dates = [date_key(r.get("created_at")) for r in support_union.values() if date_key(r.get("created_at"))]
    date_counts = Counter(dates)
    exact_dup = sum(1 for r in support_union.values() if r.get("exact_text_duplicate_group_id"))
    support_n = len(support_union)
    return {
        "query_supported_records": len(query_supported),
        "keyword_supported_records": len(keyword_supported),
        "support_union_records": support_n,
        "heuristic_support_records": support_n,
        "manual_relevant_estimate": "pending_manual_review",
        "manual_confirmed_support_records": "",
        "manual_review_n": "",
        "manual_exact_support_n": "",
        "manual_episode_only_n": "",
        "manual_noise_n": "",
        "manual_precision_estimate": "",
        "final_boundary_decision": "",
        "review_reason": "",
        "authoritative_source": "",
        "canonical_event_date": "",
        "cross_query_support": sum(1 for r in support_union.values() if (r.get("cross_query_count") or 0) > 1),
        "exact_text_duplication_rate": round(exact_dup / support_n, 4) if support_n else 0.0,
        "media_present_rate": round(sum(1 for r in support_union.values() if r.get("media_present")) / support_n, 4) if support_n else 0.0,
        "observation_window_start": min(dates) if dates else "",
        "observation_window_end": max(dates) if dates else "",
        "top_date": date_counts.most_common(1)[0][0] if date_counts else "",
        "top_date_records": date_counts.most_common(1)[0][1] if date_counts else 0,
    }


def support_rows_for_candidate(rows: list[dict[str, Any]], storyline_id: str, query_ids: list[str], keywords: list[str]) -> list[dict[str, Any]]:
    query_set = set(query_ids)
    out = []
    for row in rows:
        if row["primary_storyline_id"] != storyline_id:
            continue
        query_hit = bool(query_set & set(row.get("source_query_ids") or []))
        keyword_hit = row_matches_keywords(row, keywords)
        if not query_hit and not keyword_hit:
            continue
        if query_hit and keyword_hit:
            reason = "query_and_keyword"
        elif query_hit:
            reason = "query"
        else:
            reason = "keyword"
        out.append({
            "tweet_id": row.get("tweet_id"),
            "text_clean": row.get("text_clean"),
            "created_at": row.get("created_at"),
            "media_present": row.get("media_present"),
            "primary_storyline_id": row.get("primary_storyline_id"),
            "primary_query_id": row.get("primary_query_id"),
            "source_query_ids": row.get("source_query_ids"),
            "source_paths": row.get("source_paths"),
            "heuristic_support_reason": reason,
            "exact_text_duplicate_group_id": row.get("exact_text_duplicate_group_id"),
        })
    return out


def stable_sample(rows: list[dict[str, Any]], event_id: str, limit: int | None) -> list[dict[str, Any]]:
    ranked = sorted(
        rows,
        key=lambda r: hashlib.sha256(f"{event_id}|{r.get('tweet_id')}|{r.get('created_at')}".encode("utf-8")).hexdigest(),
    )
    return ranked if limit is None else ranked[:limit]


def review_risk(event_id: str) -> tuple[str, str, str]:
    return REVIEW_RISKS.get(event_id, ("normal", "", "manual_review"))


def coverage_status(storyline_id: str, event_level: str, stats: dict[str, Any]) -> str:
    support_n = int(stats["support_union_records"])
    if storyline_id == "SL24_EU_AI_ACT" and event_level == "atomic_event":
        if support_n >= 50:
            return "sparse_but_usable"
        if support_n >= 15:
            return "insufficient_for_atomic"
        return "insufficient_for_atomic"
    if support_n >= 150:
        return "well_covered"
    if support_n >= 80:
        return "moderately_covered"
    if support_n >= 20:
        return "sparse_but_usable"
    return "insufficient"


def round_b_sample_limit(status: str) -> int | None:
    if status == "well_covered":
        return 30
    if status == "moderately_covered":
        return 20
    return None


def build_round_a_rows(coverage_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in coverage_rows:
        rows.append({
            "event_id": row["event_id"],
            "event_level": row["event_level"],
            "storyline_id": row["storyline_id"],
            "episode_id": row.get("episode_id", ""),
            "atomic_event_id": row.get("atomic_event_id", ""),
            "episode_title": row.get("episode_title", ""),
            "canonical_summary": row.get("canonical_summary", ""),
            "candidate_coverage_status": row["candidate_coverage_status"],
            "heuristic_support_records": row["heuristic_support_records"],
            "semantic_review_priority": row["semantic_review_priority"],
            "known_boundary_risk": row["known_boundary_risk"],
            "suggested_review_action": row["suggested_review_action"],
            "has_authoritative_event": "",
            "has_unique_time_or_stage": "",
            "single_fact_proposition": "",
            "belongs_to_parent_episode": "",
            "authoritative_source": "",
            "canonical_event_date": "",
            "round_a_decision": "",
            "round_a_decision_options": "|".join(ROUND_A_DECISIONS),
            "review_reason": "",
        })
    return rows


def build_round_b_rows(rows: list[dict[str, Any]], coverage_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for candidate in coverage_rows:
        query_ids = json.loads(candidate.get("source_query_ids") or "[]") if isinstance(candidate.get("source_query_ids"), str) else candidate.get("source_query_ids", [])
        keywords = json.loads(candidate.get("keywords_for_coverage_audit") or "[]") if isinstance(candidate.get("keywords_for_coverage_audit"), str) else candidate.get("keywords_for_coverage_audit", [])
        if candidate["event_level"] == "episode":
            keywords = [candidate.get("episode_title", "")]
        support = support_rows_for_candidate(rows, candidate["storyline_id"], query_ids, keywords)
        sampled = stable_sample(support, candidate["event_id"], round_b_sample_limit(candidate["candidate_coverage_status"]))
        for item in sampled:
            out.append({
                "event_id": candidate["event_id"],
                "event_level": candidate["event_level"],
                "storyline_id": candidate["storyline_id"],
                "episode_id": candidate.get("episode_id", ""),
                "atomic_event_id": candidate.get("atomic_event_id", ""),
                "candidate_coverage_status": candidate["candidate_coverage_status"],
                "semantic_review_priority": candidate["semantic_review_priority"],
                "tweet_id": item["tweet_id"],
                "text_clean": item["text_clean"],
                "created_at": item["created_at"],
                "media_present": item["media_present"],
                "primary_query_id": item["primary_query_id"],
                "source_query_ids": item["source_query_ids"],
                "heuristic_support_reason": item["heuristic_support_reason"],
                "exact_text_duplicate_group_id": item["exact_text_duplicate_group_id"],
                "manual_support_label": "",
                "manual_support_label_options": "|".join(ROUND_B_LABELS),
                "reviewer_notes": "",
            })
    return out


def build_round_c_rows(episode_rows: list[dict[str, Any]], atomic_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    atoms_by_episode: dict[str, list[dict[str, Any]]] = {}
    atoms_by_story: dict[str, list[dict[str, Any]]] = {}
    episodes_by_story: dict[str, list[dict[str, Any]]] = {}
    for atom in atomic_rows:
        atoms_by_episode.setdefault(atom["episode_id"], []).append(atom)
        atoms_by_story.setdefault(atom["storyline_id"], []).append(atom)
    for ep in episode_rows:
        episodes_by_story.setdefault(ep["storyline_id"], []).append(ep)

    for episode_id, atoms in atoms_by_episode.items():
        for i, a in enumerate(atoms):
            for b in atoms[i + 1:]:
                out.append({
                    "event_id_a": a["atomic_event_id"],
                    "event_id_b": b["atomic_event_id"],
                    "relation_type": "same_episode_different_atomic",
                    "conflict_focus": "Can annotators distinguish atomic boundaries inside the same episode?",
                    "manual_pair_decision": "",
                    "reviewer_notes": "",
                })
    for story_id, episodes in episodes_by_story.items():
        for i, a in enumerate(episodes):
            for b in episodes[i + 1:]:
                out.append({
                    "event_id_a": a["episode_id"],
                    "event_id_b": b["episode_id"],
                    "relation_type": "same_storyline_different_episode",
                    "conflict_focus": "Can annotators route similar discourse to the right episode?",
                    "manual_pair_decision": "",
                    "reviewer_notes": "",
                })
    for atom in atomic_rows:
        out.append({
            "event_id_a": atom["atomic_event_id"],
            "event_id_b": atom["episode_id"],
            "relation_type": "atomic_vs_whole_episode_discussion",
            "conflict_focus": "Does mention of an atomic fact make it the main anchor or only episode background?",
            "manual_pair_decision": "",
            "reviewer_notes": "",
        })
    cross_templates = [
        ("SL23_STARSHIP_FLIGHT_TESTS", "SL24_CROWDSTRIKE_OUTAGE", "system/flight failure and operational disruption language"),
        ("SL23_VISION_PRO_ROLLOUT", "SL24_EU_AI_ACT", "technology-policy discourse around AI and product launches"),
        ("SL23_STARSHIP_FLIGHT_TESTS", "SL24_EU_AI_ACT", "confirmed prior placement-error boundary check"),
    ]
    for a, b, focus in cross_templates:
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STANDARDIZATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(CANONICAL_JSONL)
    episode_by_id = {e["episode_id"]: e for e in EPISODES}

    storyline_rows = []
    for story in STORYLINES:
        count = sum(1 for r in rows if r["primary_storyline_id"] == story["storyline_id"])
        storyline_rows.append({**story, "canonical_record_count": count})

    episode_rows = []
    coverage_rows = []
    for ep in EPISODES:
        stats = support_stats(rows, ep["storyline_id"], ep["source_query_ids"], [ep["episode_title"]])
        status = coverage_status(ep["storyline_id"], "episode", stats)
        priority, risk_note, suggested_action = review_risk(ep["episode_id"])
        out = {
            **ep,
            "event_level": "episode",
            "candidate_coverage_status": status,
            "semantic_review_priority": priority,
            "known_boundary_risk": risk_note,
            "suggested_review_action": suggested_action,
            **stats,
        }
        episode_rows.append(out)
        coverage_rows.append({"event_id": ep["episode_id"], **out})

    atomic_rows = []
    for atomic_id, episode_id, event_type, summary, keywords, query_ids in ATOMIC_EVENTS:
        ep = episode_by_id[episode_id]
        stats = support_stats(rows, ep["storyline_id"], query_ids, keywords)
        status = coverage_status(ep["storyline_id"], "atomic_event", stats)
        priority, risk_note, suggested_action = review_risk(atomic_id)
        out = {
            "atomic_event_id": atomic_id,
            "episode_id": episode_id,
            "storyline_id": ep["storyline_id"],
            "event_type": event_type,
            "canonical_summary": summary,
            "keywords_for_coverage_audit": keywords,
            "source_query_ids": query_ids,
            "event_level": "atomic_event",
            "candidate_coverage_status": status,
            "semantic_review_priority": priority,
            "known_boundary_risk": risk_note,
            "suggested_review_action": suggested_action,
            **stats,
        }
        atomic_rows.append(out)
        coverage_rows.append({"event_id": atomic_id, **out})

    write_csv(storyline_rows, OUTPUT_DIR / "storylines.csv", fields=[
        "storyline_id", "storyline_name", "description", "density_type", "event_card_decision", "canonical_record_count"
    ])
    write_csv(episode_rows, OUTPUT_DIR / "episodes.csv")
    write_csv(atomic_rows, OUTPUT_DIR / "atomic_events.csv")
    write_csv(coverage_rows, OUTPUT_DIR / "event_card_coverage_matrix.csv")
    round_a_rows = build_round_a_rows(coverage_rows)
    round_b_rows = build_round_b_rows(rows, coverage_rows)
    round_c_rows = build_round_c_rows(episode_rows, atomic_rows)
    write_csv(round_a_rows, OUTPUT_DIR / "semantic_validation_round_A.csv")
    write_csv(round_b_rows, OUTPUT_DIR / "social_coverage_review_round_B.csv")
    write_csv(round_c_rows, OUTPUT_DIR / "boundary_conflict_round_C.csv")

    status_counts = Counter(r["candidate_coverage_status"] for r in coverage_rows)
    atomic_status_counts = Counter(r["candidate_coverage_status"] for r in atomic_rows)
    episode_status_counts = Counter(r["candidate_coverage_status"] for r in episode_rows)

    boundary_lines = [
        "# Event Card Boundary Notes",
        "",
        "## Scope",
        "",
        "- This draft uses `dedup_mentions_placement_corrected.jsonl` as the only canonical input.",
        "- It does not assign Storyline, Episode, or Atomic labels to individual posts.",
        "- Raw provenance remains available through `source_storyline_ids`, `source_query_ids`, and `source_paths`.",
        "",
        "## Starship",
        "",
        "- The current expansion version includes IFT1, IFT2, and IFT3 only.",
        "- IFT4 is excluded because Q33-04A/B were confirmed to contain EU AI Act placement errors.",
        "- Do not create IFT4 Event Cards unless a separate targeted IFT4 collection is added later.",
        "",
        "## Vision Pro",
        "",
        "- The current canonical collection contains Q32-01 to Q32-03 only.",
        "- Q32-04 global rollout folders are absent from the raw tree, so global rollout is omitted from this draft.",
        "- Do not create a global rollout Episode unless raw coverage is added and versioned later.",
        "",
        "## EU AI Act",
        "",
        "- EU AI Act is treated as a naturally sparse storyline, not as a failed crawl.",
        "- Coverage audit should adapt granularity to observed evidence.",
        "- Sparse phases may remain Episode-level, have Atomic candidates removed, or be kept only for qualitative sparse-event analysis.",
        "- No `targeted_recrawl_needed` status is used for EU AI Act in this version.",
        "",
        "## CrowdStrike",
        "",
        "- The airline disruption query is overrepresented but preserved.",
        "- Sampling should later use query, episode, and near-duplicate cluster caps.",
        "",
        "## Manual Review",
        "",
        "- `manual_relevant_estimate` is intentionally set to `pending_manual_review`; current counts are query and keyword support statistics, not human labels.",
        "- `candidate_coverage_status` is a heuristic priority signal for manual review, not a final Event Card coverage conclusion.",
        "- Final freezing should rely on `manual_confirmed_support_records`, `manual_precision_estimate`, authoritative sources, and `final_boundary_decision`.",
        "- `canonical_event_date` must come from authoritative sources; `observation_window_start/end` only describe social-media observation windows.",
    ]
    (OUTPUT_DIR / "event_card_boundary_notes.md").write_text("\n".join(boundary_lines), encoding="utf-8")

    review_protocol_lines = [
        "# Event Card Semantic Validation Protocol",
        "",
        "## Status",
        "",
        "This package is for pre-freeze semantic validation. It must not be treated as frozen Event Cards or post labels.",
        "",
        "## Round A: Event Existence And Boundary",
        "",
        "File: `semantic_validation_round_A.csv`",
        "",
        "For every Episode and Atomic candidate, verify:",
        "",
        "- whether an authoritative real-world event exists;",
        "- whether the event has a unique date or stage;",
        "- whether it can be written as a single factual proposition;",
        "- whether it belongs to the proposed parent Episode.",
        "",
        "Allowed `round_a_decision` values:",
        "",
        "`keep`, `split`, `merge`, `demote_to_episode`, `remove`",
        "",
        "## Round B: Social-media Coverage",
        "",
        "File: `social_coverage_review_round_B.csv`",
        "",
        "Label each sampled post with one of:",
        "",
        "`exact_atomic_support`, `episode_only_support`, `background_mention`, `out_of_scope`, `noise`",
        "",
        "The sampling rule is deterministic: 30 records for high-coverage candidates, 20 for medium-coverage candidates, and all available records for sparse or insufficient candidates.",
        "",
        "## Round C: Boundary Conflict",
        "",
        "File: `boundary_conflict_round_C.csv`",
        "",
        "Use this file to test same-Episode different-Atomic, same-Storyline different-Episode, cross-Storyline, and Atomic-vs-whole-Episode boundary conflicts.",
        "",
        "## Important",
        "",
        "- `heuristic_support_records` is only query/keyword support.",
        "- `manual_confirmed_support_records` must be filled only after human review.",
        "- `canonical_event_date` must come from authoritative sources.",
        "- `observation_window_start/end` is only the social-media observation window.",
        "- Event Cards can be frozen only after Round A, Round B, and source verification are complete.",
    ]
    (OUTPUT_DIR / "semantic_validation_protocol.md").write_text("\n".join(review_protocol_lines), encoding="utf-8")

    report_lines = [
        "# Expansion Event Card Coverage Audit",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        "- Status: draft coverage audit, not frozen Event Cards",
        f"- Canonical input: `{rel(CANONICAL_JSONL)}`",
        f"- Canonical input SHA-256: `{sha256_file(CANONICAL_JSONL)}`",
        f"- Placement override SHA-256: `{sha256_file(OVERRIDE_CSV)}`",
        "",
        "## Canonical Storyline Counts",
        "",
        "| Storyline | Canonical records | Density type | Decision |",
        "| --- | ---: | --- | --- |",
    ]
    for story in storyline_rows:
        report_lines.append(f"| {story['storyline_id']} | {story['canonical_record_count']} | {story['density_type']} | {story['event_card_decision']} |")
    report_lines.extend(
        [
            "",
            "## Draft Event Structure",
            "",
            f"- Storylines: {len(storyline_rows)}",
            f"- Episodes: {len(episode_rows)}",
            f"- Atomic candidates: {len(atomic_rows)}",
            "- Starship IFT4: excluded in this version",
            "- Vision Pro global rollout: omitted because Q32-04 raw folders are absent",
            "",
            "## Coverage Status Counts",
            "",
            "| Scope | well_covered | moderately_covered | sparse_but_usable | insufficient | insufficient_for_atomic |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Episodes | {episode_status_counts['well_covered']} | {episode_status_counts['moderately_covered']} | {episode_status_counts['sparse_but_usable']} | {episode_status_counts['insufficient']} | {episode_status_counts['insufficient_for_atomic']} |",
            f"| Atomic candidates | {atomic_status_counts['well_covered']} | {atomic_status_counts['moderately_covered']} | {atomic_status_counts['sparse_but_usable']} | {atomic_status_counts['insufficient']} | {atomic_status_counts['insufficient_for_atomic']} |",
            f"| All candidates | {status_counts['well_covered']} | {status_counts['moderately_covered']} | {status_counts['sparse_but_usable']} | {status_counts['insufficient']} | {status_counts['insufficient_for_atomic']} |",
            "",
            "## EU AI Act Policy",
            "",
            "EU AI Act is treated as a naturally sparse storyline. Sparse coverage is a dataset feature, not a pending recrawl issue.",
            "",
            "## Highest-priority Semantic Validation Items",
            "",
            "1. `EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION`: verify whether records are true pre-orders, developer preparation, or prelaunch expectations.",
            "2. `AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES`: split into concrete atomic events or remove from Atomic layer.",
            "3. `AE34_04_ENTRY_INTO_FORCE` and `AE34_05_OBLIGATIONS_TIMELINE`: likely Episode-level only unless specific authoritative actions are verified.",
            "4. `AE31_04_PUBLIC_SERVICE_FAILURES` and `AE31_05_WORKAROUND_GUIDANCE_ISSUED`: distinguish single verifiable event from consequence/guidance aggregates.",
            "",
            "## Next Manual Actions",
            "",
            "1. Complete `semantic_validation_round_A.csv` for every Episode and Atomic candidate.",
            "2. Complete `social_coverage_review_round_B.csv` for sampled social-media support.",
            "3. Use `boundary_conflict_round_C.csv` to test same-Episode, same-Storyline, cross-Storyline, and Atomic-vs-Episode boundary conflicts.",
            "4. Freeze Event Cards only after authoritative source verification is added.",
        ]
    )
    (OUTPUT_DIR / "coverage_audit_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "version": "expansion_canonical_dataset_v1.0",
        "status": "canonical_input_frozen_for_event_card_coverage_audit",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": "E:/blue_bird/download_data/<dataset_root_with_chinese_name>",
        "canonical_input": rel(CANONICAL_JSONL),
        "canonical_input_sha256": sha256_file(CANONICAL_JSONL),
        "source_placement_overrides": rel(OVERRIDE_CSV),
        "source_placement_overrides_sha256": sha256_file(OVERRIDE_CSV),
        "record_count": len(rows),
        "canonical_storyline_counts": {r["storyline_id"]: r["canonical_record_count"] for r in storyline_rows},
        "placement_correction": {
            "override_count": 124,
            "starship_before": 808,
            "starship_after": 684,
            "eu_ai_act_before": 252,
            "eu_ai_act_after": 376,
            "raw_modified": False,
        },
        "scope_decisions": {
            "starship_ift4": "excluded_current_version",
            "vision_pro_global_rollout": "omitted_no_q32_04_raw_folders",
            "eu_ai_act": "naturally_sparse_storyline_no_recrawl_status",
            "hard_pool_overlap": "preserved_as_source_attribute",
        },
        "draft_event_card_outputs": {
            "storylines": rel(OUTPUT_DIR / "storylines.csv"),
            "episodes": rel(OUTPUT_DIR / "episodes.csv"),
            "atomic_events": rel(OUTPUT_DIR / "atomic_events.csv"),
            "coverage_matrix": rel(OUTPUT_DIR / "event_card_coverage_matrix.csv"),
            "boundary_notes": rel(OUTPUT_DIR / "event_card_boundary_notes.md"),
            "coverage_report": rel(OUTPUT_DIR / "coverage_audit_report.md"),
            "semantic_validation_protocol": rel(OUTPUT_DIR / "semantic_validation_protocol.md"),
            "semantic_validation_round_A": rel(OUTPUT_DIR / "semantic_validation_round_A.csv"),
            "social_coverage_review_round_B": rel(OUTPUT_DIR / "social_coverage_review_round_B.csv"),
            "boundary_conflict_round_C": rel(OUTPUT_DIR / "boundary_conflict_round_C.csv"),
        },
    }
    CANONICAL_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "canonical_records": len(rows),
        "storylines": len(storyline_rows),
        "episodes": len(episode_rows),
        "atomic_candidates": len(atomic_rows),
        "round_A_candidates": len(round_a_rows),
        "round_B_review_rows": len(round_b_rows),
        "round_C_conflict_rows": len(round_c_rows),
        "status_counts": dict(status_counts),
        "outputs": {
            "output_dir": str(OUTPUT_DIR),
            "canonical_manifest": str(CANONICAL_MANIFEST),
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
