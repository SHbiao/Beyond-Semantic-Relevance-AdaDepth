from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
AUDIT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
ROUND_A_INPUT = AUDIT_DIR / "semantic_validation_round_A.csv"
ROUND_A_COMPLETED = AUDIT_DIR / "semantic_validation_round_A_completed.csv"
SOURCE_TABLE = AUDIT_DIR / "authoritative_sources_round_A.csv"
ROUND_A_REPORT = AUDIT_DIR / "round_A_authoritative_review_report.md"
ROUND_A_MANIFEST = AUDIT_DIR / "round_A_authoritative_review_manifest.json"
DEFERRED_NOTE = AUDIT_DIR / "round_BC_deferred_until_v2.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


SOURCES: dict[str, dict[str, str]] = {
    "SRC31_CROWDSTRIKE_TECHNICAL_DETAILS": {
        "source_type": "official",
        "publisher": "CrowdStrike",
        "title": "Technical Details on Today's Outage",
        "published_at": "2024-07-20",
        "url": "https://www.crowdstrike.com/en-us/blog/falcon-update-for-windows-hosts-technical-details/",
    },
    "SRC31_CROWDSTRIKE_PIR": {
        "source_type": "official",
        "publisher": "CrowdStrike",
        "title": "Preliminary Post Incident Review: Content Configuration Update Impacting the Falcon Sensor and the Windows Operating System",
        "published_at": "2024-07-24",
        "url": "https://www.crowdstrike.com/en-us/blog/falcon-content-update-preliminary-post-incident-report/",
    },
    "SRC31_CROWDSTRIKE_RCA": {
        "source_type": "official",
        "publisher": "CrowdStrike",
        "title": "Channel File 291 Incident Root Cause Analysis",
        "published_at": "2024-08-06",
        "url": "https://www.crowdstrike.com/wp-content/uploads/2024/08/Channel-File-291-Incident-Root-Cause-Analysis-08.06.2024.pdf",
    },
    "SRC31_MICROSOFT_RECOVERY": {
        "source_type": "official",
        "publisher": "Microsoft",
        "title": "KB5042421: CrowdStrike issue impacting Windows endpoints",
        "published_at": "2024-07-19",
        "url": "https://support.microsoft.com/en-us/topic/kb5042421-crowdstrike-issue-impacting-windows-endpoints-causing-an-0x50-or-0x7e-error-message-on-a-blue-screen-506ca390-3139-4d7f-ae17-9309e021f854",
    },
    "SRC31_AP_OUTAGE_IMPACTS": {
        "source_type": "mainstream_media",
        "publisher": "Associated Press",
        "title": "Global outage causes flight, banking and media disruption",
        "published_at": "2024-07-19",
        "url": "https://apnews.com/live/internet-global-outage-crowdstrike-microsoft-downtime",
    },
    "SRC32_APPLE_INTRODUCES_VISION_PRO": {
        "source_type": "official",
        "publisher": "Apple Newsroom",
        "title": "Introducing Apple Vision Pro: Apple's first spatial computer",
        "published_at": "2023-06-05",
        "url": "https://www.apple.com/newsroom/2023/06/introducing-apple-vision-pro/",
    },
    "SRC32_APPLE_DEV_TOOLS": {
        "source_type": "official",
        "publisher": "Apple Developer",
        "title": "Developer tools to create spatial experiences for Apple Vision Pro now available",
        "published_at": "2023-06-21",
        "url": "https://developer.apple.com/news/?id=9ecuj9bg",
    },
    "SRC32_APPLE_US_AVAILABILITY": {
        "source_type": "official",
        "publisher": "Apple Newsroom",
        "title": "Apple Vision Pro available in the U.S. on February 2",
        "published_at": "2024-01-08",
        "url": "https://www.apple.com/newsroom/2024/01/apple-vision-pro-available-in-the-us-on-february-2/",
    },
    "SRC33_SPACEX_IFT1": {
        "source_type": "official",
        "publisher": "SpaceX",
        "title": "Starship Flight Test",
        "published_at": "2023-04-20",
        "url": "https://www.spacex.com/launches/mission/?missionId=starship-flight-test",
    },
    "SRC33_SPACEX_IFT2": {
        "source_type": "official",
        "publisher": "SpaceX",
        "title": "Starship's Second Flight Test",
        "published_at": "2023-11-18",
        "url": "https://www.spacex.com/launches/mission/?missionId=starship-flight-2",
    },
    "SRC33_SPACEX_IFT3": {
        "source_type": "official",
        "publisher": "SpaceX",
        "title": "Starship's Third Flight Test",
        "published_at": "2024-03-14",
        "url": "https://www.spacex.com/launches/mission/?missionId=starship-flight-3",
    },
    "SRC34_EP_POLITICAL_DEAL": {
        "source_type": "official",
        "publisher": "European Parliament",
        "title": "Artificial Intelligence Act: deal on comprehensive rules for trustworthy AI",
        "published_at": "2023-12-09",
        "url": "https://www.europarl.europa.eu/news/en/press-room/20231206IPR15699/artificial-intelligence-act-deal-on-comprehensive-rules-for-trustworthy-ai",
    },
    "SRC34_EP_PARLIAMENT_ADOPTION": {
        "source_type": "official",
        "publisher": "European Parliament",
        "title": "Artificial Intelligence Act: MEPs adopt landmark law",
        "published_at": "2024-03-13",
        "url": "https://www.europarl.europa.eu/news/en/press-room/20240308IPR19015/artificial-intelligence-act-meps-adopt-landmark-law",
    },
    "SRC34_COUNCIL_FINAL_ADOPTION": {
        "source_type": "official",
        "publisher": "Council of the European Union",
        "title": "Artificial intelligence (AI) act: Council gives final green light",
        "published_at": "2024-05-21",
        "url": "https://www.consilium.europa.eu/en/press/press-releases/2024/05/21/artificial-intelligence-ai-act-council-gives-final-green-light-to-the-first-worldwide-rules-on-ai/",
    },
    "SRC34_COMMISSION_ENTRY_INTO_FORCE": {
        "source_type": "official",
        "publisher": "European Commission",
        "title": "AI Act enters into force",
        "published_at": "2024-08-01",
        "url": "https://commission.europa.eu/news/ai-act-enters-force-2024-08-01_en",
    },
}


DECISIONS: dict[str, dict[str, Any]] = {
    "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE": {
        "sources": ["SRC31_CROWDSTRIKE_TECHNICAL_DETAILS", "SRC31_CROWDSTRIKE_PIR"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Coherent episode covering the defective Falcon content update and immediate Windows host failures.",
    },
    "EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION": {
        "sources": ["SRC31_AP_OUTAGE_IMPACTS"],
        "date": "2024-07-19 / 2024-07-23",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Coherent impact episode centered on airline and travel disruption caused by the outage.",
    },
    "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS": {
        "sources": ["SRC31_AP_OUTAGE_IMPACTS"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Keep as an Episode-level consequence stage; public-service effects are too varied for one Atomic event.",
    },
    "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX": {
        "sources": ["SRC31_MICROSOFT_RECOVERY", "SRC31_CROWDSTRIKE_PIR", "SRC31_CROWDSTRIKE_RCA"],
        "date": "2024-07-19 / 2024-08-06",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Coherent recovery and explanation phase from remediation guidance through PIR/RCA publication.",
    },
    "EP32_01_VISION_PRO_ANNOUNCEMENT": {
        "sources": ["SRC32_APPLE_INTRODUCES_VISION_PRO"],
        "date": "2023-06-05",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official announcement episode with clear date and scope.",
    },
    "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION": {
        "sources": ["SRC32_APPLE_DEV_TOOLS"],
        "date": "2023-06-21 / 2023-07-24",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Q32-02 samples are developer tools, visionOS SDK, simulator, and developer-kit discussion rather than 2024 retail pre-orders; keep renamed Episode boundary.",
    },
    "EP32_03_VISION_PRO_US_LAUNCH": {
        "sources": ["SRC32_APPLE_US_AVAILABILITY"],
        "date": "2024-02-02",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official US retail launch episode.",
    },
    "EP33_01_STARSHIP_IFT1": {
        "sources": ["SRC33_SPACEX_IFT1"],
        "date": "2023-04-20",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official first integrated flight test episode.",
    },
    "EP33_02_STARSHIP_IFT2": {
        "sources": ["SRC33_SPACEX_IFT2"],
        "date": "2023-11-18",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official second integrated flight test episode.",
    },
    "EP33_03_STARSHIP_IFT3": {
        "sources": ["SRC33_SPACEX_IFT3"],
        "date": "2024-03-14",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official third integrated flight test episode.",
    },
    "EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT": {
        "sources": ["SRC34_EP_POLITICAL_DEAL"],
        "date": "2023-12-08 / 2023-12-09",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Officially verifiable political agreement phase after trilogue negotiations.",
    },
    "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL": {
        "sources": ["SRC34_EP_PARLIAMENT_ADOPTION"],
        "date": "2024-03-13",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official Parliament approval phase.",
    },
    "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION": {
        "sources": ["SRC34_COUNCIL_FINAL_ADOPTION"],
        "date": "2024-05-21",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Official Council final adoption phase.",
    },
    "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE": {
        "sources": ["SRC34_COMMISSION_ENTRY_INTO_FORCE"],
        "date": "2024-08-01",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Keep Episode for entry into force and implementation discussion; Atomic layer may be absent in this sparse Storyline.",
    },
    "AE31_01_FALCON_UPDATE_RELEASED": {
        "sources": ["SRC31_CROWDSTRIKE_TECHNICAL_DETAILS", "SRC31_CROWDSTRIKE_PIR"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable action: defective Falcon content update was deployed.",
    },
    "AE31_02_WINDOWS_HOSTS_BSOD_LOOP": {
        "sources": ["SRC31_MICROSOFT_RECOVERY", "SRC31_CROWDSTRIKE_TECHNICAL_DETAILS"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable outcome: affected Windows endpoints blue-screened or rebooted.",
    },
    "AE31_03_AIRLINE_DELAYS_CANCELLATIONS": {
        "sources": ["SRC31_AP_OUTAGE_IMPACTS"],
        "date": "2024-07-19 / 2024-07-23",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Keep as a coarse but bounded impact event because airline cancellations and delays are a distinct visible consequence.",
    },
    "AE31_04_PUBLIC_SERVICE_FAILURES": {
        "sources": ["SRC31_AP_OUTAGE_IMPACTS"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "demote_to_episode",
        "reason": "Hospitals, emergency services, banking, and public services are parallel consequences rather than one atomic action.",
    },
    "AE31_05_WORKAROUND_GUIDANCE_ISSUED": {
        "sources": ["SRC31_MICROSOFT_RECOVERY", "SRC31_CROWDSTRIKE_TECHNICAL_DETAILS"],
        "date": "2024-07-19",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "split",
        "reason": "Current candidate conflates Microsoft recovery guidance and CrowdStrike technical/remediation guidance; split by issuing actor and concrete action.",
    },
    "AE31_06_CHANNEL_FILE_291_IDENTIFIED": {
        "sources": ["SRC31_CROWDSTRIKE_PIR", "SRC31_CROWDSTRIKE_RCA"],
        "date": "2024-07-24 / 2024-08-06",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable root-cause detail identified in official incident review materials.",
    },
    "AE31_07_ROOT_CAUSE_PUBLISHED": {
        "sources": ["SRC31_CROWDSTRIKE_RCA"],
        "date": "2024-08-06",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable publication event: official RCA released.",
    },
    "AE32_01_PRICE_AND_VISIONOS_ANNOUNCED": {
        "sources": ["SRC32_APPLE_INTRODUCES_VISION_PRO"],
        "date": "2023-06-05",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "split",
        "reason": "Price announcement and visionOS introduction are independently mentionable facts and should not be one Atomic event.",
    },
    "AE32_02_EARLY_AVAILABILITY_DISCUSSION": {
        "sources": ["SRC32_APPLE_DEV_TOOLS"],
        "date": "2023-06-21",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "split",
        "reason": "Current summary describes discussion rather than a factual event; split/rewrite to concrete developer-tools availability and developer-kit/lab access if supported.",
    },
    "AE32_03_FIRST_DAY_US_LAUNCH": {
        "sources": ["SRC32_APPLE_US_AVAILABILITY"],
        "date": "2024-02-02",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable US launch event.",
    },
    "AE33_01_IFT1_LIFTOFF": {
        "sources": ["SRC33_SPACEX_IFT1"],
        "date": "2023-04-20",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable launch action in IFT1.",
    },
    "AE33_02_IFT1_VEHICLE_LOSS": {
        "sources": ["SRC33_SPACEX_IFT1"],
        "date": "2023-04-20",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable end-state for IFT1: vehicle loss/flight termination.",
    },
    "AE33_03_IFT2_HOT_STAGING": {
        "sources": ["SRC33_SPACEX_IFT2"],
        "date": "2023-11-18",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable flight milestone in IFT2.",
    },
    "AE33_04_IFT2_VEHICLE_LOSSES": {
        "sources": ["SRC33_SPACEX_IFT2"],
        "date": "2023-11-18",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "split",
        "reason": "Booster loss and ship loss are distinct events and may be separately mentioned.",
    },
    "AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES": {
        "sources": ["SRC33_SPACEX_IFT3"],
        "date": "2024-03-14",
        "unique": "true",
        "single": "false",
        "parent": "true",
        "decision": "split",
        "reason": "Major milestones aggregates multiple events such as payload-door operation, propellant transfer, and flight duration; split into concrete atomic milestones.",
    },
    "AE33_06_IFT3_REENTRY_LOSS": {
        "sources": ["SRC33_SPACEX_IFT3"],
        "date": "2024-03-14",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single verifiable late-flight/re-entry loss event.",
    },
    "AE34_01_TRILOGUE_POLITICAL_DEAL": {
        "sources": ["SRC34_EP_POLITICAL_DEAL"],
        "date": "2023-12-08 / 2023-12-09",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single official political agreement event.",
    },
    "AE34_02_PARLIAMENT_APPROVAL_VOTE": {
        "sources": ["SRC34_EP_PARLIAMENT_ADOPTION"],
        "date": "2024-03-13",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single official Parliament approval/adoption event.",
    },
    "AE34_03_COUNCIL_FINAL_ADOPTION": {
        "sources": ["SRC34_COUNCIL_FINAL_ADOPTION"],
        "date": "2024-05-21",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "keep",
        "reason": "Single official Council final adoption event.",
    },
    "AE34_04_ENTRY_INTO_FORCE": {
        "sources": ["SRC34_COMMISSION_ENTRY_INTO_FORCE"],
        "date": "2024-08-01",
        "unique": "true",
        "single": "true",
        "parent": "true",
        "decision": "demote_to_episode",
        "reason": "The event is real and date-specific, but current sparse social data is better represented by the EP34_04 implementation Episode rather than a separate Atomic target.",
    },
    "AE34_05_OBLIGATIONS_TIMELINE": {
        "sources": ["SRC34_COMMISSION_ENTRY_INTO_FORCE"],
        "date": "2024-08-01 / phased implementation",
        "unique": "false",
        "single": "false",
        "parent": "true",
        "decision": "demote_to_episode",
        "reason": "Obligations timeline is sustained policy discussion, not a single occurrence event.",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0].keys()) if rows else ["id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {}
            for field in fields:
                value = row.get(field)
                out[field] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
            writer.writerow(out)


def source_string(source_ids: list[str]) -> str:
    parts = []
    for source_id in source_ids:
        source = SOURCES[source_id]
        parts.append(f"{source_id}: {source['publisher']} - {source['title']} - {source['url']}")
    return " | ".join(parts)


def main() -> None:
    rows = read_csv(ROUND_A_INPUT)
    if len(rows) != 35:
        raise RuntimeError(f"Expected 35 Round A candidates, found {len(rows)}")

    completed = []
    missing = []
    for row in rows:
        event_id = row["event_id"]
        decision = DECISIONS.get(event_id)
        if not decision:
            missing.append(event_id)
            continue
        row = row.copy()
        row["authoritative_source"] = source_string(decision["sources"])
        row["canonical_event_date"] = decision["date"]
        row["has_authoritative_event"] = "true"
        row["has_unique_time_or_stage"] = decision["unique"]
        row["single_fact_proposition"] = decision["single"]
        row["belongs_to_parent_episode"] = decision["parent"]
        row["round_a_decision"] = decision["decision"]
        row["review_reason"] = decision["reason"]
        completed.append(row)

    if missing:
        raise RuntimeError(f"Missing decisions for: {missing}")

    invalid_bool = []
    for row in completed:
        for field in ["has_authoritative_event", "has_unique_time_or_stage", "single_fact_proposition", "belongs_to_parent_episode"]:
            if row[field] not in {"true", "false"}:
                invalid_bool.append((row["event_id"], field, row[field]))
    if invalid_bool:
        raise RuntimeError(f"Invalid boolean fields: {invalid_bool[:5]}")

    source_rows = []
    for source_id, source in SOURCES.items():
        source_rows.append({
            "source_id": source_id,
            **source,
            "accessed_at": datetime.now(timezone.utc).date().isoformat(),
        })

    write_csv(completed, ROUND_A_COMPLETED, fields=list(completed[0].keys()))
    write_csv(source_rows, SOURCE_TABLE, fields=["source_id", "source_type", "publisher", "title", "published_at", "url", "accessed_at"])

    decision_counts = Counter(row["round_a_decision"] for row in completed)
    event_level_counts = Counter(row["event_level"] for row in completed)
    high_priority_rows = [row for row in completed if row["semantic_review_priority"] in {"highest", "high"}]
    non_keep_atomic = [row for row in completed if row["event_level"] == "atomic_event" and row["round_a_decision"] != "keep"]

    report_lines = [
        "# Round A Authoritative Review Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Input: `{ROUND_A_INPUT.name}`",
        f"- Input SHA-256: `{sha256_file(ROUND_A_INPUT)}`",
        f"- Completed output: `{ROUND_A_COMPLETED.name}`",
        f"- Completed SHA-256: `{sha256_file(ROUND_A_COMPLETED)}`",
        f"- Source table: `{SOURCE_TABLE.name}`",
        f"- Source table SHA-256: `{sha256_file(SOURCE_TABLE)}`",
        "",
        "## Scope",
        "",
        "- Round A verifies event existence, factual boundary, parent relation, and authoritative source support.",
        "- Round A does not judge social-media coverage and does not create Gold post labels.",
        "- Round B and Round C remain deferred until Event Card v2 draft is generated from these decisions.",
        "",
        "## Completion Checks",
        "",
        f"- Candidates reviewed: {len(completed)} / 35",
        f"- Episode candidates: {event_level_counts['episode']}",
        f"- Atomic candidates: {event_level_counts['atomic_event']}",
        f"- Missing authoritative_source: {sum(1 for row in completed if not row['authoritative_source'])}",
        f"- Missing canonical_event_date: {sum(1 for row in completed if not row['canonical_event_date'])}",
        f"- Missing round_a_decision: {sum(1 for row in completed if not row['round_a_decision'])}",
        f"- Missing review_reason: {sum(1 for row in completed if not row['review_reason'])}",
        "",
        "## Decision Distribution",
        "",
        "| Decision | Count |",
        "| --- | ---: |",
    ]
    for decision in ["keep", "split", "merge", "demote_to_episode", "remove"]:
        report_lines.append(f"| {decision} | {decision_counts[decision]} |")
    report_lines.extend(
        [
            "",
            "## High-priority Outcomes",
            "",
            "| Event ID | Decision | Reason |",
            "| --- | --- | --- |",
        ]
    )
    for row in high_priority_rows:
        report_lines.append(f"| {row['event_id']} | {row['round_a_decision']} | {row['review_reason']} |")
    report_lines.extend(
        [
            "",
            "## Atomic Candidates Requiring v2 Structural Changes",
            "",
            "| Event ID | Decision | Reason |",
            "| --- | --- | --- |",
        ]
    )
    for row in non_keep_atomic:
        report_lines.append(f"| {row['event_id']} | {row['round_a_decision']} | {row['review_reason']} |")
    report_lines.extend(
        [
            "",
            "## Next Step",
            "",
            "Run `apply_event_card_semantic_decisions.py` on `semantic_validation_round_A_completed.csv` to generate v2 draft Event Cards and an event ID change log. Rebuild Round B and Round C only after that.",
        ]
    )
    ROUND_A_REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    DEFERRED_NOTE.write_text(
        "\n".join(
            [
                "# Round B/C Deferred",
                "",
                "Round B and Round C files generated before Round A are design drafts only.",
                "",
                "Do not fill them until `semantic_validation_round_A_completed.csv` has been applied to generate v2 Event Cards.",
                "",
                "The regenerated Round B must use hierarchy-neutral labels:",
                "",
                "`exact_candidate_support`, `parent_level_only_support`, `background_mention`, `out_of_scope`, `noise`",
            ]
        ),
        encoding="utf-8",
    )

    manifest = {
        "version": "round_A_authoritative_review_v1.0",
        "status": "completed_pre_v2_event_card_update",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(ROUND_A_INPUT),
        "input_sha256": sha256_file(ROUND_A_INPUT),
        "completed_output": str(ROUND_A_COMPLETED),
        "completed_output_sha256": sha256_file(ROUND_A_COMPLETED),
        "source_table": str(SOURCE_TABLE),
        "source_table_sha256": sha256_file(SOURCE_TABLE),
        "candidate_count": len(completed),
        "decision_counts": dict(decision_counts),
        "event_level_counts": dict(event_level_counts),
        "deferred": {
            "round_B": "deferred_until_v2_event_cards",
            "round_C": "deferred_until_v2_event_cards",
        },
    }
    ROUND_A_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(
        {
            "completed_candidates": len(completed),
            "decision_counts": dict(decision_counts),
            "non_keep_atomic": len(non_keep_atomic),
            "outputs": [
                str(ROUND_A_COMPLETED),
                str(SOURCE_TABLE),
                str(ROUND_A_REPORT),
                str(ROUND_A_MANIFEST),
                str(DEFERRED_NOTE),
            ],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
