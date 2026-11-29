from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
AUDIT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
ROUND_A_COMPLETED = AUDIT_DIR / "semantic_validation_round_A_completed.csv"
STORYLINES_V1 = AUDIT_DIR / "storylines.csv"
EPISODES_V1 = AUDIT_DIR / "episodes.csv"
ATOMIC_V1 = AUDIT_DIR / "atomic_events.csv"

STORYLINES_V2 = AUDIT_DIR / "storylines_v2_draft.csv"
EPISODES_V2 = AUDIT_DIR / "episodes_v2_draft.csv"
ATOMIC_V2 = AUDIT_DIR / "atomic_events_v2_draft.csv"
CHANGE_LOG = AUDIT_DIR / "event_id_change_log.csv"
APPLY_REPORT = AUDIT_DIR / "event_card_v2_draft_report.md"
APPLY_MANIFEST = AUDIT_DIR / "event_card_v2_draft_manifest.json"


SPLIT_PLAN: dict[str, list[dict[str, str]]] = {
    "AE31_05_WORKAROUND_GUIDANCE_ISSUED": [
        {
            "atomic_event_id": "AE31_05A_CROWDSTRIKE_REMEDIATION_GUIDANCE",
            "event_type": "workaround",
            "canonical_summary": "CrowdStrike published technical remediation guidance for affected Windows hosts.",
            "keywords_for_coverage_audit": '["crowdstrike", "workaround", "remediation", "technical details", "safe mode"]',
        },
        {
            "atomic_event_id": "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE",
            "event_type": "workaround",
            "canonical_summary": "Microsoft published Windows recovery guidance for endpoints affected by the CrowdStrike issue.",
            "keywords_for_coverage_audit": '["microsoft", "recovery", "guidance", "safe mode", "recovery tool", "kb5042421"]',
        },
    ],
    "AE32_01_PRICE_AND_VISIONOS_ANNOUNCED": [
        {
            "atomic_event_id": "AE32_01A_VISION_PRO_PRICE_ANNOUNCED",
            "event_type": "product_announcement",
            "canonical_summary": "Apple announced Vision Pro's US starting price.",
            "keywords_for_coverage_audit": '["$3499", "3,499", "price", "starting at"]',
        },
        {
            "atomic_event_id": "AE32_01B_VISIONOS_INTRODUCED",
            "event_type": "platform_announcement",
            "canonical_summary": "Apple introduced visionOS as the software platform for Vision Pro.",
            "keywords_for_coverage_audit": '["visionos", "operating system", "spatial operating system", "platform"]',
        },
    ],
    "AE32_02_EARLY_AVAILABILITY_DISCUSSION": [
        {
            "atomic_event_id": "AE32_02A_VISIONOS_SDK_AVAILABLE",
            "event_type": "developer_tools",
            "canonical_summary": "Apple made the visionOS SDK and developer tools available.",
            "keywords_for_coverage_audit": '["visionos sdk", "sdk", "developer tools", "simulator", "xcode"]',
        },
        {
            "atomic_event_id": "AE32_02B_DEVELOPER_KIT_AND_LABS_ANNOUNCED",
            "event_type": "developer_access",
            "canonical_summary": "Apple announced developer labs and developer-kit access for Vision Pro app development.",
            "keywords_for_coverage_audit": '["developer kit", "developer labs", "applications", "developer access", "labs"]',
        },
    ],
    "AE33_04_IFT2_VEHICLE_LOSSES": [
        {
            "atomic_event_id": "AE33_04A_IFT2_SUPER_HEAVY_LOSS",
            "event_type": "flight_failure",
            "canonical_summary": "The Super Heavy booster was lost after stage separation during Starship IFT2.",
            "keywords_for_coverage_audit": '["booster", "super heavy", "lost", "exploded", "rapid unscheduled"]',
        },
        {
            "atomic_event_id": "AE33_04B_IFT2_SHIP_LOSS",
            "event_type": "flight_failure",
            "canonical_summary": "The Starship upper stage was lost later in flight during IFT2.",
            "keywords_for_coverage_audit": '["ship", "upper stage", "lost", "flight termination", "engine"]',
        },
    ],
    "AE33_05_IFT3_MAJOR_FLIGHT_MILESTONES": [
        {
            "atomic_event_id": "AE33_05A_IFT3_PAYLOAD_DOOR_DEMO",
            "event_type": "flight_milestone",
            "canonical_summary": "Starship conducted a payload-door demonstration during IFT3.",
            "keywords_for_coverage_audit": '["payload door", "payload bay", "pez door", "door demonstration"]',
        },
        {
            "atomic_event_id": "AE33_05B_IFT3_PROPELLANT_TRANSFER_DEMO",
            "event_type": "flight_milestone",
            "canonical_summary": "Starship conducted an internal propellant-transfer demonstration during IFT3.",
            "keywords_for_coverage_audit": '["propellant transfer", "propellant", "transfer demonstration"]',
        },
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
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def attach_review_fields(row: dict[str, str], review: dict[str, str]) -> dict[str, str]:
    out = row.copy()
    for field in [
        "authoritative_source",
        "canonical_event_date",
        "has_authoritative_event",
        "has_unique_time_or_stage",
        "single_fact_proposition",
        "belongs_to_parent_episode",
        "round_a_decision",
        "review_reason",
    ]:
        out[field] = review.get(field, "")
    return out


def main() -> None:
    reviews = {row["event_id"]: row for row in read_csv(ROUND_A_COMPLETED)}
    storylines = read_csv(STORYLINES_V1)
    episodes = read_csv(EPISODES_V1)
    atomic_rows = read_csv(ATOMIC_V1)

    episode_v2 = []
    change_log = []
    for ep in episodes:
        review = reviews.get(ep["episode_id"])
        if not review:
            raise RuntimeError(f"Missing Round A review for episode {ep['episode_id']}")
        if review["round_a_decision"] != "keep":
            raise RuntimeError(f"Episode structural changes are not supported automatically yet: {ep['episode_id']}={review['round_a_decision']}")
        episode_v2.append(attach_review_fields(ep, review))

    atomic_v2 = []
    for atom in atomic_rows:
        old_id = atom["atomic_event_id"]
        review = reviews.get(old_id)
        if not review:
            raise RuntimeError(f"Missing Round A review for atomic {old_id}")
        decision = review["round_a_decision"]
        if decision == "keep":
            atomic_v2.append(attach_review_fields(atom, review))
            change_log.append({
                "old_event_id": old_id,
                "decision": "keep",
                "new_event_id": old_id,
                "new_parent_id": atom["episode_id"],
                "change_reason": review["review_reason"],
                "authoritative_source": review["authoritative_source"],
            })
        elif decision == "demote_to_episode":
            change_log.append({
                "old_event_id": old_id,
                "decision": "demote_to_episode",
                "new_event_id": "",
                "new_parent_id": atom["episode_id"],
                "change_reason": review["review_reason"],
                "authoritative_source": review["authoritative_source"],
            })
        elif decision == "split":
            children = SPLIT_PLAN.get(old_id)
            if not children:
                raise RuntimeError(f"No split plan for {old_id}")
            for child in children:
                new_atom = atom.copy()
                new_atom["atomic_event_id"] = child["atomic_event_id"]
                new_atom["event_type"] = child["event_type"]
                new_atom["canonical_summary"] = child["canonical_summary"]
                new_atom["keywords_for_coverage_audit"] = child.get("keywords_for_coverage_audit", new_atom.get("keywords_for_coverage_audit", ""))
                new_atom["source_event_id"] = old_id
                new_atom["split_from"] = old_id
                new_atom = attach_review_fields(new_atom, review)
                new_atom["round_a_decision"] = "split_child"
                new_atom["review_reason"] = f"Split from {old_id}: {review['review_reason']}"
                atomic_v2.append(new_atom)
                change_log.append({
                    "old_event_id": old_id,
                    "decision": "split",
                    "new_event_id": child["atomic_event_id"],
                    "new_parent_id": atom["episode_id"],
                    "change_reason": review["review_reason"],
                    "authoritative_source": review["authoritative_source"],
                })
        else:
            raise RuntimeError(f"Unsupported atomic decision for {old_id}: {decision}")

    atomic_ids = [row["atomic_event_id"] for row in atomic_v2]
    if len(atomic_ids) != len(set(atomic_ids)):
        raise RuntimeError("Duplicate v2 atomic IDs detected")

    storylines_v2 = [row.copy() for row in storylines]
    for story in storylines_v2:
        story["event_card_draft_version"] = "v2-draft-after-round-A"
    for ep in episode_v2:
        ep["event_card_draft_version"] = "v2-draft-after-round-A"
    for atom in atomic_v2:
        atom["event_card_draft_version"] = "v2-draft-after-round-A"
        atom.setdefault("source_event_id", atom["atomic_event_id"])
        atom.setdefault("split_from", "")

    write_csv(storylines_v2, STORYLINES_V2)
    write_csv(episode_v2, EPISODES_V2)
    write_csv(atomic_v2, ATOMIC_V2)
    write_csv(change_log, CHANGE_LOG, fields=[
        "old_event_id", "decision", "new_event_id", "new_parent_id", "change_reason", "authoritative_source"
    ])

    report_lines = [
        "# Event Card v2 Draft Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Round A completed input: `{ROUND_A_COMPLETED.name}`",
        f"- Round A completed SHA-256: `{sha256_file(ROUND_A_COMPLETED)}`",
        "",
        "## Output Counts",
        "",
        f"- Storylines: {len(storylines_v2)}",
        f"- Episodes: {len(episode_v2)}",
        f"- Atomic events v1: {len(atomic_rows)}",
        f"- Atomic events v2 draft: {len(atomic_v2)}",
        f"- Change-log rows: {len(change_log)}",
        "",
        "## Boundary",
        "",
        "- v2 outputs are draft Event Cards, not frozen Event Cards.",
        "- Round B and Round C must be regenerated from v2 before any social-media support review starts.",
        "- Split children require Round B validation; their existence here only reflects Round A structural repair.",
    ]
    APPLY_REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "version": "event_cards_expansion_v2_draft_after_round_A",
        "status": "draft_not_frozen",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "round_A_completed": str(ROUND_A_COMPLETED),
        "round_A_completed_sha256": sha256_file(ROUND_A_COMPLETED),
        "outputs": {
            "storylines_v2": str(STORYLINES_V2),
            "episodes_v2": str(EPISODES_V2),
            "atomic_events_v2": str(ATOMIC_V2),
            "event_id_change_log": str(CHANGE_LOG),
            "report": str(APPLY_REPORT),
        },
        "counts": {
            "storylines": len(storylines_v2),
            "episodes": len(episode_v2),
            "atomic_v1": len(atomic_rows),
            "atomic_v2_draft": len(atomic_v2),
            "change_log_rows": len(change_log),
        },
    }
    APPLY_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "storylines": len(storylines_v2),
        "episodes": len(episode_v2),
        "atomic_v1": len(atomic_rows),
        "atomic_v2_draft": len(atomic_v2),
        "change_log_rows": len(change_log),
        "outputs": [
            str(STORYLINES_V2),
            str(EPISODES_V2),
            str(ATOMIC_V2),
            str(CHANGE_LOG),
            str(APPLY_REPORT),
            str(APPLY_MANIFEST),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
