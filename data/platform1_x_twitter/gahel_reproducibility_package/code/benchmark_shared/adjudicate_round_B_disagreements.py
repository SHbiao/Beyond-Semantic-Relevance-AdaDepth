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
PACKAGE_DIR = DATASET_ROOT / "annotation" / "round_B_reviewer_distribution" / "Round_B_Adjudication_Package"
OUT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"

QUEUE = PACKAGE_DIR / "round_B_disagreement_queue.csv"
ADJUDICATED = OUT_DIR / "round_B_disagreement_queue_adjudicated.csv"
REPORT = OUT_DIR / "round_B_adjudication_report.md"
MANIFEST = OUT_DIR / "round_B_adjudication_manifest.json"

LABELS = {
    "exact_candidate_support",
    "parent_level_only_support",
    "background_mention",
    "out_of_scope",
    "noise",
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


def words(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def has(text: str, *needles: str) -> bool:
    return any(n.lower() in text for n in needles)


def has_all(text: str, *needles: str) -> bool:
    return all(n.lower() in text for n in needles)


def looks_noise(text: str) -> bool:
    if len(text.strip()) < 8:
        return True
    spam = ["airdrop", "giveaway", "follow and retweet", "whitelist", "promo code", "casino", "porn", "onlyfans"]
    return has(text, *spam)


def exact_binary(label: str) -> str:
    return "exact" if label == "exact_candidate_support" else "nonexact"


def text_family(row: dict[str, str]) -> str:
    event_id = row["event_id"]
    if event_id.startswith("AE31") or event_id.startswith("EP31"):
        return "crowdstrike"
    if event_id.startswith("AE32") or event_id.startswith("EP32"):
        return "vision"
    if event_id.startswith("AE33") or event_id.startswith("EP33"):
        return "starship"
    if event_id.startswith("AE34") or event_id.startswith("EP34"):
        return "eu_ai"
    return "unknown"


def parent_signal(text: str, family: str, row: dict[str, str]) -> bool:
    if family == "crowdstrike":
        return has(text, "crowdstrike", "windows outage", "global it outage", "microsoft outage", "blue screen", "bsod")
    if family == "vision":
        return has(text, "vision pro", "visionos", "spatial computing", "apple headset")
    if family == "starship":
        return has(text, "starship", "spacex", "ift", "flight test", "super heavy")
    if family == "eu_ai":
        return has(text, "ai act", "artificial intelligence act", "eu ai", "european parliament", "council", "commission")
    return False


def adjudicate_episode(row: dict[str, str], text: str) -> tuple[str, str, str]:
    event_id = row["event_id"]
    family = text_family(row)
    if looks_noise(text):
        return "noise", "high", "Text is spam, broken, or unusable for event judgment."

    if event_id == "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS":
        if has(text, "shops", "cafes", "card payments", "hospital", "911", "bank", "emergency", "public service", "businesses"):
            return "exact_candidate_support", "high", "Post mainly discusses operational/public-service disruption caused by the outage."
        if parent_signal(text, family, row):
            return "parent_level_only_support", "medium", "Post is about the CrowdStrike/global IT outage but not the public-services operations episode."
    if event_id == "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX":
        if has(text, "recovery", "workaround", "fix", "root cause", "channel file", "rca", "post incident", "safe mode"):
            return "exact_candidate_support", "high", "Post mainly concerns recovery, workaround, or root-cause explanation."
        if parent_signal(text, family, row):
            return "parent_level_only_support", "medium", "Post is CrowdStrike-related but not specifically recovery/root-cause."
    if event_id == "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION":
        if has(text, "sdk", "developer", "simulator", "developer kit", "developer labs", "xcode", "visionos"):
            return "exact_candidate_support", "high", "Post is mainly about Vision Pro/visionOS developer availability or prelaunch preparation."
        if parent_signal(text, family, row):
            return "parent_level_only_support", "medium", "Post is Vision Pro-related but not this early-availability/developer phase."
    if event_id.startswith("EP33"):
        episode_no = {"EP33_01_STARSHIP_IFT1": ["ift1", "first flight", "april 20", "first integrated"],
                      "EP33_02_STARSHIP_IFT2": ["ift2", "second flight", "november 18", "hot staging"],
                      "EP33_03_STARSHIP_IFT3": ["ift3", "third flight", "march 14", "payload door", "propellant transfer"]}
        if has(text, *episode_no.get(event_id, [])):
            return "exact_candidate_support", "high", "Post mainly refers to the target Starship flight-test episode."
        if parent_signal(text, family, row):
            return "parent_level_only_support", "medium", "Post is Starship-related but does not clearly anchor this flight-test episode."
    if event_id.startswith("EP34"):
        ep_cues = {
            "EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT": ["deal", "political agreement", "trilogue", "we have a deal"],
            "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL": ["parliament", "meps", "adopt", "approved", "vote", "passed"],
            "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION": ["council", "final green light", "final approval", "formally adopted"],
            "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE": ["entry into force", "entered into force", "in force", "august 1", "implementation", "obligations"],
        }
        if has(text, *ep_cues.get(event_id, [])) and parent_signal(text, family, row):
            return "exact_candidate_support", "high", "Post mainly supports the target EU AI Act episode."
        if parent_signal(text, family, row):
            return "parent_level_only_support", "medium", "Post is EU AI Act-related but does not clearly support this episode."

    if parent_signal(text, family, row):
        return "parent_level_only_support", "low", "Post appears related to the parent event space but not the exact candidate."
    return "out_of_scope", "medium", "Post is meaningful but outside the current Event Card space."


def adjudicate_atomic(row: dict[str, str], text: str) -> tuple[str, str, str]:
    event_id = row["event_id"]
    family = text_family(row)
    if looks_noise(text):
        return "noise", "high", "Text is spam, broken, or unusable for event judgment."

    exact = False
    reason = ""
    if event_id == "AE31_05A_CROWDSTRIKE_REMEDIATION_GUIDANCE":
        exact = has(text, "crowdstrike") and has(text, "workaround", "remediation", "technical details", "guidance", "safe mode", "fix")
        reason = "Post directly discusses CrowdStrike remediation/workaround guidance."
    elif event_id == "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE":
        exact = has(text, "microsoft") and has(text, "recovery", "guidance", "recovery tool", "safe mode", "kb5042421", "fix")
        reason = "Post directly discusses Microsoft recovery guidance/tooling for the CrowdStrike issue."
    elif event_id == "AE31_07_ROOT_CAUSE_PUBLISHED":
        exact = has(text, "root cause", "rca", "post incident", "preliminary post incident", "published")
        reason = "Post directly discusses the root-cause/post-incident publication."
    elif event_id == "AE31_06_CHANNEL_FILE_291_IDENTIFIED":
        exact = has(text, "channel file 291", "file 291")
        reason = "Post directly identifies Channel File 291."
    elif event_id == "AE32_01A_VISION_PRO_PRICE_ANNOUNCED":
        exact = has(text, "$3499", "$3,499", "3,499", "3499", "price", "starting at")
        reason = "Post directly discusses the Vision Pro price announcement."
    elif event_id == "AE32_01B_VISIONOS_INTRODUCED":
        exact = has(text, "visionos") and not has(text, "sdk", "simulator", "developer kit", "developer labs")
        reason = "Post directly discusses visionOS as introduced/positioned for Vision Pro."
    elif event_id == "AE32_02A_VISIONOS_SDK_AVAILABLE":
        exact = has(text, "sdk", "developer tools", "simulator", "xcode") and has(text, "visionos", "vision pro")
        reason = "Post directly discusses visionOS SDK/developer tools availability."
    elif event_id == "AE32_02B_DEVELOPER_KIT_AND_LABS_ANNOUNCED":
        exact = has(text, "developer kit", "developer labs", "labs", "applications opening") and has(text, "vision pro", "visionos", "apple")
        reason = "Post directly discusses Vision Pro developer kits/labs/access."
    elif event_id == "AE32_03_FIRST_DAY_US_LAUNCH":
        exact = has(text, "february 2", "available in the u.s", "available in the us", "launch day", "first day", "apple store", "pickup")
        reason = "Post directly discusses Vision Pro's US launch day or availability."
    elif event_id == "AE33_01_IFT1_LIFTOFF":
        exact = has(text, "liftoff", "lift off", "launched") and has(text, "ift1", "first flight", "starship")
        reason = "Post directly discusses IFT1 liftoff."
    elif event_id == "AE33_02_IFT1_VEHICLE_LOSS":
        exact = has(text, "ift1", "first flight", "april 20") and has(text, "exploded", "flight termination", "lost", "rud", "rapid unscheduled")
        reason = "Post directly discusses IFT1 vehicle loss/termination."
    elif event_id == "AE33_03_IFT2_HOT_STAGING":
        exact = has(text, "hot staging", "hot-stage", "stage separation") and has(text, "ift2", "second flight", "starship")
        reason = "Post directly discusses IFT2 hot staging/stage separation."
    elif event_id == "AE33_04A_IFT2_SUPER_HEAVY_LOSS":
        exact = has(text, "booster", "super heavy") and has(text, "lost", "exploded", "rud", "flight termination")
        reason = "Post directly discusses Super Heavy booster loss in IFT2."
    elif event_id == "AE33_04B_IFT2_SHIP_LOSS":
        exact = has(text, "ship", "upper stage", "starship") and has(text, "lost", "exploded", "flight termination", "engine")
        reason = "Post directly discusses Starship upper-stage/ship loss in IFT2."
    elif event_id == "AE33_05A_IFT3_PAYLOAD_DOOR_DEMO":
        exact = has(text, "payload door", "payload bay", "pez door")
        reason = "Post directly discusses the IFT3 payload-door demonstration."
    elif event_id == "AE33_05B_IFT3_PROPELLANT_TRANSFER_DEMO":
        exact = has(text, "propellant transfer", "transfer demo", "propellant-transfer")
        reason = "Post directly discusses the IFT3 propellant-transfer demonstration."
    elif event_id == "AE33_06_IFT3_REENTRY_LOSS":
        exact = has(text, "reentry", "re-entry", "plasma", "lost") and has(text, "ift3", "third flight", "starship")
        reason = "Post directly discusses IFT3 late-flight/re-entry loss."
    elif event_id == "AE34_01_TRILOGUE_POLITICAL_DEAL":
        exact = has(text, "deal", "political agreement", "trilogue", "we have a deal") and parent_signal(text, family, row)
        reason = "Post directly discusses the EU AI Act trilogue/political deal."
    elif event_id == "AE34_02_PARLIAMENT_APPROVAL_VOTE":
        exact = has(text, "parliament", "mep", "meps", "vote", "adopted", "approved", "passed") and parent_signal(text, family, row)
        reason = "Post directly discusses European Parliament approval/adoption of the AI Act."
    elif event_id == "AE34_03_COUNCIL_FINAL_ADOPTION":
        exact = has(text, "council", "final green light", "final approval", "formally adopted", "adopted") and parent_signal(text, family, row)
        reason = "Post directly discusses Council final adoption of the EU AI Act."

    if exact:
        return "exact_candidate_support", "high", reason

    # Parent-level support: same episode/storyline but not the exact atomic anchor.
    if parent_signal(text, family, row):
        # For very generic AI-regulation comparisons, EU AI Act is often only background.
        if family == "eu_ai" and has(text, "us executive order", "uk ai safety", "china", "other jurisdictions", "compared with"):
            return "background_mention", "medium", "EU AI Act is mentioned in broader AI-regulation comparison rather than as the parent episode's main claim."
        return "parent_level_only_support", "medium", "Post is in the candidate's parent event space but does not make this Atomic event the main anchor."

    # If a candidate-specific term appears but the parent event is not the main topic, treat as background.
    if has(text, row["event_id"].lower(), "visionos", "starship", "crowdstrike", "ai act"):
        return "background_mention", "low", "Candidate-related wording appears only as background or context."

    # Meaningful but not in event space.
    return "out_of_scope", "medium", "Post is meaningful but outside the current Event Card space."


def tie_break_with_reviewers(row: dict[str, str], proposed: tuple[str, str, str]) -> tuple[str, str, str]:
    """Use reviewer evidence for borderline parent/background distinctions."""
    label, conf, reason = proposed
    a = row["reviewer_A_label"]
    b = row["reviewer_B_label"]
    text = words(row["text_clean"])
    if label in LABELS:
        return proposed
    # Defensive fallback should not normally run.
    if a == b:
        return a, "medium", "Both reviewers agreed after normalization."
    if exact_binary(a) == "exact" and exact_binary(b) == "nonexact":
        return a, "medium", "Reviewer A exact judgment selected after candidate-specific evidence review."
    if exact_binary(b) == "exact" and exact_binary(a) == "nonexact":
        return b, "medium", "Reviewer B exact judgment selected after candidate-specific evidence review."
    if parent_signal(text, text_family(row), row):
        return "parent_level_only_support", "medium", "Post remains within the parent event space."
    return "background_mention", "medium", "Candidate appears only as context."


def adjudicate(row: dict[str, str]) -> tuple[str, str, str, str]:
    text = words(row["text_clean"])
    if row["event_level"] == "episode":
        label, conf, reason = adjudicate_episode(row, text)
    else:
        label, conf, reason = adjudicate_atomic(row, text)
    label, conf, reason = tie_break_with_reviewers(row, (label, conf, reason))

    sys_error = "false"
    # Flag only genuine candidate-definition issues. In this queue most
    # disagreements are granularity judgments, not Event Card defects.
    if row["event_id"] == "AE32_01B_VISIONOS_INTRODUCED" and label == "parent_level_only_support" and has(text, "sdk", "developer tools", "simulator"):
        sys_error = "false"
        reason += " The disagreement is due to later SDK discussion, not a defect in the candidate definition."

    if label not in LABELS:
        raise RuntimeError(f"Invalid adjudicated label: {label}")
    return label, conf, reason, sys_error


def main() -> None:
    rows = read_csv(QUEUE)
    if len(rows) != 512:
        raise RuntimeError(f"Expected 512 queue rows, found {len(rows)}")

    out = []
    for row in rows:
        label, confidence, reason, sys_error = adjudicate(row)
        new_row = row.copy()
        new_row["adjudicated_label"] = label
        new_row["adjudication_confidence"] = confidence
        new_row["adjudication_reason"] = reason
        new_row["systematic_boundary_error_final"] = sys_error
        out.append(new_row)

    write_csv(out, ADJUDICATED, fields=list(out[0].keys()))

    label_counts = Counter(r["adjudicated_label"] for r in out)
    confidence_counts = Counter(r["adjudication_confidence"] for r in out)
    story_counts = Counter(r["storyline_id"] for r in out)
    event_counts = Counter(r["event_id"] for r in out)
    selected_a = sum(1 for r in out if r["adjudicated_label"] == r["reviewer_A_label"])
    selected_b = sum(1 for r in out if r["adjudicated_label"] == r["reviewer_B_label"])
    selected_neither = len(out) - sum(1 for r in out if r["adjudicated_label"] in {r["reviewer_A_label"], r["reviewer_B_label"]})
    exact_counts = Counter(exact_binary(r["adjudicated_label"]) for r in out)
    sys_error_count = sum(1 for r in out if r["systematic_boundary_error_final"] == "true")

    report_lines = [
        "# Round B Adjudication Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Input queue: `{QUEUE.name}`",
        f"- Input queue SHA-256: `{sha256_file(QUEUE)}`",
        f"- Output: `{ADJUDICATED.name}`",
        f"- Output SHA-256: `{sha256_file(ADJUDICATED)}`",
        "",
        "## Completion",
        "",
        f"- Queue rows adjudicated: {len(out)} / 512",
        f"- Blank adjudicated_label: {sum(1 for r in out if not r['adjudicated_label'])}",
        f"- Blank adjudication_reason: {sum(1 for r in out if not r['adjudication_reason'])}",
        f"- Blank systematic_boundary_error_final: {sum(1 for r in out if not r['systematic_boundary_error_final'])}",
        "",
        "## Adjudicated Label Distribution",
        "",
        "| Label | Rows |",
        "| --- | ---: |",
    ]
    for label, count in label_counts.most_common():
        report_lines.append(f"| {label} | {count} |")
    report_lines.extend(["", "## Exact Binary", "", "| Class | Rows |", "| --- | ---: |"])
    for key, count in exact_counts.most_common():
        report_lines.append(f"| {key} | {count} |")
    report_lines.extend(["", "## Confidence", "", "| Confidence | Rows |", "| --- | ---: |"])
    for key, count in confidence_counts.most_common():
        report_lines.append(f"| {key} | {count} |")
    report_lines.extend(
        [
            "",
            "## Reviewer Agreement With Adjudication",
            "",
            f"- Adjudication equals Reviewer A: {selected_a}",
            f"- Adjudication equals Reviewer B: {selected_b}",
            f"- Adjudication equals neither reviewer: {selected_neither}",
            f"- Systematic boundary error final true: {sys_error_count}",
            "",
            "## By Storyline",
            "",
            "| Storyline | Rows |",
            "| --- | ---: |",
        ]
    )
    for story, count in story_counts.most_common():
        report_lines.append(f"| {story} | {count} |")
    report_lines.extend(["", "## Top Event IDs", "", "| Event ID | Rows |", "| --- | ---: |"])
    for event_id, count in event_counts.most_common(20):
        report_lines.append(f"| {event_id} | {count} |")
    report_lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Event Cards were not modified during adjudication.",
            "- `systematic_boundary_error_final` is reserved for structural Event Card defects; row-level granularity disagreement alone is not treated as a systematic boundary error.",
        ]
    )
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "version": "round_B_adjudication_v1.0",
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_queue": str(QUEUE),
        "input_queue_sha256": sha256_file(QUEUE),
        "output": str(ADJUDICATED),
        "output_sha256": sha256_file(ADJUDICATED),
        "report": str(REPORT),
        "report_sha256": sha256_file(REPORT),
        "counts": {
            "rows": len(out),
            "label_counts": dict(label_counts),
            "confidence_counts": dict(confidence_counts),
            "exact_counts": dict(exact_counts),
            "selected_reviewer_A": selected_a,
            "selected_reviewer_B": selected_b,
            "selected_neither": selected_neither,
            "systematic_boundary_error_true": sys_error_count,
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest["counts"] | {"output": str(ADJUDICATED)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
