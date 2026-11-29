from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
ANN = BASE / "28_expansion_clean_gold_annotation_v1_0"
CHK = ANN / "checkpoint_500_analysis" / "corrected_checkpoint_v1_0"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"
OUT = ANN / "29_expansion_clean_gold_v1_0"

PRIMARY = CHK / "primary_reviewer_650_checkpoint_corrected.csv"
SECONDARY = CHK / "secondary_reviewer_200_checkpoint_corrected.csv"
DISAGREE = CHK / "corrected_dual_subset_disagreement_queue_typed.csv"
ORDER_MAP = ANN / "private" / "reviewer_order_map.csv"
DUAL_MAP = ANN / "dual_subset" / "dual_annotation_subset_200_private_map.csv"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def lower_text(v: object) -> str:
    return clean(v).lower()


def has(t: str, *patterns: str) -> bool:
    return any(re.search(p, t, flags=re.I) for p in patterns)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def event_registry() -> dict[str, Any]:
    story = pd.read_csv(EVENT_DIR / "storylines_v3_2_frozen.csv")
    ep = pd.read_csv(EVENT_DIR / "episodes_v3_2_frozen.csv")
    atom = pd.read_csv(EVENT_DIR / "atomic_events_v3_2_frozen.csv")
    atom = atom[atom["retained_as_target"].astype(str).str.lower() == "true"].copy()
    return {
        "storylines": set(story["storyline_id"].astype(str)),
        "episodes": dict(zip(ep["episode_id"].astype(str), ep["storyline_id"].astype(str))),
        "atomics": dict(zip(atom["atomic_event_id"].astype(str), atom["episode_id"].astype(str))),
    }


def pred(label: str, sid: str = "", eid: str = "", aid: str = "", reason: str = "") -> dict[str, str]:
    return {
        "gold_eligibility": "include",
        "exclusion_reason": "",
        "reviewer_label": label,
        "storyline_id": sid,
        "episode_id": eid,
        "atomic_id": aid,
        "reason": reason,
    }


def none(reason: str) -> dict[str, str]:
    return pred("none", reason=reason)


def exclude(reason_code: str, reason: str) -> dict[str, str]:
    return {
        "gold_eligibility": "exclude",
        "exclusion_reason": reason_code,
        "reviewer_label": "",
        "storyline_id": "",
        "episode_id": "",
        "atomic_id": "",
        "reason": reason,
    }


def created_date(created_at: str) -> str:
    return clean(created_at)[:10]


def near_date(created_at: str, start: str, end: str) -> bool:
    d = created_date(created_at)
    return bool(d) and start <= d <= end


def classify_text(text: str, created_at: str = "") -> dict[str, str]:
    t = lower_text(text)

    # Strong out-of-registry domains from hard-pool or sports leakage.
    if has(t, r"\bworld cup\b", r"\bargentina\b", r"\bmessi\b", r"\benzo\b", r"\bsaudi\b") and not has(t, r"ai act", r"vision pro", r"crowdstrike", r"starship"):
        return none("Sports or World Cup content is outside Expansion Event Card v3.2.")
    if has(t, r"\bnft\b", r"\bgdp\b", r"\bweather\b", r"temperature", r"\bbiden\b", r"\btrump\b") and not has(t, r"ai act", r"vision pro", r"crowdstrike", r"starship"):
        return none("No registered Expansion event proposition is supported.")

    # CrowdStrike.
    if has(t, r"crowdstrike", r"falcon sensor", r"falcon content", r"windows outage", r"microsoftwindowsoutage", r"\bbsod\b", r"blue screen", r"global it outage", r"it outage"):
        sid = "SL24_CROWDSTRIKE_OUTAGE"
        if has(t, r"root cause", r"preliminary post incident", r"\bpir\b", r"post[- ]incident review", r"published .*review", r"rca"):
            return pred("atomic_exact", sid, "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", "AE31_07_ROOT_CAUSE_PUBLISHED", "Post directly reports CrowdStrike's post-incident/root-cause explanation.")
        if has(t, r"microsoft.*recovery", r"recovery tool", r"safe mode", r"bitlocker", r"recovery guidance"):
            return pred("atomic_exact", sid, "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE", "Post directly supports Microsoft recovery guidance for the CrowdStrike issue.")
        if has(t, r"faulty update", r"defective .*update", r"falcon sensor software issued", r"falcon .*content update", r"content update .*caus", r"update .*caus"):
            return pred("atomic_exact", sid, "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "AE31_01_FALCON_UPDATE_RELEASED", "Post directly identifies the faulty Falcon content update.")
        if has(t, r"\bbsod\b", r"blue screen", r"reboot loop", r"windows hosts? .*crash", r"computers crashed"):
            return pred("atomic_exact", sid, "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "AE31_02_WINDOWS_HOSTS_BSOD_LOOP", "Post directly supports Windows host BSOD/crash failures.")
        if has(t, r"flight", r"airport", r"airline", r"cancel", r"delay", r"passenger", r"travel"):
            return pred("episode_only", sid, "EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION", reason="Post is anchored in airline/travel disruption without a single Atomic event as main anchor.")
        if has(t, r"hospital", r"healthcare", r"911", r"bank", r"public service", r"emergency", r"operations"):
            return pred("episode_only", sid, "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS", reason="Post supports public-service or operational impact episode.")
        if has(t, r"recover", r"remediat", r"workaround", r"fix", r"channel file"):
            return pred("episode_only", sid, "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", reason="Post supports recovery/root-cause episode but not a retained Atomic target.")
        return pred("episode_only", sid, "EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", reason="Post supports the CrowdStrike outage but lacks a more specific stable Atomic anchor.")

    # Vision Pro.
    if has(t, r"vision pro", r"visionos", r"apple headset", r"spatial computing"):
        sid = "SL23_VISION_PRO_ROLLOUT"
        # Competitor/product-review/background cases.
        if has(t, r"playstation vr", r"meta quest", r"hololens", r"holotile", r"bill of materials", r"\bbom\b", r"manufacturing cost", r"front runners") and not has(t, r"announc", r"launch", r"available", r"sdk", r"xcode", r"preorder", r"pick ?up", r"demo"):
            return none("Vision Pro is only a product/comparison/background mention, not a registered event proposition.")
        if has(t, r"\$3,?499", r"3499", r"starting price", r"price announced", r"announced .*price") and has(t, r"announc|wwdc|june|vision pro"):
            return pred("atomic_exact", sid, "EP32_01_VISION_PRO_ANNOUNCEMENT", "AE32_01A_VISION_PRO_PRICE_ANNOUNCED", "Post directly supports Apple's Vision Pro price announcement.")
        if has(t, r"visionos .*sdk", r"sdk .*visionos", r"xcode 15", r"visionos beta", r"developer tools") and has(t, r"available|release|released|beta|xcode|sdk"):
            return pred("atomic_exact", sid, "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION", "AE32_02A_VISIONOS_SDK_AVAILABLE", "Post directly supports visionOS SDK/developer tools availability.")
        if has(t, r"visionos simulator") and has(t, r"can run|will run|old mac|macbook|hardware"):
            return none("visionOS simulator is mentioned in a personal hardware-compatibility question, not as a registered event proposition.")
        if has(t, r"demo", r"apple store", r"pick ?up", r"first day", r"launched today", r"available now", r"on sale", r"got my vision pro", r"try it out"):
            return pred("atomic_exact", sid, "EP32_03_VISION_PRO_US_LAUNCH", "AE32_03_FIRST_DAY_US_LAUNCH", "Post directly supports US launch, demo, pickup, or first-owner availability.")
        if has(t, r"fcc", r"developer kit", r"dev kit", r"developer lab", r"pre[- ]?order", r"prelaunch", r"when will .*approve"):
            return pred("episode_only", sid, "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION", reason="Post supports early availability/developer/prelaunch discussion but not a retained Atomic target.")
        if has(t, r"announced|announcement|wwdc|june 5|unveil|revealed|launch early next year"):
            return pred("episode_only", sid, "EP32_01_VISION_PRO_ANNOUNCEMENT", reason="Post supports the Vision Pro announcement episode without Atomic-specific evidence.")
        if has(t, r"review|market|future|engineering|coolest|spatial computing|forthcoming releases"):
            return none("Vision Pro is used for product review or broader technology discussion, not a registered event proposition.")
        return pred("storyline_only", sid, reason="Post supports the Vision Pro rollout storyline but lacks a unique episode discriminator.")

    # Starship.
    if has(t, r"starship", r"super heavy", r"\bift[- ]?[123]\b", r"integrated flight test", r"hot staging", r"stage separation"):
        sid = "SL23_STARSHIP_FLIGHT_TESTS"
        if has(t, r"\bift[- ]?1\b", r"first integrated flight", r"april 20", r"booster 7", r"\bb7\b"):
            if has(t, r"liftoff|lifted off|launch"):
                return pred("atomic_exact", sid, "EP33_01_STARSHIP_IFT1", "AE33_01_IFT1_LIFTOFF", "Post directly supports IFT1 liftoff.")
            if has(t, r"explod|lost|terminated|rud|disintegrat|failure"):
                return pred("atomic_exact", sid, "EP33_01_STARSHIP_IFT1", "AE33_02_IFT1_VEHICLE_LOSS", "Post directly supports IFT1 vehicle loss.")
            return pred("episode_only", sid, "EP33_01_STARSHIP_IFT1", reason="Post supports IFT1 but lacks retained Atomic evidence.")
        if has(t, r"\bift[- ]?2\b", r"second integrated flight", r"november 18", r"b9/s25", r"ship 25", r"booster 9", r"hot staging", r"stage separation"):
            if has(t, r"hot stag|stage separation|separation from super heavy"):
                return pred("atomic_exact", sid, "EP33_02_STARSHIP_IFT2", "AE33_03_IFT2_HOT_STAGING", "Post directly supports IFT2 hot staging/stage separation.")
            if has(t, r"booster|super heavy|first stage|lower stage") and has(t, r"lost|explod|destroy|terminated|self[- ]destruct"):
                return pred("atomic_exact", sid, "EP33_02_STARSHIP_IFT2", "AE33_04A_IFT2_SUPER_HEAVY_LOSS", "Post explicitly identifies Super Heavy/booster loss.")
            if has(t, r"upper stage|second stage|stage 2|ship") and has(t, r"lost|contact|explod|destroy|terminated|self[- ]destruct"):
                return pred("atomic_exact", sid, "EP33_02_STARSHIP_IFT2", "AE33_04B_IFT2_SHIP_LOSS", "Post explicitly identifies Ship/upper-stage loss.")
            if has(t, r"lost|explod|destroy|terminated|failure|rud"):
                return pred("episode_only", sid, "EP33_02_STARSHIP_IFT2", reason="Post supports IFT2 loss but stage is unresolved, so it falls back to Episode.")
            return pred("episode_only", sid, "EP33_02_STARSHIP_IFT2", reason="Post supports IFT2 but lacks a retained Atomic main anchor.")
        if has(t, r"\bift[- ]?3\b", r"third integrated flight", r"march 14", r"payload door", r"propellant transfer", r"reentry", r"re-entry"):
            if has(t, r"reentry|re-entry|lost|contact|burn.*up|failure") and not has(t, r"payload door|propellant transfer"):
                return pred("atomic_exact", sid, "EP33_03_STARSHIP_IFT3", "AE33_06_IFT3_REENTRY_LOSS", "Post directly supports IFT3 re-entry/late-flight loss.")
            return pred("episode_only", sid, "EP33_03_STARSHIP_IFT3", reason="Post supports IFT3 but its specific milestone is demoted or not a retained Atomic target.")
        return pred("storyline_only", sid, reason="Post supports the Starship flight-test storyline but lacks a unique flight-test discriminator.")

    # EU AI Act.
    if has(t, r"eu ai act", r"ai act", r"artificial intelligence act"):
        sid = "SL24_EU_AI_ACT"
        if has(t, r"trilogue", r"political agreement", r"deal .*ai act", r"agreement .*ai act", r"we have a deal"):
            return pred("atomic_exact", sid, "EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT", "AE34_01_TRILOGUE_POLITICAL_DEAL", "Post directly supports the trilogue political agreement.")
        if has(t, r"parliament .*approved", r"parliament .*adopt", r"approved .*parliament", r"adopted .*parliament", r"vote") or (has(t, r"\bapproved\b", r"\badopted\b") and near_date(created_at, "2024-03-13", "2024-03-16")):
            return pred("atomic_exact", sid, "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL", "AE34_02_PARLIAMENT_APPROVAL_VOTE", "Post directly supports European Parliament approval/adoption.")
        if has(t, r"council .*adopt", r"council .*approved", r"final approval", r"final green light") or (has(t, r"\bapproved\b", r"\badopted\b") and near_date(created_at, "2024-05-21", "2024-05-24")):
            return pred("atomic_exact", sid, "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION", "AE34_03_COUNCIL_FINAL_ADOPTION", "Post directly supports Council final adoption.")
        if has(t, r"entry into force", r"entered into force", r"obligations", r"compliance timeline", r"implementation timeline", r"phased"):
            return pred("episode_only", sid, "EP34_04_EU_AI_ACT_ENTRY_INTO_FORCE", reason="Post supports entry-into-force or obligations timeline episode.")
        # Rhetorical/background mentions in broad AI policy/governance lists.
        if has(t, r"colorado", r"china", r"us executive order", r"uk ai safety", r"favorite .*governance", r"ai governance is", r"uncharted waters", r"model ai law", r"global reach", r"policy competition", r"jurisdiction"):
            return none("EU AI Act is a background example in broader AI governance/policy discussion, not the main registered event proposition.")
        return pred("storyline_only", sid, reason="Post supports the EU AI Act storyline but lacks a unique legislative-stage discriminator.")

    return none("No registered Expansion event proposition is supported by the text.")


def row_vote(row: pd.Series, side: str) -> dict[str, str]:
    return {
        "gold_eligibility": clean(row.get(f"{side}_gold_eligibility")),
        "exclusion_reason": clean(row.get(f"{side}_exclusion_reason")),
        "reviewer_label": clean(row.get(f"{side}_label")),
        "storyline_id": clean(row.get(f"{side}_storyline")),
        "episode_id": clean(row.get(f"{side}_episode")),
        "atomic_id": clean(row.get(f"{side}_atomic")),
    }


def same_decision(a: dict[str, str], b: dict[str, str]) -> bool:
    return (
        a["gold_eligibility"] == b["gold_eligibility"]
        and a["exclusion_reason"] == b["exclusion_reason"]
        and a["reviewer_label"] == b["reviewer_label"]
        and a["storyline_id"] == b["storyline_id"]
        and a["episode_id"] == b["episode_id"]
        and a["atomic_id"] == b["atomic_id"]
    )


def adjudicate_row(row: pd.Series) -> dict[str, str]:
    cls = classify_text(row["text"], clean(row.get("created_at")))
    target = {
        "gold_eligibility": cls["gold_eligibility"],
        "exclusion_reason": cls["exclusion_reason"],
        "reviewer_label": cls["reviewer_label"],
        "storyline_id": cls["storyline_id"],
        "episode_id": cls["episode_id"],
        "atomic_id": cls["atomic_id"],
    }
    a = row_vote(row, "A")
    b = row_vote(row, "B")
    if same_decision(target, a):
        action = "accept_reviewer_A"
    elif same_decision(target, b):
        action = "accept_reviewer_B"
    else:
        action = "expert_revise" if target["gold_eligibility"] == "include" else "exclude_from_gold"
    return {
        "expert_action": action,
        "adjudicated_gold_eligibility": target["gold_eligibility"],
        "adjudicated_exclusion_reason": target["exclusion_reason"],
        "adjudicated_label": target["reviewer_label"],
        "adjudicated_storyline_ids": target["storyline_id"],
        "adjudicated_episode_ids": target["episode_id"],
        "adjudicated_atomic_ids": target["atomic_id"],
        "adjudication_reason": cls["reason"],
        "systematic_rule_defect_final": "false",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(DISAGREE)
    rows = []
    for _, row in q.iterrows():
        adj = adjudicate_row(row)
        out = row.to_dict()
        out.update(adj)
        rows.append(out)
    columns = list(q.columns)
    for c in [
        "expert_action",
        "adjudicated_gold_eligibility",
        "adjudicated_exclusion_reason",
        "adjudicated_label",
        "adjudicated_storyline_ids",
        "adjudicated_episode_ids",
        "adjudicated_atomic_ids",
        "adjudication_reason",
        "systematic_rule_defect_final",
    ]:
        if c not in columns:
            columns.append(c)
    write_csv(OUT / "expert_adjudication_150_completed.csv", rows, columns)
    df = pd.DataFrame(rows)
    summary = {
        "rows": len(df),
        "expert_action": df["expert_action"].value_counts().to_dict(),
        "adjudicated_gold_eligibility": df["adjudicated_gold_eligibility"].value_counts(dropna=False).to_dict(),
        "adjudicated_label": df["adjudicated_label"].value_counts(dropna=False).to_dict(),
        "systematic_rule_defect_final_true": int((df["systematic_rule_defect_final"].astype(str).str.lower() == "true").sum()),
    }
    (OUT / "expert_adjudication_150_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
