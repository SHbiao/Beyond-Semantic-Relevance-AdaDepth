import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
FROZEN = BASE / "14_event_card_v3_2_frozen"
PROTO = BASE / "18_protocol_v1_1_final_and_bridge_prep"
V11B = BASE / "21_cleaner_bridge_v1_1b_eligibility"
V11B_ANALYSIS = V11B / "eligibility_analysis"
OUT = BASE / "22_cleaner_bridge_v1_1c_targeted_supplement"

SEED = 20260722_3
TARGET_NEW = {
    "atomic_vs_episode": 44,
    "episode_vs_storyline": 28,
    "multi_event": 24,
    "ambiguous": 0,
}
SIDE_TARGETS = {
    ("atomic_vs_episode", "atomic_side"): 24,
    ("atomic_vs_episode", "episode_side"): 20,
    ("episode_vs_storyline", "episode_side"): 16,
    ("episode_vs_storyline", "storyline_side"): 12,
    ("multi_event", "multi_event_candidate"): 24,
}
STOP_TARGET_NEW_JOINT = {
    "atomic_vs_episode": 9,
    "episode_vs_storyline": 5,
    "multi_event": 4,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$#][a-z0-9$#\-.]*", (text or "").lower())


def has_any(text: str, terms: list[str]) -> bool:
    low = (text or "").lower()
    return any(term.lower() in low for term in terms)


def has_all_groups(text: str, groups: list[list[str]]) -> bool:
    return all(has_any(text, group) for group in groups)


def parse_jsonish_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    except Exception:
        pass
    return [text]


def collect_seen(annotation_root: Path, output_root: Path) -> tuple[set[str], set[str], list[dict]]:
    seen_ids, seen_hashes = set(), set()
    ledger = []
    text_cols = ["text", "post_text", "tweet_text", "text_raw", "text_clean", "text_normalized", "mention_text"]
    id_cols = ["tweet_id", "source_tweet_id", "target_tweet_id"]
    for path in annotation_root.rglob("*"):
        if not path.is_file() or output_root in path.parents:
            continue
        if path.suffix.lower() not in {".csv", ".jsonl"}:
            continue
        source_ids, source_hashes = set(), set()
        try:
            if path.suffix.lower() == ".csv":
                rows = read_csv(path)
                for row in rows:
                    for col in id_cols:
                        if row.get(col):
                            source_ids.add(str(row[col]).strip())
                    for col in text_cols:
                        if row.get(col):
                            source_hashes.add(text_hash(row[col]))
            else:
                for row in load_jsonl(path):
                    for col in id_cols:
                        if row.get(col):
                            source_ids.add(str(row[col]).strip())
                    for col in text_cols:
                        if row.get(col):
                            source_hashes.add(text_hash(str(row[col])))
        except Exception as exc:
            ledger.append({
                "source_path": str(path),
                "tweet_id_count": 0,
                "text_hash_count": 0,
                "status": "read_failed",
                "note": repr(exc),
            })
            continue
        seen_ids.update(source_ids)
        seen_hashes.update(source_hashes)
        if source_ids or source_hashes:
            ledger.append({
                "source_path": str(path),
                "tweet_id_count": len(source_ids),
                "text_hash_count": len(source_hashes),
                "status": "included",
                "note": "",
            })
    return seen_ids, seen_hashes, ledger


def load_frozen_cards():
    atomics = read_csv(FROZEN / "atomic_events_v3_2_frozen.csv")
    episodes = read_csv(FROZEN / "episodes_v3_2_frozen.csv")
    active_atomics = [
        a for a in atomics
        if a.get("v3_status") in {"active", "sparse_but_usable"}
        and a.get("retained_as_target", "").lower() == "true"
    ]
    episode_by_id = {e["episode_id"]: e for e in episodes}
    atomics_by_episode = defaultdict(list)
    for atomic in active_atomics:
        atomics_by_episode[atomic.get("episode_id", "")].append(atomic)
    return active_atomics, episodes, episode_by_id, atomics_by_episode


def event_terms_from_atomic(atomic: dict) -> dict:
    summary = atomic.get("canonical_summary", "")
    event_id = atomic.get("atomic_event_id", "")
    base_tokens = [t for t in tokenize(summary) if len(t) >= 4]
    event_type = atomic.get("event_type", "")
    keywords = parse_jsonish_list(atomic.get("keywords_for_coverage_audit", ""))
    custom = []
    eid = event_id.lower()
    if "falcon_update" in eid or "update" in eid:
        custom += ["falcon", "content update", "sensor", "defective update"]
    if "bsod" in eid:
        custom += ["bsod", "blue screen", "reboot", "crash", "windows hosts"]
    if "airline" in eid:
        custom += ["airline", "flight", "flights", "cancel", "delay", "airport"]
    if "remediation" in eid:
        custom += ["crowdstrike", "workaround", "remediation", "fix", "channel file", "safe mode"]
    if "microsoft_recovery" in eid:
        custom += ["microsoft", "recovery", "recovery tool", "guidance", "kb5042421"]
    if "price" in eid:
        custom += ["$3,499", "3499", "price", "pricing"]
    if "visionos" in eid:
        custom += ["visionos", "sdk", "developer tools", "xcode"]
    if "preorder" in eid or "pre_order" in eid:
        custom += ["pre-order", "preorder", "available to order", "january 19"]
    if "developer" in eid and "vision" in eid:
        custom += ["developer", "labs", "developer kits", "sdk"]
    if "booster" in eid or "super_heavy" in eid:
        custom += ["super heavy", "booster", "first stage", "hot-stage", "hot staging"]
    if "ship_loss" in eid or "upper" in eid:
        custom += ["ship", "upper stage", "second stage", "lost contact", "flight termination"]
    if "payload" in eid:
        custom += ["payload door", "door", "payload"]
    if "propellant" in eid:
        custom += ["propellant transfer", "propellant", "transfer"]
    if "political_deal" in eid:
        custom += ["political agreement", "trilogue", "deal", "ai act"]
    if "parliament" in eid:
        custom += ["parliament", "adopted", "approved", "ai act"]
    if "council" in eid:
        custom += ["council", "final approval", "formally adopted", "ai act"]
    return {
        "base_tokens": base_tokens,
        "keywords": keywords,
        "custom": list(dict.fromkeys([k for k in custom if k])),
        "event_type": event_type,
    }


def episode_terms(episode: dict) -> list[str]:
    eid = episode.get("episode_id", "").lower()
    title = episode.get("episode_title", "")
    terms = [t for t in tokenize(title) if len(t) >= 4]
    custom = []
    if "ep31_01" in eid:
        custom += ["crowdstrike", "falcon", "content update", "bsod", "blue screen", "outage"]
    if "ep31_02" in eid:
        custom += ["crowdstrike", "airline", "flight", "airport", "travel disruption"]
    if "ep31_03" in eid:
        custom += ["public services", "healthcare", "banking", "operations", "crowdstrike"]
    if "ep31_04" in eid:
        custom += ["crowdstrike", "recovery", "root cause", "workaround", "fix", "post incident"]
    if "ep32_01" in eid:
        custom += ["vision pro", "wwdc", "unveiled", "announced", "spatial computer"]
    if "ep32_02" in eid:
        custom += ["vision pro", "pre-order", "preorder", "developer", "visionos"]
    if "ep32_03" in eid:
        custom += ["vision pro", "launch day", "us launch", "apple store", "february 2"]
    if "ep32_04" in eid:
        custom += ["vision pro", "global rollout", "china", "country", "international"]
    if "ep33_01" in eid:
        custom += ["ift1", "first flight test", "starship", "april 20"]
    if "ep33_02" in eid:
        custom += ["ift2", "second flight test", "hot staging", "november 18", "b9", "s25"]
    if "ep33_03" in eid:
        custom += ["ift3", "third flight test", "payload door", "propellant transfer", "march 14"]
    if "ep34_01" in eid:
        custom += ["eu ai act", "political agreement", "trilogue", "deal"]
    if "ep34_02" in eid:
        custom += ["eu ai act", "parliament", "adopted", "approved"]
    if "ep34_03" in eid:
        custom += ["eu ai act", "council", "final approval", "formally adopted"]
    if "ep34_04" in eid:
        custom += ["eu ai act", "entry into force", "obligations", "implementation"]
    return list(dict.fromkeys(custom + terms))


def storyline_terms(storyline_id: str) -> list[str]:
    return {
        "SL24_CROWDSTRIKE_OUTAGE": ["crowdstrike", "global it outage", "microsoft outage", "windows outage", "falcon"],
        "SL23_VISION_PRO_ROLLOUT": ["vision pro", "apple headset", "spatial computer", "mixed reality headset"],
        "SL23_STARSHIP_FLIGHT_TESTS": ["starship", "spacex", "integrated flight test", "flight test"],
        "SL24_EU_AI_ACT": ["eu ai act", "ai act", "ai regulation"],
    }.get(storyline_id, [])


def score_atomic(text: str, atomic: dict, sibling_terms: list[str]) -> tuple[int, dict]:
    terms = event_terms_from_atomic(atomic)
    low = text.lower()
    core_hits = [t for t in terms["custom"] + terms["keywords"] if t and t.lower() in low]
    action_terms = [
        "announced", "released", "deployed", "entered", "cancelled", "canceled", "delayed",
        "issued", "identified", "published", "opened", "adopted", "approved", "lost",
        "destroyed", "exploded", "self-destruct", "transferred", "tested", "unveiled",
        "pre-order", "preorder", "launched", "available", "recovery", "workaround",
    ]
    action_hits = [t for t in action_terms if t in low]
    sibling_hits = [t for t in sibling_terms if t and t.lower() in low]
    summary_hits = [t for t in terms["base_tokens"][:10] if t in low]
    score = len(core_hits) * 8 + len(action_hits) * 4 + len(sibling_hits) * 5 + len(summary_hits) * 2
    return score, {
        "core_object_found": bool(core_hits),
        "action_or_state_change_found": bool(action_hits),
        "sibling_discriminator_found": bool(core_hits and (sibling_hits or len(core_hits) >= 2)),
        "event_proposition_score": score,
        "core_hits": "; ".join(core_hits[:6]),
        "action_hits": "; ".join(action_hits[:6]),
        "sibling_hits": "; ".join(sibling_hits[:6]),
    }


def score_episode(text: str, episode: dict) -> tuple[int, dict]:
    terms = episode_terms(episode)
    low = text.lower()
    hits = [t for t in terms if t and t.lower() in low]
    action_terms = [
        "announced", "released", "deployed", "entered", "cancelled", "canceled", "delayed",
        "issued", "identified", "published", "opened", "adopted", "approved", "lost",
        "destroyed", "exploded", "launched", "unveiled", "outage", "recovery", "impact",
        "disruption", "deal", "vote", "approval",
    ]
    action_hits = [t for t in action_terms if t in low]
    score = len(hits) * 7 + len(action_hits) * 3
    return score, {
        "episode_discriminator_found": bool(hits),
        "action_or_state_change_found": bool(action_hits),
        "episode_hits": "; ".join(hits[:8]),
        "action_hits": "; ".join(action_hits[:6]),
        "event_proposition_score": score,
    }


def add_candidate(candidates: list[dict], row: dict, family: str, side: str, score: int, reason: str, extra: dict) -> None:
    text = row.get("text_clean") or row.get("text_raw") or ""
    candidates.append({
        **row,
        "intended_boundary_family": family,
        "intended_candidate_side": side,
        "candidate_generation_score": score,
        "candidate_generation_reason": reason,
        "text_hash": text_hash(text),
        **extra,
    })


def generate_candidates(rows, seen_ids, seen_hashes, active_atomics, episodes, episode_by_id, atomics_by_episode):
    eligible = []
    excluded = []
    raw_counts, seen_counts, eligible_counts = Counter(), Counter(), Counter()
    for row in rows:
        sl = row.get("canonical_storyline_id") or row.get("primary_storyline_id") or ""
        raw_counts[sl] += 1
        text = row.get("text_clean") or row.get("text_raw") or ""
        tid = str(row.get("tweet_id") or "")
        h = text_hash(text)
        reasons = []
        if tid in seen_ids:
            reasons.append("seen_tweet_id")
        if h in seen_hashes:
            reasons.append("seen_text_hash")
        if not norm_text(text):
            reasons.append("empty_text")
        if reasons:
            seen_counts[sl] += 1
            excluded.append({
                "tweet_id": tid,
                "text_hash": h,
                "canonical_storyline_id": sl,
                "canonical_query_id": row.get("canonical_query_id", ""),
                "exclusion_reason": "|".join(reasons),
            })
            continue
        eligible_counts[sl] += 1
        eligible.append(row)

    atomic_candidates = []
    episode_candidates = []
    multi_candidates = []

    for row in eligible:
        text = row.get("text_clean") or row.get("text_raw") or ""
        sl = row.get("canonical_storyline_id", "")
        if sl == "HARD_POOL":
            continue

        best_atomic = None
        best_score = 0
        best_details = {}
        for atomic in active_atomics:
            if atomic.get("storyline_id") != sl:
                continue
            siblings = []
            for sibling in atomics_by_episode.get(atomic.get("episode_id", ""), []):
                if sibling.get("atomic_event_id") == atomic.get("atomic_event_id"):
                    continue
                siblings.extend(event_terms_from_atomic(sibling)["custom"][:3])
            score, details = score_atomic(text, atomic, siblings)
            if score > best_score:
                best_score, best_atomic, best_details = score, atomic, details
        if best_atomic and best_score >= 18 and best_details["core_object_found"] and best_details["action_or_state_change_found"]:
            add_candidate(
                atomic_candidates,
                row,
                "atomic_vs_episode",
                "atomic_side" if best_details["sibling_discriminator_found"] else "episode_side",
                best_score,
                f"Event Card driven atomic probe: {best_atomic['atomic_event_id']}",
                {
                    "target_episode_id": best_atomic.get("episode_id", ""),
                    "candidate_atomic_id": best_atomic.get("atomic_event_id", ""),
                    "core_object_found": str(best_details["core_object_found"]).lower(),
                    "action_or_state_change_found": str(best_details["action_or_state_change_found"]).lower(),
                    "sibling_discriminator_found": str(best_details["sibling_discriminator_found"]).lower(),
                    "episode_discriminator_found": "true",
                    "event_proposition_score": best_score,
                    "candidate_generation_explanation": f"core={best_details['core_hits']} | action={best_details['action_hits']} | sibling={best_details['sibling_hits']}",
                },
            )

        best_ep = None
        best_ep_score = 0
        best_ep_details = {}
        for ep in episodes:
            if ep.get("storyline_id") != sl:
                continue
            score, details = score_episode(text, ep)
            if score > best_ep_score:
                best_ep_score, best_ep, best_ep_details = score, ep, details
        if best_ep and best_ep_score >= 14:
            has_atomic_discriminator = best_details.get("sibling_discriminator_found", False) and best_score >= 22
            if not has_atomic_discriminator:
                add_candidate(
                    atomic_candidates,
                    row,
                    "atomic_vs_episode",
                    "episode_side",
                    best_ep_score,
                    f"Episode-side atomic boundary probe: {best_ep['episode_id']}",
                    {
                        "target_episode_id": best_ep.get("episode_id", ""),
                        "candidate_atomic_id": best_atomic.get("atomic_event_id", "") if best_atomic else "",
                        "core_object_found": str(bool(best_ep_details["episode_hits"])).lower(),
                        "action_or_state_change_found": str(best_ep_details["action_or_state_change_found"]).lower(),
                        "sibling_discriminator_found": "false",
                        "episode_discriminator_found": str(best_ep_details["episode_discriminator_found"]).lower(),
                        "event_proposition_score": best_ep_score,
                        "candidate_generation_explanation": f"episode-side: episode={best_ep_details['episode_hits']} | action={best_ep_details['action_hits']} | lacks sibling Atomic discriminator",
                    },
                )
            add_candidate(
                episode_candidates,
                row,
                "episode_vs_storyline",
                "episode_side" if best_ep_details["episode_discriminator_found"] else "storyline_side",
                best_ep_score,
                f"Event Card driven episode probe: {best_ep['episode_id']}",
                {
                    "target_episode_id": best_ep.get("episode_id", ""),
                    "candidate_atomic_id": best_atomic.get("atomic_event_id", "") if best_atomic else "",
                    "core_object_found": str(bool(best_ep_details["episode_hits"])).lower(),
                    "action_or_state_change_found": str(best_ep_details["action_or_state_change_found"]).lower(),
                    "sibling_discriminator_found": str(has_atomic_discriminator).lower(),
                    "episode_discriminator_found": str(best_ep_details["episode_discriminator_found"]).lower(),
                    "event_proposition_score": best_ep_score,
                    "candidate_generation_explanation": f"episode={best_ep_details['episode_hits']} | action={best_ep_details['action_hits']}",
                },
            )
        low = text.lower()
        story_hits = [t for t in storyline_terms(sl) if t.lower() in low]
        if story_hits and (not best_ep or best_ep_score < 14):
            action_terms = ["discuss", "concern", "reaction", "impact", "future", "industry", "market", "regulation", "policy", "review", "debate", "question"]
            action_hits = [t for t in action_terms if t in low]
            if action_hits or len(story_hits) >= 1:
                add_candidate(
                    episode_candidates,
                    row,
                    "episode_vs_storyline",
                    "storyline_side",
                    10 + 5 * len(story_hits) + 2 * len(action_hits),
                    f"Storyline-side episode boundary probe: {sl}",
                    {
                        "target_episode_id": "",
                        "candidate_atomic_id": "",
                        "core_object_found": "true",
                        "action_or_state_change_found": str(bool(action_hits)).lower(),
                        "sibling_discriminator_found": "false",
                        "episode_discriminator_found": "false",
                        "event_proposition_score": 10 + 5 * len(story_hits) + 2 * len(action_hits),
                        "candidate_generation_explanation": f"storyline={'; '.join(story_hits[:6])} | no unique Episode discriminator",
                    },
                )

        atomic_hits = []
        for atomic in active_atomics:
            if atomic.get("storyline_id") != sl:
                continue
            score, details = score_atomic(text, atomic, [])
            if score >= 16 and details["core_object_found"] and details["action_or_state_change_found"]:
                atomic_hits.append((score, atomic, details))
        atomic_hits.sort(key=lambda item: item[0], reverse=True)
        if len(atomic_hits) >= 2:
            first, second = atomic_hits[0], atomic_hits[1]
            low = text.lower()
            parallel_markers = has_any(low, [" and ", "both", "as well as", "also", "then", "while", "after", "before", ";"])
            distinct_events = first[1]["atomic_event_id"] != second[1]["atomic_event_id"]
            different_episode_or_sibling = first[1]["episode_id"] != second[1]["episode_id"] or first[1]["atomic_event_id"] != second[1]["atomic_event_id"]
            if parallel_markers and distinct_events and different_episode_or_sibling:
                add_candidate(
                    multi_candidates,
                    row,
                    "multi_event",
                    "multi_event_candidate",
                    first[0] + second[0],
                    f"Parallel Event Card propositions: {first[1]['atomic_event_id']} + {second[1]['atomic_event_id']}",
                    {
                        "target_episode_id": first[1].get("episode_id", ""),
                        "candidate_atomic_id": f"{first[1]['atomic_event_id']}|{second[1]['atomic_event_id']}",
                        "core_object_found": "true",
                        "action_or_state_change_found": "true",
                        "sibling_discriminator_found": "true",
                        "episode_discriminator_found": "true",
                        "event_proposition_score": first[0] + second[0],
                        "candidate_generation_explanation": f"proposition_1={first[1]['atomic_event_id']} score={first[0]}; proposition_2={second[1]['atomic_event_id']} score={second[0]}; parallel_main_propositions=true",
                    },
                )

    return atomic_candidates, episode_candidates, multi_candidates, excluded, raw_counts, seen_counts, eligible_counts


def select_rows(candidates: list[dict], target: int, used_tweets: set[str], used_hashes: set[str], prefix: str) -> list[dict]:
    rng = random.Random(SEED + len(prefix))
    for row in candidates:
        row["_rand"] = rng.random()
    candidates = sorted(
        candidates,
        key=lambda r: (
            -int(r.get("candidate_generation_score", 0)),
            r.get("canonical_storyline_id", ""),
            r["_rand"],
        ),
    )
    selected = []
    per_story = Counter()
    for row in candidates:
        tid = str(row.get("tweet_id") or "")
        h = row.get("text_hash") or text_hash(row.get("text_clean") or row.get("text_raw") or "")
        if tid in used_tweets or h in used_hashes:
            continue
        story = row.get("canonical_storyline_id", "")
        soft_cap = max(6, (target + 2) // 3)
        if per_story[story] >= soft_cap and len(selected) < target * 0.7:
            continue
        selected.append(row)
        used_tweets.add(tid)
        used_hashes.add(h)
        per_story[story] += 1
        if len(selected) >= target:
            break
    return selected


def write_screener_package(root: Path, screener: str, shared_files: list[Path], screener_csv: Path) -> Path:
    pkg_root = root / f"Cleaner_Bridge_v1_1c_Screener_{screener}"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    (pkg_root / "shared").mkdir(parents=True)
    (pkg_root / f"screener_{screener}").mkdir(parents=True)
    for file in shared_files:
        shutil.copy2(file, pkg_root / "shared" / file.name)
    shutil.copy2(screener_csv, pkg_root / f"screener_{screener}" / screener_csv.name)
    zip_path = root / f"Cleaner_Bridge_v1_1c_Screener_{screener}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in pkg_root.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(pkg_root.parent))
    return zip_path


def main() -> None:
    for sub in ["public_protocol", "candidate_pool", "eligibility_screening", "private", "screener_distribution", "reserve"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    active_atomics, episodes, episode_by_id, atomics_by_episode = load_frozen_cards()
    rows = load_jsonl(CANONICAL)
    seen_ids, seen_hashes, ledger = collect_seen(ROOT / "annotation", OUT)

    reserve_src = V11B_ANALYSIS / "cleaner_bridge_v1_1b_joint_eligible_pool.csv"
    reserve_rows = read_csv(reserve_src)
    write_csv(OUT / "reserve" / "cleaner_bridge_v1_1b_joint_eligible_reserve.csv", reserve_rows, list(reserve_rows[0].keys()) if reserve_rows else [])

    atomic_candidates, episode_candidates, multi_candidates, excluded, raw_counts, seen_counts, eligible_counts = generate_candidates(
        rows, seen_ids, seen_hashes, active_atomics, episodes, episode_by_id, atomics_by_episode
    )

    used_tweets = set()
    used_hashes = set()
    selected = []
    pools_by_side = {
        ("atomic_vs_episode", "atomic_side"): [r for r in atomic_candidates if r.get("intended_candidate_side") == "atomic_side"],
        ("atomic_vs_episode", "episode_side"): [r for r in atomic_candidates if r.get("intended_candidate_side") == "episode_side"],
        ("episode_vs_storyline", "episode_side"): [r for r in episode_candidates if r.get("intended_candidate_side") == "episode_side"],
        ("episode_vs_storyline", "storyline_side"): [r for r in episode_candidates if r.get("intended_candidate_side") == "storyline_side"],
        ("multi_event", "multi_event_candidate"): [r for r in multi_candidates if r.get("intended_candidate_side") == "multi_event_candidate"],
    }
    shortages = []
    for (family, side), target in SIDE_TARGETS.items():
        picked = select_rows(pools_by_side[(family, side)], target, used_tweets, used_hashes, f"{family}_{side}")
        if len(picked) < target:
            shortages.append({
                "intended_boundary_family": family,
                "intended_candidate_side": side,
                "target_n": target,
                "selected_n": len(picked),
                "shortage_n": target - len(picked),
            })
        selected.extend(picked)

    selected.sort(key=lambda r: (r["intended_boundary_family"], -int(r.get("candidate_generation_score", 0)), r.get("canonical_storyline_id", "")))
    for i, row in enumerate(selected, 1):
        row["eligibility_id"] = f"CB11C_ELIG_{i:03d}"

    public_fields = [
        "eligibility_id",
        "text",
        "created_at",
        "media_present",
        "intended_boundary_family",
        "event_proposition_present",
        "relation_to_event",
        "intended_boundary_applicable",
        "candidate_side_identifiable",
        "requires_external_inference",
        "incidental_or_background_only",
        "eligible_for_clean_bridge",
        "eligibility_reason",
    ]
    private_fields = [
        "eligibility_id",
        "tweet_id",
        "text",
        "created_at",
        "media_present",
        "url",
        "author_handle",
        "canonical_storyline_id",
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "source_paths",
        "intended_boundary_family",
        "intended_candidate_side",
        "target_episode_id",
        "candidate_atomic_id",
        "core_object_found",
        "action_or_state_change_found",
        "sibling_discriminator_found",
        "episode_discriminator_found",
        "event_proposition_score",
        "candidate_generation_score",
        "candidate_generation_reason",
        "candidate_generation_explanation",
        "text_hash",
    ]
    public_rows, private_rows = [], []
    for row in selected:
        text = row.get("text_clean") or row.get("text_raw") or ""
        public_rows.append({
            "eligibility_id": row["eligibility_id"],
            "text": text,
            "created_at": row.get("created_at", ""),
            "media_present": row.get("media_present", ""),
            "intended_boundary_family": row["intended_boundary_family"],
            "event_proposition_present": "",
            "relation_to_event": "",
            "intended_boundary_applicable": "",
            "candidate_side_identifiable": "",
            "requires_external_inference": "",
            "incidental_or_background_only": "",
            "eligible_for_clean_bridge": "",
            "eligibility_reason": "",
        })
        private_rows.append({
            "eligibility_id": row["eligibility_id"],
            "tweet_id": row.get("tweet_id", ""),
            "text": text,
            "created_at": row.get("created_at", ""),
            "media_present": row.get("media_present", ""),
            "url": row.get("url", ""),
            "author_handle": row.get("author_handle", ""),
            "canonical_storyline_id": row.get("canonical_storyline_id", ""),
            "canonical_query_id": row.get("canonical_query_id", ""),
            "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
            "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
            "source_paths": json.dumps(row.get("source_paths", []), ensure_ascii=False),
            "intended_boundary_family": row.get("intended_boundary_family", ""),
            "intended_candidate_side": row.get("intended_candidate_side", ""),
            "target_episode_id": row.get("target_episode_id", ""),
            "candidate_atomic_id": row.get("candidate_atomic_id", ""),
            "core_object_found": row.get("core_object_found", ""),
            "action_or_state_change_found": row.get("action_or_state_change_found", ""),
            "sibling_discriminator_found": row.get("sibling_discriminator_found", ""),
            "episode_discriminator_found": row.get("episode_discriminator_found", ""),
            "event_proposition_score": row.get("event_proposition_score", ""),
            "candidate_generation_score": row.get("candidate_generation_score", ""),
            "candidate_generation_reason": row.get("candidate_generation_reason", ""),
            "candidate_generation_explanation": row.get("candidate_generation_explanation", ""),
            "text_hash": row.get("text_hash", text_hash(text)),
        })

    master_csv = OUT / "candidate_pool" / "cleaner_bridge_v1_1c_targeted_candidate_pool_master.csv"
    write_csv(master_csv, private_rows, private_fields)
    screener_a = OUT / "eligibility_screening" / "cleaner_bridge_v1_1c_screener_A.csv"
    screener_b = OUT / "eligibility_screening" / "cleaner_bridge_v1_1c_screener_B.csv"
    write_csv(screener_a, public_rows, public_fields)
    write_csv(screener_b, public_rows, public_fields)
    write_csv(OUT / "private" / "cleaner_bridge_v1_1c_private_strata.csv", private_rows, private_fields)
    write_csv(OUT / "private" / "exclusion_ledger.csv", ledger, ["source_path", "tweet_id_count", "text_hash_count", "status", "note"])
    write_csv(OUT / "private" / "canonical_excluded_candidates.csv", excluded[:5000], ["tweet_id", "text_hash", "canonical_storyline_id", "canonical_query_id", "exclusion_reason"])

    # Internal generation pools for audit.
    audit_fields = private_fields
    for name, pool in [
        ("atomic_vs_episode_generation_pool.csv", atomic_candidates[:1000]),
        ("episode_vs_storyline_generation_pool.csv", episode_candidates[:1000]),
        ("multi_event_generation_pool.csv", multi_candidates[:1000]),
    ]:
        audit_rows = []
        for i, row in enumerate(sorted(pool, key=lambda r: -int(r.get("candidate_generation_score", 0)))[:1000], 1):
            text = row.get("text_clean") or row.get("text_raw") or ""
            audit_rows.append({
                "eligibility_id": f"AUDIT_{i:04d}",
                "tweet_id": row.get("tweet_id", ""),
                "text": text,
                "created_at": row.get("created_at", ""),
                "media_present": row.get("media_present", ""),
                "url": row.get("url", ""),
                "author_handle": row.get("author_handle", ""),
                "canonical_storyline_id": row.get("canonical_storyline_id", ""),
                "canonical_query_id": row.get("canonical_query_id", ""),
                "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
                "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
                "source_paths": json.dumps(row.get("source_paths", []), ensure_ascii=False),
                "intended_boundary_family": row.get("intended_boundary_family", ""),
                "intended_candidate_side": row.get("intended_candidate_side", ""),
                "target_episode_id": row.get("target_episode_id", ""),
                "candidate_atomic_id": row.get("candidate_atomic_id", ""),
                "core_object_found": row.get("core_object_found", ""),
                "action_or_state_change_found": row.get("action_or_state_change_found", ""),
                "sibling_discriminator_found": row.get("sibling_discriminator_found", ""),
                "episode_discriminator_found": row.get("episode_discriminator_found", ""),
                "event_proposition_score": row.get("event_proposition_score", ""),
                "candidate_generation_score": row.get("candidate_generation_score", ""),
                "candidate_generation_reason": row.get("candidate_generation_reason", ""),
                "candidate_generation_explanation": row.get("candidate_generation_explanation", ""),
                "text_hash": row.get("text_hash", text_hash(text)),
            })
        write_csv(OUT / "private" / name, audit_rows, audit_fields)

    shutil.copy2(PROTO / "protocol" / "annotation_protocol_v1_1_final.md", OUT / "public_protocol" / "annotation_protocol_v1_1_final.md")
    shutil.copy2(BASE / "19_bridge_calibration_30_v1_1" / "public_protocol" / "frozen_registry_reference.json", OUT / "public_protocol" / "frozen_registry_reference.json")
    shutil.copy2(FROZEN / "IFT2_generic_loss_fallback_policy.md", OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md")

    schema = {
        "event_proposition_present": ["true", "false"],
        "relation_to_event": [
            "direct_event_support",
            "event_anchored_reaction",
            "incidental_background_mention",
            "unrelated",
            "ambiguous",
        ],
        "relation_group_for_analysis": {
            "substantive_event_relation": ["direct_event_support", "event_anchored_reaction"],
            "background_or_unrelated": ["incidental_background_mention", "unrelated"],
            "ambiguous": ["ambiguous"],
        },
        "intended_boundary_applicable": ["true", "false"],
        "candidate_side_identifiable": ["true", "false"],
        "requires_external_inference": ["true", "false"],
        "incidental_or_background_only": ["true", "false"],
        "eligible_for_clean_bridge": ["true", "false"],
    }
    schema_path = OUT / "public_protocol" / "cleaner_bridge_v1_1c_eligibility_field_schema.json"
    schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    protocol_path = OUT / "public_protocol" / "cleaner_bridge_v1_1c_eligibility_screening_protocol.md"
    protocol_path.write_text(
        "\n".join([
            "# Cleaner Bridge v1.1c Targeted Supplement Eligibility Screening Protocol",
            "",
            "This is the final targeted supplementation attempt for the six-class bridge route. It supplements only three shortage boundaries: `atomic_vs_episode`, `episode_vs_storyline`, and `multi_event`. `storyline_vs_none` is not rescreened.",
            "",
            "Screen independently. Do not use external search, original links, images, AI tools, hidden query folders, or the other screener's judgments.",
            "",
            "## Relation Group Rule",
            "",
            "`relation_to_event` is still recorded as a fine-grained observation, but final eligibility analysis uses relation groups:",
            "",
            "```text",
            "direct_event_support + event_anchored_reaction -> substantive_event_relation",
            "incidental_background_mention + unrelated -> background_or_unrelated",
            "ambiguous -> ambiguous",
            "```",
            "",
            "A row is not excluded merely because one screener selects `direct_event_support` and the other selects `event_anchored_reaction`, as long as both are substantive event relations.",
            "",
            "## Hard Eligibility Rule",
            "",
            "A row enters the v1.1c supplement pool only when both screeners agree on:",
            "",
            "```text",
            "event_proposition_present",
            "intended_boundary_applicable",
            "candidate_side_identifiable",
            "requires_external_inference",
            "incidental_or_background_only",
            "eligible_for_clean_bridge=true",
            "relation_group = substantive_event_relation",
            "```",
            "",
            "Fine-grained relation subtype remains an observation field.",
            "",
            "## Atomic vs Episode",
            "",
            "Eligible only if the post truly tests whether there is enough sibling-Atomic discriminating evidence. Atomic-side posts should contain object/participant + action/result/state change + a discriminator against sibling Atomic events. Episode-side posts should clearly belong to an Episode but lack unique Atomic evidence.",
            "",
            "## Episode vs Storyline",
            "",
            "Eligible only if the post supports the registered Storyline and the intended dispute is whether a unique Episode discriminator is present.",
            "",
            "## Multi-event",
            "",
            "Eligible only if the post contains at least two independent main event propositions. Multiple entities, product attributes, policy lists, summaries, or background facts are not enough.",
            "",
            "## Stop Condition",
            "",
            "This is the last targeted supplement. If the supplement cannot produce at least 9 new Atomic-vs-Episode, 5 new Episode-vs-Storyline, and 4 new Multi-event joint eligible rows, the balanced six-class bridge route stops rather than lowering standards.",
            "",
        ]),
        encoding="utf-8",
    )

    prep_report = OUT / "cleaner_bridge_v1_1c_targeted_supplement_preparation_report.md"
    boundary_counts = Counter(r["intended_boundary_family"] for r in private_rows)
    story_counts = Counter(r["canonical_storyline_id"] for r in private_rows)
    side_counts = Counter((r["intended_boundary_family"], r["intended_candidate_side"]) for r in private_rows)
    generation_counts = {
        "atomic_vs_episode_generation_pool": len(atomic_candidates),
        "episode_vs_storyline_generation_pool": len(episode_candidates),
        "multi_event_generation_pool": len(multi_candidates),
    }
    generation_side_counts = Counter((r["intended_boundary_family"], r["intended_candidate_side"]) for r in atomic_candidates + episode_candidates + multi_candidates)
    if shortages:
        write_csv(OUT / "private" / "candidate_side_shortages.csv", shortages, ["intended_boundary_family", "intended_candidate_side", "target_n", "selected_n", "shortage_n"])
    reserve_counts = Counter(r.get("intended_boundary_family", "") for r in reserve_rows)
    prep_report.write_text(
        "\n".join([
            "# Cleaner Bridge v1.1c Targeted Supplement Preparation Report",
            "",
            "## Status",
            "",
            "The v1.1b strict joint eligible rows are frozen as reserve. This package adds only targeted supplement candidates for the three shortage boundaries.",
            "",
            "## Reserve from v1.1b",
            "",
            f"- reserve_n: {len(reserve_rows)}",
            *[f"- {k}: {v}" for k, v in sorted(reserve_counts.items())],
            "",
            "## New Candidate Pool",
            "",
            f"- new_candidate_pool_n: {len(private_rows)}",
            f"- random_seed: `{SEED}`",
            *[f"- {k}: {v}" for k, v in sorted(boundary_counts.items())],
            "",
            "## Candidate Side Counts",
            "",
            *[f"- {k[0]} / {k[1]}: {v}" for k, v in sorted(side_counts.items())],
            "",
            "## Storyline Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(story_counts.items())],
            "",
            "## Generation Pools Before Selection",
            "",
            *[f"- {k}: {v}" for k, v in generation_counts.items()],
            "",
            "## Generation Pool Side Counts",
            "",
            *[f"- {k[0]} / {k[1]}: {v}" for k, v in sorted(generation_side_counts.items())],
            "",
            "## Candidate Side Shortages",
            "",
            *([f"- {r['intended_boundary_family']} / {r['intended_candidate_side']}: {r['selected_n']}/{r['target_n']}" for r in shortages] if shortages else ["- none"]),
            "",
            "## Stop Criteria for v1.1c",
            "",
            *[f"- new joint eligible {k} >= {v}" for k, v in STOP_TARGET_NEW_JOINT.items()],
            "",
            "If these targets are not met, stop the balanced six-class Bridge route rather than lowering eligibility standards.",
            "",
        ]),
        encoding="utf-8",
    )

    shared_files = [
        OUT / "public_protocol" / "annotation_protocol_v1_1_final.md",
        OUT / "public_protocol" / "frozen_registry_reference.json",
        OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md",
        schema_path,
        protocol_path,
    ]
    zip_a = write_screener_package(OUT / "screener_distribution", "A", shared_files, screener_a)
    zip_b = write_screener_package(OUT / "screener_distribution", "B", shared_files, screener_b)

    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    manifest_path = OUT / "private" / "cleaner_bridge_v1_1c_targeted_supplement_manifest.json"
    manifest = {
        "version": "cleaner_bridge_v1.1c_targeted_supplement",
        "status": "frozen_before_eligibility_screening",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "event_card_version": "event_card_v3.2_frozen_unchanged",
        "protocol_version": "v1.1_unchanged_with_v1.1c_eligibility_relation_group_rule",
        "candidate_pool_size": len(private_rows),
        "reserve_source": str(reserve_src),
        "reserve_size": len(reserve_rows),
        "reserve_counts": dict(reserve_counts),
        "targeted_boundaries_only": ["atomic_vs_episode", "episode_vs_storyline", "multi_event"],
        "storyline_vs_none_rescreened": False,
        "relation_group_rule": {
            "substantive_event_relation": ["direct_event_support", "event_anchored_reaction"],
            "background_or_unrelated": ["incidental_background_mention", "unrelated"],
            "ambiguous": ["ambiguous"],
        },
        "stop_targets_new_joint_eligible": STOP_TARGET_NEW_JOINT,
        "canonical_input_sha256": sha256_file(CANONICAL),
        "v1_1b_reserve_sha256": sha256_file(reserve_src),
        "candidate_boundary_counts": dict(boundary_counts),
        "candidate_storyline_counts": dict(story_counts),
        "generation_pool_counts": generation_counts,
        "generation_side_counts": {f"{k[0]}::{k[1]}": v for k, v in generation_side_counts.items()},
        "candidate_side_shortages": shortages,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    manifest["output_hashes"] = {str(p.relative_to(OUT)): sha256_file(p) for p in output_files if p != manifest_path}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "reserve_n": len(reserve_rows),
        "candidate_pool_size": len(private_rows),
        "candidate_boundary_counts": dict(boundary_counts),
        "storyline_counts": dict(story_counts),
        "generation_pool_counts": generation_counts,
        "screener_A_zip": str(zip_a),
        "screener_B_zip": str(zip_b),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
