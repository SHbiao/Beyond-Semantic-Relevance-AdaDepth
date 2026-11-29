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


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
PILOT_CARDS = ROOT / "event_cards"
FROZEN = BASE / "14_event_card_v3_2_frozen"
PROTO = BASE / "18_protocol_v1_1_final_and_bridge_prep"
WORK = BASE / "17_protocol_v1_1_working_draft"
OUT = BASE / "19_bridge_calibration_30_v1_1"
SEED = 20260722

# Curated after inspecting eligible, unseen canonical posts. These are sampling
# intentions only; they are not gold labels and are stored only in private files.
CURATED_BRIDGE_IDS = [
    # Atomic vs Episode: intended atomic-support side.
    ("1814478980415664419", "atomic_vs_episode", "atomic_candidate"),
    ("1814499943626768751", "atomic_vs_episode", "atomic_candidate"),
    ("1666408208787963905", "atomic_vs_episode", "atomic_candidate"),
    ("1671610384808042500", "atomic_vs_episode", "atomic_candidate"),
    ("1649387184980459520", "atomic_vs_episode", "atomic_candidate"),
    # Atomic vs Episode: intended parent-episode side.
    ("1649437397254381569", "atomic_vs_episode", "episode_counterexample"),
    ("1666401609130057731", "atomic_vs_episode", "episode_counterexample"),
    ("1814507342626803970", "atomic_vs_episode", "episode_counterexample"),
    ("1768584220400931287", "atomic_vs_episode", "episode_counterexample"),
    ("1666389457732517890", "atomic_vs_episode", "episode_counterexample"),
    # Episode vs Storyline: intended episode-discriminator side.
    ("1814531547237695925", "episode_vs_storyline", "episode_candidate"),
    ("1671609027732594691", "episode_vs_storyline", "episode_candidate"),
    ("1768533840169996752", "episode_vs_storyline", "episode_candidate"),
    ("1726260420707799381", "episode_vs_storyline", "episode_candidate"),
    ("1814494522723778968", "episode_vs_storyline", "episode_candidate"),
    # Episode vs Storyline: intended broad-storyline side.
    ("1666379402362404865", "episode_vs_storyline", "storyline_candidate"),
    ("1666559922392162309", "episode_vs_storyline", "storyline_candidate"),
    ("1649823706661769217", "episode_vs_storyline", "storyline_candidate"),
    ("1726774338849046881", "episode_vs_storyline", "storyline_candidate"),
    ("1815161347530727622", "episode_vs_storyline", "storyline_candidate"),
    # Storyline vs None / open scope.
    ("1815066342078480751", "storyline_vs_none", "entity_or_open_scope"),
    ("1732408071316775327", "storyline_vs_none", "entity_or_open_scope"),
    ("1666604803193991170", "storyline_vs_none", "entity_or_open_scope"),
    ("1815051354085183547", "storyline_vs_none", "hard_scope"),
    ("1719765017350787074", "storyline_vs_none", "hard_scope"),
    ("1815074007185572120", "storyline_vs_none", "entity_only"),
    # Multi-event / ambiguous risk.
    ("1768534665302868349", "multi_event_or_ambiguous", "multi_or_low_context"),
    ("1768636214117113995", "multi_event_or_ambiguous", "multi_or_low_context"),
    ("1671615038011105280", "multi_event_or_ambiguous", "multi_or_low_context"),
    ("1719393544048099457", "multi_event_or_ambiguous", "low_context"),
]

LABELS = [
    "atomic_exact",
    "episode_only",
    "storyline_only",
    "multi_event",
    "ambiguous",
    "none",
]
CONFIDENCE = ["high", "medium", "low"]
REASON_CODES = [
    "event_proposition_present",
    "entity_mention_only",
    "episode_discriminator_present",
    "episode_discriminator_missing",
    "atomic_minimum_sufficient",
    "atomic_discriminator_missing",
    "deletion_test_retreat",
    "multi_event_parallel",
    "insufficient_context",
    "scope_outside_registry",
    "other",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def collect_seen(annotation_root: Path, output_root: Path) -> tuple[set[str], set[str], list[dict]]:
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    ledger = []
    text_cols = [
        "text",
        "post_text",
        "tweet_text",
        "text_raw",
        "text_clean",
        "text_normalized",
        "mention_text",
    ]
    id_cols = ["tweet_id", "source_tweet_id", "target_tweet_id"]
    for path in annotation_root.rglob("*"):
        if not path.is_file():
            continue
        if output_root in path.parents:
            continue
        if path.suffix.lower() not in {".csv", ".jsonl"}:
            continue
        source_ids = set()
        source_hashes = set()
        try:
            if path.suffix.lower() == ".csv":
                rows = read_csv(path)
                for row in rows:
                    for col in id_cols:
                        value = (row.get(col) or "").strip()
                        if value:
                            source_ids.add(value)
                    for col in text_cols:
                        value = row.get(col)
                        if value:
                            source_hashes.add(text_hash(value))
            else:
                for row in load_jsonl(path):
                    for col in id_cols:
                        value = row.get(col)
                        if value:
                            source_ids.add(str(value))
                    for col in text_cols:
                        value = row.get(col)
                        if value:
                            source_hashes.add(text_hash(str(value)))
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


def contains_any(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    return any(p.lower() in low for p in patterns)


def word_any(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in patterns)


def infer_candidates(row: dict) -> list[dict]:
    text = row.get("text_clean") or row.get("text_raw") or ""
    low = text.lower()
    sl = row.get("canonical_storyline_id") or row.get("primary_storyline_id") or ""
    q = row.get("canonical_query_id") or row.get("primary_query_id") or ""
    hard = row.get("is_hard_pool_source") is True or str(row.get("is_hard_pool_source")).lower() == "true" or sl == "HARD_POOL"
    out = []

    atomic_terms = [
        r"\bpenalty\b", r"\bgoal\b", r"\bscored\b", r"\bsave\b", r"\bred card\b",
        r"\bcontent update\b", r"\bfalcon\b", r"\bchannel file\b", r"\bworkaround\b",
        r"\bprice\b", r"\bvisionos\b", r"\bpre[- ]?order\b", r"\bsdk\b",
        r"\bbooster\b", r"\bupper stage\b", r"\bsecond stage\b", r"\bship\b",
        r"\bpayload\b", r"\bpropellant\b", r"\bpolitical agreement\b",
        r"\bparliament\b", r"\bcouncil\b", r"\bentry into force\b",
    ]
    episode_terms = [
        "hat-trick", "hattrick", "final", "semi-final", "semifinal", "quarter-final",
        "round of 16", "match", "outage", "recovery", "airlines", "flight test",
        "ift1", "ift2", "ift3", "launch", "rollout", "preorder", "pre-order",
        "trilogue", "ai act", "legislation", "regulation",
    ]
    entity_terms = [
        "vision pro", "apple headset", "meta quest", "quest 3", "hololens",
        "crowdstrike", "microsoft", "azure", "starship", "eu ai act",
        "ai regulation", "argentina", "messi", "mbappe",
    ]
    multi_terms = [
        "and", "both", "as well as", "twice", "two goals", "first and second",
        "booster and ship", "ift1 and ift2", "2022 and 2026",
        "political agreement and parliament",
    ]

    # Private strata are sampling intentions, not Gold labels.
    if word_any(text, atomic_terms) and not hard:
        if contains_any(low, ["hat-trick", "hattrick", "whole match", "the game", "the match", "overall"]):
            out.append({"stratum": "atomic_vs_episode", "subtarget": "episode_counterexample", "score": 7})
        else:
            out.append({"stratum": "atomic_vs_episode", "subtarget": "atomic_candidate", "score": 8})
    if contains_any(low, episode_terms) and not word_any(text, atomic_terms) and not hard:
        out.append({"stratum": "atomic_vs_episode", "subtarget": "episode_counterexample", "score": 6})

    if not hard and contains_any(low, episode_terms):
        out.append({"stratum": "episode_vs_storyline", "subtarget": "episode_candidate", "score": 7})
    if not hard and contains_any(low, entity_terms) and not contains_any(low, episode_terms):
        out.append({"stratum": "episode_vs_storyline", "subtarget": "storyline_candidate", "score": 6})

    if hard or (sl == "HARD_POOL"):
        if contains_any(low, entity_terms) and contains_any(low, ["compare", "vs", "versus", "regulation", "policy", "quest", "azure", "future", "prediction"]):
            out.append({"stratum": "storyline_vs_none", "subtarget": "entity_or_open_scope", "score": 9})
        else:
            out.append({"stratum": "storyline_vs_none", "subtarget": "hard_scope", "score": 6})
    elif contains_any(low, entity_terms) and not contains_any(low, episode_terms):
        out.append({"stratum": "storyline_vs_none", "subtarget": "entity_only", "score": 5})

    if contains_any(low, multi_terms) and (word_any(text, atomic_terms) or contains_any(low, episode_terms)):
        out.append({"stratum": "multi_event_or_ambiguous", "subtarget": "multi_or_low_context", "score": 7})
    if len(text.split()) < 14 and contains_any(low, entity_terms):
        out.append({"stratum": "multi_event_or_ambiguous", "subtarget": "low_context", "score": 6})

    if not out:
        out.append({"stratum": "reserve", "subtarget": "general", "score": 1})
    return out


def pick_samples(rows: list[dict], seen_ids: set[str], seen_hashes: set[str]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    eligible = []
    excluded = []
    for row in rows:
        tid = str(row.get("tweet_id") or "")
        text = row.get("text_clean") or row.get("text_raw") or ""
        h = text_hash(text)
        reason = []
        if not tid:
            reason.append("missing_tweet_id")
        if tid in seen_ids:
            reason.append("seen_tweet_id")
        if h in seen_hashes:
            reason.append("seen_text_hash")
        if not norm_text(text):
            reason.append("empty_text")
        if reason:
            excluded.append({
                "tweet_id": tid,
                "text_hash": h,
                "canonical_storyline_id": row.get("canonical_storyline_id", ""),
                "canonical_query_id": row.get("canonical_query_id", ""),
                "exclusion_reason": "|".join(reason),
            })
            continue
        cands = infer_candidates(row)
        best = sorted(cands, key=lambda c: c["score"], reverse=True)[0]
        eligible.append({**row, **best, "text_hash": h, "random_tie_breaker": rng.random()})

    targets = {
        "atomic_vs_episode": 10,
        "episode_vs_storyline": 10,
        "storyline_vs_none": 6,
        "multi_event_or_ambiguous": 4,
    }
    subtargets = {
        "atomic_vs_episode": Counter({"atomic_candidate": 5, "episode_counterexample": 5}),
        "episode_vs_storyline": Counter({"episode_candidate": 5, "storyline_candidate": 5}),
        "storyline_vs_none": Counter({"entity_or_open_scope": 3, "hard_scope": 2, "entity_only": 1}),
        "multi_event_or_ambiguous": Counter({"multi_or_low_context": 3, "low_context": 1}),
    }
    selected = []
    used_tid = set()
    used_hash = set()
    used_storyline = Counter()
    eligible_by_id = {str(row.get("tweet_id") or ""): row for row in eligible}

    curated_missing = []
    for tweet_id, stratum, subtarget in CURATED_BRIDGE_IDS:
        row = eligible_by_id.get(tweet_id)
        if not row:
            curated_missing.append(tweet_id)
            continue
        tid = str(row.get("tweet_id") or "")
        h = row["text_hash"]
        if tid in used_tid or h in used_hash:
            continue
        selected.append({**row, "stratum": stratum, "subtarget": subtarget, "score": 100})
        used_tid.add(tid)
        used_hash.add(h)
        used_storyline[row.get("canonical_storyline_id", "")] += 1

    pool_by_stratum = defaultdict(list)
    for row in eligible:
        if row["stratum"] in targets:
            pool_by_stratum[row["stratum"]].append(row)
    for values in pool_by_stratum.values():
        values.sort(key=lambda r: (-int(r.get("score", 0)), used_storyline[r.get("canonical_storyline_id", "")], r["random_tie_breaker"]))

    def take(stratum: str, subtarget: str | None = None) -> bool:
        pool = pool_by_stratum[stratum]
        for row in sorted(pool, key=lambda r: (
            r.get("subtarget") != subtarget if subtarget else False,
            used_storyline[r.get("canonical_storyline_id", "")],
            r["random_tie_breaker"],
        )):
            tid = str(row.get("tweet_id") or "")
            h = row["text_hash"]
            if tid in used_tid or h in used_hash:
                continue
            if subtarget and row.get("subtarget") != subtarget:
                continue
            selected.append(row)
            used_tid.add(tid)
            used_hash.add(h)
            used_storyline[row.get("canonical_storyline_id", "")] += 1
            return True
        return False

    for stratum, sub_counter in subtargets.items():
        for subtarget, count in sub_counter.items():
            while sum(1 for row in selected if row["stratum"] == stratum and row["subtarget"] == subtarget) < count:
                if not take(stratum, subtarget):
                    break

    # Fill any shortage from the same stratum first, then reserves.
    for stratum, count in targets.items():
        while sum(1 for row in selected if row["stratum"] == stratum) < count:
            if not take(stratum, None):
                raise RuntimeError(f"Insufficient candidates for {stratum}")

    if curated_missing:
        for tweet_id in curated_missing:
            excluded.append({
                "tweet_id": tweet_id,
                "text_hash": "",
                "canonical_storyline_id": "",
                "canonical_query_id": "",
                "exclusion_reason": "curated_candidate_not_eligible_or_seen",
            })

    return selected[:30], excluded


def eligible_storyline_counts(rows: list[dict], seen_ids: set[str], seen_hashes: set[str]) -> tuple[Counter, Counter, Counter]:
    raw = Counter()
    seen = Counter()
    eligible = Counter()
    for row in rows:
        sl = row.get("canonical_storyline_id") or row.get("primary_storyline_id") or ""
        raw[sl] += 1
        text = row.get("text_clean") or row.get("text_raw") or ""
        tid = str(row.get("tweet_id") or "")
        h = text_hash(text)
        if tid in seen_ids or h in seen_hashes:
            seen[sl] += 1
        else:
            eligible[sl] += 1
    return raw, seen, eligible


def public_registry() -> dict:
    pilot_storylines = read_csv(PILOT_CARDS / "storylines.csv")
    pilot_episodes = read_csv(PILOT_CARDS / "episodes.csv")
    pilot_atoms = read_csv(PILOT_CARDS / "atomic_events.csv")
    exp_storylines = read_csv(FROZEN / "storylines_v3_2_frozen.csv")
    exp_episodes = read_csv(FROZEN / "episodes_v3_2_frozen.csv")
    exp_atoms = read_csv(FROZEN / "atomic_events_v3_2_frozen.csv")

    story_alias = {
        "SL22_ARGENTINA_QATAR_2022": "SL22_QATAR",
        "SL26_ARGENTINA_WC_2026": "SL26_USA",
    }
    storylines = []
    for row in pilot_storylines:
        storylines.append({
            "storyline_id": story_alias.get(row["storyline_id"], row["storyline_id"]),
            "source_storyline_id": row["storyline_id"],
            "storyline_name": row.get("storyline_name", ""),
            "description": row.get("description", ""),
            "time_span": row.get("time_span", ""),
            "version": "v0.1-pilot",
        })
    for row in exp_storylines:
        storylines.append({
            "storyline_id": row["storyline_id"],
            "storyline_name": row.get("storyline_name", ""),
            "description": row.get("description", ""),
            "density_type": row.get("density_type", ""),
            "version": "event_card_v3.2",
        })

    episodes = []
    for row in pilot_episodes:
        episodes.append({
            "episode_id": row["episode_id"],
            "storyline_id": story_alias.get(row["storyline_id"], row["storyline_id"]),
            "episode_title": row.get("episode_title", ""),
            "event_date": row.get("match_date", ""),
            "teams_or_scope": row.get("teams", ""),
            "result_or_summary": row.get("result", ""),
            "boundary_note": row.get("boundary_note", ""),
            "version": "v0.1-pilot",
        })
    for row in exp_episodes:
        episodes.append({
            "episode_id": row["episode_id"],
            "storyline_id": row["storyline_id"],
            "episode_title": row.get("episode_title", ""),
            "event_date": row.get("canonical_event_date", ""),
            "teams_or_scope": "",
            "result_or_summary": row.get("review_reason", ""),
            "boundary_note": row.get("boundary_note", ""),
            "accepts_stage_unresolved_loss_mentions": row.get("accepts_stage_unresolved_loss_mentions", ""),
            "version": "event_card_v3.2",
        })

    atomic_events = []
    for row in pilot_atoms:
        atomic_events.append({
            "atomic_event_id": row["atomic_event_id"],
            "episode_id": row["episode_id"],
            "storyline_id": story_alias.get(row["storyline_id"], row["storyline_id"]),
            "event_type": row.get("event_type", ""),
            "canonical_summary": row.get("canonical_summary", ""),
            "event_time": row.get("event_time", ""),
            "participants": row.get("participants", ""),
            "result_state": row.get("result_state", ""),
            "boundary_note": row.get("boundary_note", ""),
            "status": "active",
            "stable_metric_eligible": "true",
            "version": "v0.1-pilot",
        })
    for row in exp_atoms:
        if row.get("v3_status") == "demoted":
            continue
        atomic_events.append({
            "atomic_event_id": row["atomic_event_id"],
            "episode_id": row["episode_id"],
            "storyline_id": row["storyline_id"],
            "event_type": row.get("event_type", ""),
            "canonical_summary": row.get("canonical_summary", ""),
            "event_time": row.get("canonical_event_date", ""),
            "participants": "",
            "result_state": "",
            "boundary_note": row.get("boundary_clarification_v3_1") or row.get("review_reason", ""),
            "status": row.get("v3_status", ""),
            "stable_metric_eligible": row.get("stable_metric_eligible", ""),
            "generic_fallback_policy": row.get("generic_fallback_policy", ""),
            "version": "event_card_v3.2",
        })

    return {
        "version": "bridge_public_registry_reference_v1.1",
        "event_card_registry": json.loads((FROZEN / "event_card_registry_6storyline_v1.0_frozen.json").read_text(encoding="utf-8")),
        "storylines": storylines,
        "episodes": episodes,
        "atomic_events": atomic_events,
    }


def write_reviewer_package(root: Path, reviewer: str, shared_files: list[Path], reviewer_csv: Path) -> Path:
    pkg_root = root / f"Bridge_30_Reviewer_{reviewer}"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    (pkg_root / "shared").mkdir(parents=True)
    (pkg_root / f"reviewer_{reviewer}").mkdir(parents=True)
    for file in shared_files:
        shutil.copy2(file, pkg_root / "shared" / file.name)
    shutil.copy2(reviewer_csv, pkg_root / f"reviewer_{reviewer}" / reviewer_csv.name)
    zip_path = root / f"Bridge_30_Reviewer_{reviewer}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in pkg_root.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(pkg_root.parent))
    return zip_path


def main() -> None:
    for sub in ["public_protocol", "master", "reviewer_distribution", "private"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    canonical_rows = load_jsonl(CANONICAL)
    seen_ids, seen_hashes, ledger_rows = collect_seen(ROOT / "annotation", OUT)
    raw_story_counts, seen_story_counts, eligible_story_counts_map = eligible_storyline_counts(canonical_rows, seen_ids, seen_hashes)
    selected, excluded_rows = pick_samples(canonical_rows, seen_ids, seen_hashes)

    selected.sort(key=lambda r: (r["stratum"], r["subtarget"], r.get("canonical_storyline_id", ""), r["random_tie_breaker"]))
    for idx, row in enumerate(selected, 1):
        row["bridge_sample_id"] = f"BRG30_{idx:03d}"

    master_fields = [
        "bridge_sample_id", "tweet_id", "text", "created_at", "media_present", "url", "author_handle",
        "canonical_storyline_id", "canonical_query_id", "source_storyline_ids", "source_query_ids",
        "intended_boundary_family", "intended_subtarget", "text_hash",
    ]
    master_rows = []
    private_rows = []
    for row in selected:
        text = row.get("text_clean") or row.get("text_raw") or ""
        base = {
            "bridge_sample_id": row["bridge_sample_id"],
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
            "intended_boundary_family": row["stratum"],
            "intended_subtarget": row["subtarget"],
            "text_hash": row["text_hash"],
        }
        master_rows.append(base)
        private_rows.append({
            **base,
            "sampling_score": row.get("score", ""),
            "query_level_hint": row.get("query_level_hint", ""),
            "is_hard_pool_source": row.get("is_hard_pool_source", ""),
            "source_paths": json.dumps(row.get("source_paths", []), ensure_ascii=False),
            "raw_record_hash": row.get("raw_record_hash", ""),
        })

    master_csv = OUT / "master" / "bridge_calibration_30_master.csv"
    write_csv(master_csv, master_rows, master_fields)

    reviewer_fields = [
        "bridge_sample_id", "text", "created_at", "media_present",
        "reviewer_label", "selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids",
        "evidence_span", "review_confidence", "primary_reason_code", "systematic_rule_defect", "review_notes",
    ]
    reviewer_rows = []
    for row in master_rows:
        reviewer_rows.append({
            "bridge_sample_id": row["bridge_sample_id"],
            "text": row["text"],
            "created_at": row["created_at"],
            "media_present": row["media_present"],
            "reviewer_label": "",
            "selected_storyline_ids": "",
            "selected_episode_ids": "",
            "selected_atomic_ids": "",
            "evidence_span": "",
            "review_confidence": "",
            "primary_reason_code": "",
            "systematic_rule_defect": "",
            "review_notes": "",
        })
    reviewer_a_csv = OUT / "reviewer_distribution" / "bridge_calibration_30_reviewer_A.csv"
    reviewer_b_csv = OUT / "reviewer_distribution" / "bridge_calibration_30_reviewer_B.csv"
    write_csv(reviewer_a_csv, reviewer_rows, reviewer_fields)
    write_csv(reviewer_b_csv, reviewer_rows, reviewer_fields)

    write_csv(OUT / "private" / "bridge_sampling_strata_private.csv", private_rows, list(private_rows[0].keys()))
    write_csv(OUT / "private" / "exclusion_ledger.csv", ledger_rows, ["source_path", "tweet_id_count", "text_hash_count", "status", "note"])
    write_csv(OUT / "private" / "canonical_excluded_candidates.csv", excluded_rows[:5000], ["tweet_id", "text_hash", "canonical_storyline_id", "canonical_query_id", "exclusion_reason"])

    phase2_rows = read_csv(WORK / "phase2_root_cause" / "diagnostic_phase2_root_cause_completed.csv")
    watchlist = [r for r in phase2_rows if r.get("factorized_representation_preferred") == "true"]
    watch_fields = [
        "diagnostic_id", "boundary_family", "final_root_cause", "expert_label",
        "expert_event_ids", "protocol_v1_1_rule_implication", "post_text",
    ]
    write_csv(OUT / "private" / "factorization_watchlist_private.csv", watchlist, watch_fields)

    shutil.copy2(PROTO / "protocol" / "annotation_protocol_v1_1_final.md", OUT / "public_protocol" / "annotation_protocol_v1_1_final.md")
    shutil.copy2(FROZEN / "IFT2_generic_loss_fallback_policy.md", OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md")
    registry_path = OUT / "public_protocol" / "frozen_registry_reference.json"
    registry_path.write_text(json.dumps(public_registry(), ensure_ascii=False, indent=2), encoding="utf-8")
    instructions_path = OUT / "public_protocol" / "bridge_annotation_instructions.md"
    instructions_path.write_text(
        "\n".join([
            "# Bridge Calibration 30 Annotation Instructions",
            "",
            "This is a 30-row bridge calibration for Protocol v1.1. Work independently and do not use external search, social-media context, images, URLs, AI systems, or other annotators.",
            "",
            "Use only the post text, `created_at`, `media_present`, Protocol v1.1, and the frozen registry reference.",
            "",
            "Fill every row. Do not modify sample order, text, timestamps, or field names.",
            "",
            "Allowed `reviewer_label` values:",
            "",
            *[f"- `{label}`" for label in LABELS],
            "",
            "Allowed `review_confidence` values:",
            "",
            *[f"- `{value}`" for value in CONFIDENCE],
            "",
            "Allowed `primary_reason_code` values:",
            "",
            *[f"- `{value}`" for value in REASON_CODES],
            "",
            "`systematic_rule_defect` must be `true` or `false`. Mark `true` only when the protocol or Event Card makes stable annotation impossible across cases, not because a single post is difficult.",
            "",
            "Save completed files as:",
            "",
            "- `bridge_calibration_30_reviewer_A_completed.csv`",
            "- `bridge_calibration_30_reviewer_B_completed.csv`",
            "",
        ]),
        encoding="utf-8",
    )

    shared_files = [
        OUT / "public_protocol" / "annotation_protocol_v1_1_final.md",
        OUT / "public_protocol" / "bridge_annotation_instructions.md",
        registry_path,
        OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md",
    ]
    zip_a = write_reviewer_package(OUT / "reviewer_distribution", "A", shared_files, reviewer_a_csv)
    zip_b = write_reviewer_package(OUT / "reviewer_distribution", "B", shared_files, reviewer_b_csv)

    strata_counts = Counter(row["intended_boundary_family"] for row in private_rows)
    sub_counts = Counter((row["intended_boundary_family"], row["intended_subtarget"]) for row in private_rows)
    story_counts = Counter(row["canonical_storyline_id"] for row in private_rows)
    report = OUT / "bridge_preparation_report.md"
    report.write_text(
        "\n".join([
            "# Bridge Calibration 30 Preparation Report",
            "",
            "## Status",
            "",
            "Bridge Calibration 30 package is prepared for independent double annotation under Protocol v1.1.",
            "",
            "## Sampling",
            "",
            f"- random_seed: `{SEED}`",
            f"- canonical_input_records: {len(canonical_rows)}",
            f"- seen_tweet_ids_excluded: {len(seen_ids)}",
            f"- seen_text_hashes_excluded: {len(seen_hashes)}",
            "- Event Card v3.2 remains frozen.",
            "- Sampling strata are private and not included in reviewer packages.",
            "",
            "## Intended Boundary Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(strata_counts.items())],
            "",
            "## Intended Subtarget Counts",
            "",
            *[f"- {k[0]} / {k[1]}: {v}" for k, v in sorted(sub_counts.items())],
            "",
            "## Canonical Storyline Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(story_counts.items())],
            "",
            "## Eligible Pool by Storyline After Exclusions",
            "",
            *[
                f"- {k}: raw={raw_story_counts[k]}, excluded_seen={seen_story_counts[k]}, eligible={eligible_story_counts_map[k]}"
                for k in sorted(raw_story_counts)
            ],
            "",
            "Strict exclusions leave no unseen eligible posts for `SL22_QATAR`, `SL26_USA`, or `SL24_EU_AI_ACT`; therefore Bridge 30 does not force those Storylines into the sample.",
            "",
            "## Reviewer Packages",
            "",
            f"- Reviewer A: `{zip_a}`",
            f"- Reviewer B: `{zip_b}`",
            "",
        ]),
        encoding="utf-8",
    )

    manifest_path = OUT / "private" / "bridge_manifest.json"
    output_files = [p for p in OUT.rglob("*") if p.is_file() and p != manifest_path]
    manifest = {
        "version": "bridge_calibration_30_v1.1",
        "status": "frozen_before_bridge_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": sha256_file(CANONICAL),
        "protocol_version": "v1.1",
        "event_card_version": "v3.2_frozen",
        "sample_count": len(selected),
        "intended_boundary_counts": dict(strata_counts),
        "eligible_pool_by_storyline": {
            k: {
                "raw": raw_story_counts[k],
                "excluded_seen": seen_story_counts[k],
                "eligible": eligible_story_counts_map[k],
            }
            for k in sorted(raw_story_counts)
        },
        "reviewer_visible_private_fields": "none",
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "sample_count": len(selected),
        "intended_boundary_counts": dict(strata_counts),
        "storyline_counts": dict(story_counts),
        "reviewer_A_zip": str(zip_a),
        "reviewer_B_zip": str(zip_b),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
