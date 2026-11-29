from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
DRAFT_ROOT = ROOT / "annotation" / "event_cards_expansion_draft"
V3_DIR = DRAFT_ROOT / "06_event_card_v3_draft"
FINAL_DIR = DRAFT_ROOT / "05_round_B_finalization"
ADJ_DIR = DRAFT_ROOT / "04_round_B_adjudication"
CANONICAL_JSONL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
OUT_DIR = DRAFT_ROOT / "07_formal_round_C_package"
SHARED_DIR = OUT_DIR / "shared"
PRIVATE_DIR = OUT_DIR / "private"
REVIEWER_A_DIR = OUT_DIR / "reviewer_A"
REVIEWER_B_DIR = OUT_DIR / "reviewer_B"

SEED = 20260721
LABELS = [
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
]
CONFIDENCE = ["high", "medium", "low"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_space(text: str, limit: int | None = None) -> str:
    text = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if limit and len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def event_card_summary(card: dict[str, str]) -> str:
    if card["event_level"] == "atomic_event":
        parts = [
            card.get("canonical_summary", ""),
            f"Event time: {card.get('event_time', '')}" if card.get("event_time") else "",
            f"Participants: {card.get('participants', '')}" if card.get("participants") else "",
            f"Result/state: {card.get('result_state', '')}" if card.get("result_state") else "",
        ]
    else:
        parts = [
            card.get("episode_title", ""),
            f"Date/stage: {card.get('canonical_event_date', '')}" if card.get("canonical_event_date") else "",
            f"Boundary: {card.get('boundary_note', '')}" if card.get("boundary_note") else "",
        ]
    return normalize_space(" | ".join(p for p in parts if p), 500)


def build_cards() -> dict[str, dict[str, str]]:
    episodes = read_csv(V3_DIR / "episodes_v3_draft.csv")
    atomics = read_csv(V3_DIR / "atomic_events_v3_draft.csv")
    cards: dict[str, dict[str, str]] = {}
    for row in episodes:
        eid = row["episode_id"]
        card = dict(row)
        card["event_id"] = eid
        card["event_level"] = "episode"
        card["parent_id"] = row["storyline_id"]
        card["diagnostic_only"] = "false"
        card["stable_boundary_metric"] = "true"
        cards[eid] = card
    for row in atomics:
        if row["retained_as_target"].lower() != "true":
            continue
        eid = row["atomic_event_id"]
        card = dict(row)
        card["event_id"] = eid
        card["event_level"] = "atomic_event"
        card["parent_id"] = row["episode_id"]
        card["diagnostic_only"] = "true" if row["v3_status"] == "sparse_but_usable" else "false"
        card["stable_boundary_metric"] = "false" if row["v3_status"] == "sparse_but_usable" else "true"
        cards[eid] = card
    return cards


def shared_parent(cards: dict[str, dict[str, str]], a: str, b: str) -> str:
    ca, cb = cards[a], cards[b]
    if ca["event_level"] == "atomic_event" and cb["event_level"] == "atomic_event":
        if ca["episode_id"] == cb["episode_id"]:
            return ca["episode_id"]
        if ca["storyline_id"] == cb["storyline_id"]:
            return ca["storyline_id"]
    if ca["event_level"] == "atomic_event" and cb["event_level"] == "episode":
        if ca["episode_id"] == cb["episode_id"]:
            return cb["episode_id"]
        if ca["storyline_id"] == cb["storyline_id"]:
            return ca["storyline_id"]
    if ca["event_level"] == "episode" and cb["event_level"] == "atomic_event":
        if cb["episode_id"] == ca["episode_id"]:
            return ca["episode_id"]
        if ca["storyline_id"] == cb["storyline_id"]:
            return ca["storyline_id"]
    if ca["event_level"] == "episode" and cb["event_level"] == "episode":
        if ca["storyline_id"] == cb["storyline_id"]:
            return ca["storyline_id"]
    return "NONE"


def index_final_labels(rows: list[dict[str, str]], excluded_tweets: set[str]):
    by_event_label: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_event: dict[str, list[dict[str, str]]] = defaultdict(list)
    exact_by_tweet: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["tweet_id"] in excluded_tweets:
            continue
        by_event_label[(row["event_id"], row["final_label"])].append(row)
        by_event[row["event_id"]].append(row)
        if row["final_label"] == "exact_candidate_support":
            exact_by_tweet[row["tweet_id"]].add(row["event_id"])
    return by_event_label, by_event, exact_by_tweet


def select_training_examples(adjudicated_rows: list[dict[str, str]], rng: random.Random) -> tuple[list[dict[str, str]], set[str]]:
    label_map = {
        "exact_candidate_support": "supports_candidate_A",
        "parent_level_only_support": "supports_shared_parent_only",
        "background_mention": "supports_neither",
        "out_of_scope": "supports_neither",
        "noise": "insufficient_context",
    }
    selected = []
    used = set()
    by_label = defaultdict(list)
    for row in adjudicated_rows:
        by_label[row["adjudicated_label"]].append(row)
    for source_label, round_c_label in label_map.items():
        pool = by_label.get(source_label, [])[:]
        rng.shuffle(pool)
        for row in pool[:3]:
            selected.append(
                {
                    "example_id": f"RCE_{len(selected)+1:03d}",
                    "source_round_B_label": source_label,
                    "mapped_round_C_label": round_c_label,
                    "event_id": row["event_id"],
                    "text_clean": normalize_space(row["text_clean"], 600),
                    "explanation": row["adjudication_reason"],
                }
            )
            used.add(row["tweet_id"])
    return selected, used


class Sampler:
    def __init__(self, rows: list[dict[str, str]], cards: dict[str, dict[str, str]], excluded_tweets: set[str], rng: random.Random):
        self.rows = rows
        self.cards = cards
        self.rng = rng
        self.used_tweets = set(excluded_tweets)
        self.by_event_label, self.by_event, self.exact_by_tweet = index_final_labels(rows, excluded_tweets)
        for key in self.by_event_label:
            self.rng.shuffle(self.by_event_label[key])
        for key in self.by_event:
            self.rng.shuffle(self.by_event[key])

    def take_from_pool(self, pool: list[dict[str, str]], n: int, allow_reuse: bool = False) -> list[dict[str, str]]:
        selected = []
        for row in pool:
            if len(selected) >= n:
                break
            if (not allow_reuse) and row["tweet_id"] in self.used_tweets:
                continue
            selected.append(row)
            self.used_tweets.add(row["tweet_id"])
        return selected

    def exact(self, event_id: str, n: int, allow_reuse: bool = False):
        return self.take_from_pool(self.by_event_label.get((event_id, "exact_candidate_support"), []), n, allow_reuse)

    def parent_level(self, event_id: str, n: int, allow_reuse: bool = False):
        return self.take_from_pool(self.by_event_label.get((event_id, "parent_level_only_support"), []), n, allow_reuse)

    def out_or_background(self, event_id: str, n: int, allow_reuse: bool = False):
        pool = []
        for label in ["background_mention", "out_of_scope", "noise"]:
            pool.extend(self.by_event_label.get((event_id, label), []))
        self.rng.shuffle(pool)
        return self.take_from_pool(pool, n, allow_reuse)

    def parent_exact(self, parent_id: str, n: int, allow_reuse: bool = False):
        if parent_id in self.cards:
            return self.exact(parent_id, n, allow_reuse)
        return []

    def both_exact(self, a: str, b: str, n: int, allow_reuse: bool = False):
        tweets = []
        for tweet_id, events in self.exact_by_tweet.items():
            if a in events and b in events:
                for row in self.rows:
                    if row["tweet_id"] == tweet_id and row["event_id"] == a and row["final_label"] == "exact_candidate_support":
                        tweets.append(row)
                        break
        self.rng.shuffle(tweets)
        return self.take_from_pool(tweets, n, allow_reuse)


def expected_label_for_source(source_type: str, displayed_side: str) -> str:
    if source_type == "A_exact":
        return "supports_candidate_A" if displayed_side == "as_A" else "supports_candidate_B"
    if source_type == "B_exact":
        return "supports_candidate_B" if displayed_side == "as_A" else "supports_candidate_A"
    if source_type == "both_exact":
        return "supports_both"
    if source_type == "shared_parent":
        return "supports_shared_parent_only"
    if source_type == "neither":
        return "supports_neither"
    if source_type == "insufficient":
        return "insufficient_context"
    return ""


def build_round_c_rows(cards: dict[str, dict[str, str]], rng: random.Random, training_excluded: set[str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    final_rows = read_csv(FINAL_DIR / "round_B_final_labels.csv")
    sampler = Sampler(final_rows, cards, training_excluded, rng)
    canonical_rows = load_jsonl(CANONICAL_JSONL)
    hard_pool = [r for r in canonical_rows if r.get("is_hard_pool_source") or r.get("canonical_storyline_id") == "HARD_POOL"]
    rng.shuffle(hard_pool)

    specs = []
    same_atomic = [
        ("AE31_01_FALCON_UPDATE_RELEASED", "AE31_02_WINDOWS_HOSTS_BSOD_LOOP", 6, "same_episode_atomic_conflict", "Falcon update vs Windows failure"),
        ("AE31_05B_MICROSOFT_RECOVERY_GUIDANCE", "AE31_07_ROOT_CAUSE_PUBLISHED", 6, "same_episode_atomic_conflict", "Microsoft recovery guidance vs root-cause publication"),
        ("AE33_01_IFT1_LIFTOFF", "AE33_02_IFT1_VEHICLE_LOSS", 6, "same_episode_atomic_conflict", "IFT1 liftoff vs vehicle loss"),
        ("AE33_03_IFT2_HOT_STAGING", "AE33_04A_IFT2_SUPER_HEAVY_LOSS", 6, "same_episode_atomic_conflict", "IFT2 hot staging vs booster loss"),
        ("AE33_03_IFT2_HOT_STAGING", "AE33_04B_IFT2_SHIP_LOSS", 6, "same_episode_atomic_conflict", "IFT2 hot staging vs ship loss"),
        ("AE33_04A_IFT2_SUPER_HEAVY_LOSS", "AE33_04B_IFT2_SHIP_LOSS", 6, "same_episode_atomic_conflict", "IFT2 booster loss vs ship loss"),
    ]
    specs.extend(same_atomic)
    specs.extend([
        ("AE31_05B_MICROSOFT_RECOVERY_GUIDANCE", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", 4, "atomic_parent_episode_conflict", "Sparse Atomic vs parent Episode"),
        ("AE31_07_ROOT_CAUSE_PUBLISHED", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", 4, "atomic_parent_episode_conflict", "Root cause Atomic vs parent Episode"),
        ("AE33_04A_IFT2_SUPER_HEAVY_LOSS", "EP33_02_STARSHIP_IFT2", 4, "atomic_parent_episode_conflict", "Booster loss Atomic vs IFT2 Episode"),
        ("AE33_04B_IFT2_SHIP_LOSS", "EP33_02_STARSHIP_IFT2", 4, "atomic_parent_episode_conflict", "Ship loss Atomic vs IFT2 Episode"),
    ])
    specs.extend([
        ("EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", 3, "same_storyline_episode_conflict", "CrowdStrike initial outage vs recovery"),
        ("EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION", "EP31_03_PUBLIC_SERVICES_AND_OPERATIONS", 3, "same_storyline_episode_conflict", "Airlines/travel vs public services"),
        ("EP31_03_PUBLIC_SERVICES_AND_OPERATIONS", "EP31_04_RECOVERY_ROOT_CAUSE_AND_FIX", 3, "same_storyline_episode_conflict", "Public services vs recovery"),
        ("EP32_01_VISION_PRO_ANNOUNCEMENT", "EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION", 3, "same_storyline_episode_conflict", "Vision Pro announcement vs prelaunch availability"),
        ("EP32_02_VISION_PRO_EARLY_AVAILABILITY_DISCUSSION", "EP32_03_VISION_PRO_US_LAUNCH", 3, "same_storyline_episode_conflict", "Vision Pro prelaunch vs US launch"),
        ("EP33_01_STARSHIP_IFT1", "EP33_02_STARSHIP_IFT2", 3, "same_storyline_episode_conflict", "Starship IFT1 vs IFT2"),
        ("EP33_02_STARSHIP_IFT2", "EP33_03_STARSHIP_IFT3", 3, "same_storyline_episode_conflict", "Starship IFT2 vs IFT3"),
        ("EP33_01_STARSHIP_IFT1", "EP33_03_STARSHIP_IFT3", 3, "same_storyline_episode_conflict", "Starship IFT1 vs IFT3"),
        ("EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT", "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL", 3, "same_storyline_episode_conflict", "EU AI Act political agreement vs Parliament vote"),
        ("EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL", "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION", 3, "same_storyline_episode_conflict", "EU AI Act Parliament vs Council adoption"),
    ])
    cross_specs = [
        ("EP33_02_STARSHIP_IFT2", "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL", 4, "cross_storyline_open_scope", "Hard-pool Starship/EU policy boundary"),
        ("EP31_01_DEFECTIVE_UPDATE_AND_INITIAL_OUTAGE", "EP34_03_EU_AI_ACT_COUNCIL_ADOPTION", 4, "cross_storyline_open_scope", "Non-CrowdStrike outage and policy boundary"),
        ("EP32_03_VISION_PRO_US_LAUNCH", "EP31_02_AIRLINES_AND_TRAVEL_DISRUPTION", 4, "cross_storyline_open_scope", "Competing headset or unrelated product boundary"),
        ("EP34_01_EU_AI_ACT_POLITICAL_AGREEMENT", "EP32_01_VISION_PRO_ANNOUNCEMENT", 4, "cross_storyline_open_scope", "AI policy vs product announcement boundary"),
    ]

    hidden_rows = []
    public_rows = []

    def add_public_row(pair_id, conflict_type, note, original_a, original_b, source_row, source_type, expected_before_shuffle):
        swap = rng.random() < 0.5
        display_a, display_b = (original_b, original_a) if swap else (original_a, original_b)
        displayed_side = "as_B" if swap else "as_A"
        expected = expected_label_for_source(source_type, displayed_side)
        if expected_before_shuffle in {"supports_neither", "insufficient_context", "supports_both", "supports_shared_parent_only"}:
            expected = expected_before_shuffle
        round_c_id = f"RC_{len(public_rows)+1:04d}"
        row = {
            "round_c_id": round_c_id,
            "conflict_type": conflict_type,
            "boundary_note": note,
            "text": normalize_space(str(source_row.get("text_clean") or source_row.get("text_raw") or ""), 1200),
            "created_at": source_row.get("created_at", ""),
            "media_present": source_row.get("media_present", ""),
            "candidate_A_id": display_a,
            "candidate_A_level": cards[display_a]["event_level"],
            "candidate_A_summary": event_card_summary(cards[display_a]),
            "candidate_B_id": display_b,
            "candidate_B_level": cards[display_b]["event_level"],
            "candidate_B_summary": event_card_summary(cards[display_b]),
            "shared_parent_id": shared_parent(cards, display_a, display_b),
            "diagnostic_only": "true" if cards[display_a].get("diagnostic_only") == "true" or cards[display_b].get("diagnostic_only") == "true" else "false",
            "stable_boundary_metric": "false" if cards[display_a].get("stable_boundary_metric") == "false" or cards[display_b].get("stable_boundary_metric") == "false" else "true",
            "label_options": "|".join(LABELS),
            "confidence_options": "|".join(CONFIDENCE),
            "systematic_boundary_error_options": "true|false",
            "reviewer_label": "",
            "review_confidence": "",
            "evidence_span": "",
            "systematic_boundary_error": "",
            "review_notes": "",
        }
        public_rows.append(row)
        hidden_rows.append({
            "round_c_id": round_c_id,
            "tweet_id": source_row.get("tweet_id", ""),
            "source": source_row.get("_source", "round_B_final_labels"),
            "source_event_id": source_row.get("event_id", ""),
            "source_final_label": source_row.get("final_label", ""),
            "source_query_ids": source_row.get("source_query_ids", ""),
            "original_candidate_A_id": original_a,
            "original_candidate_B_id": original_b,
            "display_candidate_A_id": display_a,
            "display_candidate_B_id": display_b,
            "candidate_order_swapped": "true" if swap else "false",
            "expected_label_from_source": expected,
            "source_type": source_type,
            "conflict_type": conflict_type,
            "boundary_note": note,
        })

    for a, b, quota, conflict_type, note in specs:
        parent = shared_parent(cards, a, b)
        selected = []
        if conflict_type == "same_episode_atomic_conflict":
            selected += [(r, "A_exact", "") for r in sampler.exact(a, 2)]
            selected += [(r, "B_exact", "") for r in sampler.exact(b, 2)]
            selected += [(r, "shared_parent", "supports_shared_parent_only") for r in sampler.parent_level(a, 1)]
            if len(selected) < quota:
                selected += [(r, "both_exact", "supports_both") for r in sampler.both_exact(a, b, quota - len(selected))]
            if len(selected) < quota and parent in cards:
                selected += [(r, "shared_parent", "supports_shared_parent_only") for r in sampler.parent_exact(parent, quota - len(selected))]
            if len(selected) < quota:
                selected += [(r, "neither", "supports_neither") for r in sampler.out_or_background(a, quota - len(selected), allow_reuse=True)]
        elif conflict_type == "atomic_parent_episode_conflict":
            selected += [(r, "A_exact", "") for r in sampler.exact(a, 1)]
            selected += [(r, "B_exact", "") for r in sampler.exact(b, 2)]
            selected += [(r, "shared_parent", "supports_shared_parent_only") for r in sampler.parent_level(a, quota - len(selected))]
            if len(selected) < quota:
                selected += [(r, "B_exact", "") for r in sampler.exact(b, quota - len(selected), allow_reuse=True)]
        elif conflict_type == "same_storyline_episode_conflict":
            selected += [(r, "A_exact", "") for r in sampler.exact(a, 1)]
            selected += [(r, "B_exact", "") for r in sampler.exact(b, 1)]
            selected += [(r, "neither", "supports_neither") for r in sampler.out_or_background(a, quota - len(selected))]
            if len(selected) < quota:
                selected += [(r, "A_exact", "") for r in sampler.exact(a, quota - len(selected), allow_reuse=True)]
        for source_row, source_type, fixed_expected in selected[:quota]:
            add_public_row(f"{a}__VS__{b}", conflict_type, note, a, b, source_row, source_type, fixed_expected)

    hp_by_query = defaultdict(list)
    for row in hard_pool:
        qid = str(row.get("canonical_query_id") or row.get("primary_query_id") or "")
        row["_source"] = "canonical_hard_pool"
        hp_by_query[qid].append(row)
    for a, b, quota, conflict_type, note in cross_specs:
        query_hint = ""
        if "Starship" in note:
            query_hint = "QH-04"
        elif "Non-CrowdStrike" in note:
            query_hint = "QH-02_Non"
        elif "headset" in note:
            query_hint = "QH-03"
        elif "policy" in note:
            query_hint = "QH-05"
        pool = []
        for qid, rows in hp_by_query.items():
            if query_hint and qid.startswith(query_hint):
                pool.extend(rows)
        if len(pool) < quota:
            pool.extend(hard_pool)
        rng.shuffle(pool)
        added = 0
        for row in pool:
            if added >= quota:
                break
            if row.get("tweet_id") in sampler.used_tweets:
                continue
            sampler.used_tweets.add(str(row.get("tweet_id")))
            label = "insufficient_context" if len(normalize_space(str(row.get("text_clean") or ""))) < 40 else "supports_neither"
            add_public_row(f"{a}__VS__{b}", conflict_type, note, a, b, row, "neither" if label == "supports_neither" else "insufficient", label)
            added += 1

    weak_context_pool = [
        row for row in hard_pool
        if len(normalize_space(str(row.get("text_clean") or row.get("text_raw") or ""))) < 90
    ]
    rng.shuffle(weak_context_pool)
    added = 0
    for row in weak_context_pool:
        if added >= 2:
            break
        if row.get("tweet_id") in sampler.used_tweets:
            continue
        sampler.used_tweets.add(str(row.get("tweet_id")))
        add_public_row(
            "EP33_02_STARSHIP_IFT2__VS__EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL",
            "cross_storyline_open_scope",
            "Weak-context hard-pool item for insufficient-context calibration",
            "EP33_02_STARSHIP_IFT2",
            "EP34_02_EU_AI_ACT_PARLIAMENT_APPROVAL",
            row,
            "insufficient",
            "insufficient_context",
        )
        added += 1

    return public_rows, hidden_rows


def reviewer_rows(public_rows: list[dict[str, object]], rng: random.Random, reviewer_id: str) -> list[dict[str, object]]:
    rows = [dict(r) for r in public_rows]
    rng.shuffle(rows)
    for i, row in enumerate(rows, 1):
        row["review_order"] = i
        row["reviewer_id"] = reviewer_id
    fields_first = ["reviewer_id", "review_order"]
    return [{**{k: row[k] for k in fields_first}, **{k: v for k, v in row.items() if k not in fields_first}} for row in rows]


def write_protocol() -> None:
    protocol = f"""# Formal Round C Boundary Validation Protocol v1.0

## Purpose

Formal Round C validates whether retained Event Card boundaries can be distinguished by independent reviewers. It is not final Gold labeling and must not modify Event Cards during review.

## Inputs

- Event Card v3 draft: 4 Storylines, 14 Episodes, 16 stable Atomic targets, and 1 sparse diagnostic Atomic target.
- Round B disagreement diagnosis.
- Canonical placement-corrected deduplicated dataset and HARD_POOL records.

## Labels

Use exactly one label per row:

| Label | Meaning |
| --- | --- |
| `supports_candidate_A` | The post's main proposition supports candidate A. |
| `supports_candidate_B` | The post's main proposition supports candidate B. |
| `supports_both` | The post explicitly makes both candidates main propositions. |
| `supports_shared_parent_only` | The post supports the shared parent Episode/Storyline but not either candidate as the main anchor. |
| `supports_neither` | The post is interpretable but supports neither candidate. |
| `insufficient_context` | The text alone is insufficient for a stable judgment. |

## Operational Rules

1. Exact candidate support means that removing the candidate event would substantially change the post's main proposition.
2. Shared-parent support means the post remains within the common parent event, but neither candidate is the main anchor.
3. Background information is not shared-parent support unless the post's main proposition still falls inside the shared parent.
4. Do not use external search, images, links, thread context, AI assistants, or scripts to infer the label.
5. `media_present=true` means media exists; it does not permit guessing image/video content.
6. If a candidate pair itself appears structurally unclear, set `systematic_boundary_error=true` and explain briefly.

## Sparse Diagnostic Candidate

`AE31_05B_MICROSOFT_RECOVERY_GUIDANCE` is diagnostic only. It appears in Round C to test a sparse boundary, but it is excluded from stable boundary metrics.

## Pre-registered Passing Criteria

These thresholds are internal quality gates, not journal requirements:

```text
six-class exact agreement >= 0.80
Cohen's kappa >= 0.60
A-vs-B core direction agreement >= 0.85
each major conflict type agreement >= 0.70
systematic_boundary_error = 0
```

Per-pair follow-up rules:

```text
ambiguous/insufficient_context > 25% -> boundary review
stable A/B reversal -> merge, demote, or rewrite candidate boundary
exact-vs-shared-parent concentration -> add examples and retest a small subset
```

## Reviewer Files

Reviewers should fill only:

```text
reviewer_label
review_confidence
evidence_span
systematic_boundary_error
review_notes
```

Do not edit row order, candidate text, IDs, or any metadata columns.
"""
    (SHARED_DIR / "formal_round_C_protocol_v1.0.md").write_text(protocol, encoding="utf-8")


def build_manifest(paths: list[Path], public_n: int, hidden_n: int) -> None:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "formal_round_C_v1.0",
        "status": "frozen_before_review",
        "random_seed": SEED,
        "package_root": str(OUT_DIR),
        "public_review_row_count": public_n,
        "hidden_key_row_count": hidden_n,
        "reviewer_policy": "two independent blind reviews; hidden key withheld from reviewers",
        "label_options": LABELS,
        "confidence_options": CONFIDENCE,
        "inputs": {
            "storylines_v3_draft": str((V3_DIR / "storylines_v3_draft.csv").relative_to(DRAFT_ROOT)),
            "episodes_v3_draft": str((V3_DIR / "episodes_v3_draft.csv").relative_to(DRAFT_ROOT)),
            "atomic_events_v3_draft": str((V3_DIR / "atomic_events_v3_draft.csv").relative_to(DRAFT_ROOT)),
            "round_B_disagreement_diagnosis": str((FINAL_DIR / "round_B_disagreement_diagnosis.md").relative_to(DRAFT_ROOT)),
            "canonical_dedup": str(CANONICAL_JSONL),
        },
        "input_hashes": {
            str((V3_DIR / "storylines_v3_draft.csv").relative_to(DRAFT_ROOT)): sha256_file(V3_DIR / "storylines_v3_draft.csv"),
            str((V3_DIR / "episodes_v3_draft.csv").relative_to(DRAFT_ROOT)): sha256_file(V3_DIR / "episodes_v3_draft.csv"),
            str((V3_DIR / "atomic_events_v3_draft.csv").relative_to(DRAFT_ROOT)): sha256_file(V3_DIR / "atomic_events_v3_draft.csv"),
            str((FINAL_DIR / "round_B_disagreement_diagnosis.md").relative_to(DRAFT_ROOT)): sha256_file(FINAL_DIR / "round_B_disagreement_diagnosis.md"),
            str(CANONICAL_JSONL): sha256_file(CANONICAL_JSONL),
        },
        "output_hashes": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in paths if p.exists() and p.is_file()},
    }
    (OUT_DIR / "formal_round_C_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def zip_package() -> Path:
    zip_path = OUT_DIR / "formal_round_C_review_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    include_dirs = [SHARED_DIR, REVIEWER_A_DIR, REVIEWER_B_DIR]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for directory in include_dirs:
            for path in directory.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(OUT_DIR))
    return zip_path


def main() -> None:
    rng = random.Random(SEED)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for directory in [SHARED_DIR, PRIVATE_DIR, REVIEWER_A_DIR, REVIEWER_B_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    cards = build_cards()
    adjudicated = read_csv(ADJ_DIR / "round_B_disagreement_queue_adjudicated.csv")
    training_examples, excluded_tweets = select_training_examples(adjudicated, rng)
    public_rows, hidden_rows = build_round_c_rows(cards, rng, excluded_tweets)

    public_fields = [
        "reviewer_id", "review_order", "round_c_id", "conflict_type", "boundary_note", "text", "created_at", "media_present",
        "candidate_A_id", "candidate_A_level", "candidate_A_summary",
        "candidate_B_id", "candidate_B_level", "candidate_B_summary",
        "shared_parent_id", "diagnostic_only", "stable_boundary_metric",
        "label_options", "confidence_options", "systematic_boundary_error_options",
        "reviewer_label", "review_confidence", "evidence_span", "systematic_boundary_error", "review_notes",
    ]
    hidden_fields = [
        "round_c_id", "tweet_id", "source", "source_event_id", "source_final_label", "source_query_ids",
        "original_candidate_A_id", "original_candidate_B_id",
        "display_candidate_A_id", "display_candidate_B_id", "candidate_order_swapped",
        "expected_label_from_source", "source_type", "conflict_type", "boundary_note",
    ]
    example_fields = ["example_id", "source_round_B_label", "mapped_round_C_label", "event_id", "text_clean", "explanation"]

    reviewer_a = reviewer_rows(public_rows, random.Random(SEED + 11), "A")
    reviewer_b = reviewer_rows(public_rows, random.Random(SEED + 29), "B")

    write_csv(REVIEWER_A_DIR / "formal_round_C_reviewer_A.csv", reviewer_a, public_fields)
    write_csv(REVIEWER_B_DIR / "formal_round_C_reviewer_B.csv", reviewer_b, public_fields)
    write_csv(PRIVATE_DIR / "formal_round_C_hidden_key.csv", hidden_rows, hidden_fields)
    write_csv(SHARED_DIR / "formal_round_C_guideline_examples.csv", training_examples, example_fields)
    write_protocol()

    summary_rows = []
    for conflict_type in sorted({r["conflict_type"] for r in public_rows}):
        rows = [r for r in public_rows if r["conflict_type"] == conflict_type]
        summary_rows.append({
            "conflict_type": conflict_type,
            "row_count": len(rows),
            "diagnostic_only_rows": sum(1 for r in rows if r["diagnostic_only"] == "true"),
            "stable_boundary_metric_rows": sum(1 for r in rows if r["stable_boundary_metric"] == "true"),
        })
    write_csv(OUT_DIR / "formal_round_C_sampling_summary.csv", summary_rows, ["conflict_type", "row_count", "diagnostic_only_rows", "stable_boundary_metric_rows"])

    paths = [
        REVIEWER_A_DIR / "formal_round_C_reviewer_A.csv",
        REVIEWER_B_DIR / "formal_round_C_reviewer_B.csv",
        PRIVATE_DIR / "formal_round_C_hidden_key.csv",
        SHARED_DIR / "formal_round_C_guideline_examples.csv",
        SHARED_DIR / "formal_round_C_protocol_v1.0.md",
        OUT_DIR / "formal_round_C_sampling_summary.csv",
    ]
    zip_path = zip_package()
    paths.append(zip_path)
    build_manifest(paths, len(public_rows), len(hidden_rows))

    print(json.dumps({
        "status": "complete",
        "package_root": str(OUT_DIR),
        "review_rows": len(public_rows),
        "hidden_key_rows": len(hidden_rows),
        "training_examples": len(training_examples),
        "sampling_summary": summary_rows,
        "zip": str(zip_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
