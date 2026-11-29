import csv
import hashlib
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
ANNOT = ROOT / "annotation"
BASE = ANNOT / "event_cards_expansion_draft"
OUT = BASE / "15_final_gold_calibration_v1_0"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
PILOT_CARDS = ROOT / "event_cards"
FROZEN = BASE / "14_event_card_v3_2_frozen"

RANDOM_MASTER = 20260721
REVIEWER_A_SEED = 20260721
REVIEWER_B_SEED = 20260722

STORYLINES = [
    "SL22_QATAR",
    "SL26_USA",
    "SL24_CROWDSTRIKE_OUTAGE",
    "SL23_VISION_PRO_ROLLOUT",
    "SL23_STARSHIP_FLIGHT_TESTS",
    "SL24_EU_AI_ACT",
]

TARGET_STRATA = [
    ("atomic_anchor_candidate", 5),
    ("atomic_parent_episode_boundary", 4),
    ("same_storyline_episode_confusion", 3),
    ("storyline_level_broad_reference", 2),
    ("cross_storyline_or_open_scope_negative", 4),
    ("multi_event_or_low_context_difficult", 2),
]

LABELS = ["atomic_exact", "episode_only", "storyline_only", "multi_event", "ambiguous", "none"]
CONFIDENCE = ["high", "medium", "low"]
REASONS = [
    "explicit_atomic_anchor",
    "episode_level_summary",
    "storyline_level_reference",
    "multiple_distinct_events",
    "cross_storyline_conflict",
    "parent_child_granularity",
    "insufficient_context",
    "out_of_scope",
    "background_entity_only",
    "temporal_mismatch",
    "generic_or_metaphorical_usage",
    "other",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def read_csv(path: Path) -> list[dict]:
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except UnicodeDecodeError:
        with path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def collect_seen_ids_and_hashes() -> tuple[set[str], set[str], list[dict]]:
    seen_ids = set()
    seen_hashes = set()
    ledger = []

    def include_prior_sample_file(path: Path) -> bool:
        s = str(path).replace("/", "\\").lower()
        if "\\15_final_gold_calibration_v1_0\\" in s:
            return False
        if "\\sample标注包\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\annotation\\gold\\" in s and "pilot_gold" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\annotation\\v1\\" in s:
            return ("pilot_sample_200_master" in s or "pilot_annotator_" in s or "pilot_sample_private_key" in s) and path.suffix.lower() in {".csv", ".xlsx"}
        if "\\annotation\\v2\\" in s or "\\annotation\\v3\\" in s or "\\annotation\\v4\\" in s:
            return "pilot" in s and path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\03_round_b_preparation\\" in s:
            return any(x in s for x in ["round_b_primary_reviewer", "round_b_second_reviewer", "social_coverage_review_round_b_v2"]) and path.suffix.lower() == ".csv"
        if "\\event_cards_expansion_draft\\04_round_b_adjudication\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\05_round_b_finalization\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\07_formal_round_c_package\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\09_round_c2_ift2_boundary_retest_package\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\11_round_c3_ift2_ambiguous_fallback_retest_package\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        if "\\event_cards_expansion_draft\\12_round_c3b_ift2_generic_loss_eligibility\\" in s:
            return path.suffix.lower() in {".csv", ".xlsx"}
        return False

    roots = [ANNOT, ROOT / "sample标注包"]
    all_files = []
    for root in roots:
        if root.exists():
            all_files.extend([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".xlsx"}])
    csv_files = [p for p in all_files if p.suffix.lower() == ".csv" and include_prior_sample_file(p)]
    for path in csv_files:
        try:
            rows = read_csv(path)
        except Exception:
            continue
        if not rows:
            continue
        fields = set(rows[0].keys())
        has_tweet = "tweet_id" in fields
        text_field = next((f for f in ["text", "text_clean", "text_raw", "post_text"] if f in fields), None)
        added_ids = 0
        added_hashes = 0
        for row in rows:
            tid = (row.get("tweet_id") or "").strip()
            if has_tweet and tid:
                seen_ids.add(tid)
                added_ids += 1
            if text_field and row.get(text_field):
                seen_hashes.add(text_hash(row.get(text_field, "")))
                added_hashes += 1
        if added_ids or added_hashes:
            ledger.append({
                "source_file": str(path),
                "tweet_id_rows_added": added_ids,
                "text_hash_rows_added": added_hashes,
            })

    # Read xlsx only if openpyxl is available; skip silently otherwise.
    try:
        import openpyxl  # type: ignore
        xlsx_files = [p for p in all_files if p.suffix.lower() == ".xlsx" and include_prior_sample_file(p)]
        for path in xlsx_files:
                try:
                    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
                except Exception:
                    continue
                added_ids = 0
                added_hashes = 0
                for ws in wb.worksheets:
                    rows = ws.iter_rows(values_only=True)
                    try:
                        header = [str(x).strip() if x is not None else "" for x in next(rows)]
                    except StopIteration:
                        continue
                    hmap = {h: i for i, h in enumerate(header)}
                    tid_idx = hmap.get("tweet_id")
                    text_idx = next((hmap.get(k) for k in ["text", "text_clean", "text_raw", "post_text"] if hmap.get(k) is not None), None)
                    for vals in rows:
                        if tid_idx is not None and tid_idx < len(vals) and vals[tid_idx]:
                            seen_ids.add(str(vals[tid_idx]).strip())
                            added_ids += 1
                        if text_idx is not None and text_idx < len(vals) and vals[text_idx]:
                            seen_hashes.add(text_hash(str(vals[text_idx])))
                            added_hashes += 1
                if added_ids or added_hashes:
                    ledger.append({
                        "source_file": str(path),
                        "tweet_id_rows_added": added_ids,
                        "text_hash_rows_added": added_hashes,
                    })
    except Exception:
        pass
    return seen_ids, seen_hashes, ledger


def load_canonical() -> list[dict]:
    rows = []
    with CANONICAL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            d["storyline_for_sampling"] = d.get("canonical_storyline_id") or d.get("primary_storyline_id") or ""
            d["query_for_sampling"] = d.get("canonical_query_id") or d.get("primary_query_id") or ""
            d["text_for_sampling"] = d.get("text_clean") or d.get("text_raw") or ""
            d["text_norm_hash"] = text_hash(d["text_for_sampling"])
            rows.append(d)
    return rows


def query_lower(row: dict) -> str:
    vals = [row.get("query_for_sampling", "")]
    for q in row.get("source_query_ids", []) or []:
        vals.append(q)
    return " ".join(vals).lower()


def is_spam_or_bad(row: dict) -> bool:
    if row.get("parse_status") and row.get("parse_status") != "ok":
        return True
    if not (row.get("text_for_sampling") or "").strip():
        return True
    flags = row.get("normalization_flags") or []
    if isinstance(flags, list) and any("spam" in str(f).lower() for f in flags):
        return True
    return False


def source_storylines(row: dict) -> set[str]:
    vals = set()
    if row.get("storyline_for_sampling"):
        vals.add(row["storyline_for_sampling"])
    for s in row.get("source_storyline_ids", []) or []:
        vals.add(s)
    return vals


def has_cross_storyline(row: dict) -> bool:
    ss = {s for s in source_storylines(row) if s != "HARD_POOL"}
    return len(ss) > 1 or row.get("storyline_for_sampling") == "HARD_POOL" or row.get("is_hard_pool_source") is True


def classify_stratum(row: dict, target_storyline: str) -> str:
    q = query_lower(row)
    text = (row.get("text_for_sampling") or "").lower()
    if row.get("storyline_for_sampling") == "HARD_POOL" or row.get("is_hard_pool_source") is True:
        return "cross_storyline_or_open_scope_negative"
    if "hard" in q or "cross" in q:
        return "cross_storyline_or_open_scope_negative"
    if any(x in text for x in [" vs ", " versus ", "compared", "both ", " and ", "first and", "before and after"]):
        if any(x in text for x in ["goal", "penalty", "explosion", "outage", "act", "flight", "launch", "preorder", "release", "approval"]):
            return "multi_event_or_low_context_difficult"
    if "atomic" in q or q.endswith("b"):
        return "atomic_anchor_candidate"
    if "episode" in q or "match" in q or q.endswith("a"):
        # Broad words that usually make the candidate a parent-level sample.
        if any(x in text for x in ["overall", "match", "game", "flight test", "rollout", "outage", "regulation", "law", "launch", "episode"]):
            return "atomic_parent_episode_boundary"
        return "same_storyline_episode_confusion"
    if len(text.split()) < 8 or any(x in text for x in ["this", "that", "it happened", "finally", "wow"]):
        return "multi_event_or_low_context_difficult"
    return "storyline_level_broad_reference"


def related_hard_pool(row: dict, target: str) -> bool:
    q = query_lower(row)
    text = (row.get("text_for_sampling") or "").lower()
    mapping = {
        "SL22_QATAR": ["q22", "qatar", "argentina", "messi", "world cup", "france", "saudi", "netherlands"],
        "SL26_USA": ["q26", "2026", "argentina", "messi", "world cup", "algeria", "egypt", "england"],
        "SL24_CROWDSTRIKE_OUTAGE": ["crowdstrike", "microsoft outage", "windows outage", "azure outage"],
        "SL23_VISION_PRO_ROLLOUT": ["vision pro", "apple headset", "quest", "hololens", "mixed reality"],
        "SL23_STARSHIP_FLIGHT_TESTS": ["starship", "ift", "flight test", "spacex"],
        "SL24_EU_AI_ACT": ["ai act", "ai regulation", "ai law", "eu ai", "regulation"],
    }
    return any(term in q or term in text for term in mapping[target])


def sample_rows(rows: list[dict], excluded_ids: set[str], excluded_hashes: set[str]) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(RANDOM_MASTER)
    eligible = []
    exclusion_counts = Counter()
    for row in rows:
        tid = str(row.get("tweet_id") or "").strip()
        if is_spam_or_bad(row):
            exclusion_counts["bad_parse_empty_or_spam"] += 1
            continue
        if tid in excluded_ids:
            exclusion_counts["seen_tweet_id"] += 1
            continue
        if row["text_norm_hash"] in excluded_hashes:
            exclusion_counts["seen_exact_normalized_text"] += 1
            continue
        eligible.append(row)

    by_story_stratum = defaultdict(list)
    # Main story candidates.
    for row in eligible:
        s = row.get("storyline_for_sampling", "")
        if s in STORYLINES:
            st = classify_stratum(row, s)
            by_story_stratum[(s, st)].append(row)
        if row.get("storyline_for_sampling") == "HARD_POOL":
            for target in STORYLINES:
                if related_hard_pool(row, target):
                    by_story_stratum[(target, "cross_storyline_or_open_scope_negative")].append(row)

    for key in by_story_stratum:
        rng.shuffle(by_story_stratum[key])

    selected = []
    selected_ids = set()
    selected_hashes = set()
    private = []

    for story in STORYLINES:
        story_selected = []
        for requested, n in TARGET_STRATA:
            pool = by_story_stratum.get((story, requested), [])
            picked = []
            for row in pool:
                tid = str(row.get("tweet_id") or "")
                if tid in selected_ids or row["text_norm_hash"] in selected_hashes:
                    continue
                picked.append(row)
                selected_ids.add(tid)
                selected_hashes.add(row["text_norm_hash"])
                if len(picked) >= n:
                    break
            for row in picked:
                story_selected.append(row)
                private.append({
                    "tweet_id": row.get("tweet_id", ""),
                    "target_storyline_quota": story,
                    "requested_stratum": requested,
                    "actual_stratum": requested,
                    "reallocation_reason": "",
                    "canonical_storyline_id": row.get("storyline_for_sampling", ""),
                    "canonical_query_id": row.get("query_for_sampling", ""),
                    "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
                    "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
                })
            deficit = n - len(picked)
            if deficit:
                # Reallocate within the same storyline quota, never borrowing from another storyline.
                fallback_order = [
                    "atomic_anchor_candidate",
                    "atomic_parent_episode_boundary",
                    "same_storyline_episode_confusion",
                    "storyline_level_broad_reference",
                    "multi_event_or_low_context_difficult",
                    "cross_storyline_or_open_scope_negative",
                ]
                for actual in fallback_order:
                    if deficit <= 0:
                        break
                    pool = by_story_stratum.get((story, actual), [])
                    for row in pool:
                        tid = str(row.get("tweet_id") or "")
                        if tid in selected_ids or row["text_norm_hash"] in selected_hashes:
                            continue
                        story_selected.append(row)
                        selected_ids.add(tid)
                        selected_hashes.add(row["text_norm_hash"])
                        private.append({
                            "tweet_id": row.get("tweet_id", ""),
                            "target_storyline_quota": story,
                            "requested_stratum": requested,
                            "actual_stratum": actual,
                            "reallocation_reason": f"insufficient {requested} candidates within {story}",
                            "canonical_storyline_id": row.get("storyline_for_sampling", ""),
                            "canonical_query_id": row.get("query_for_sampling", ""),
                            "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
                            "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
                        })
                        deficit -= 1
                        if deficit <= 0:
                            break
        if len(story_selected) < 20:
            raise RuntimeError(f"Could not sample 20 rows for {story}; got {len(story_selected)}")
        selected.extend(story_selected[:20])

    # Assign calibration IDs after deterministic shuffle.
    rng.shuffle(selected)
    tid_to_private = {p["tweet_id"]: p for p in private}
    master = []
    private_out = []
    for i, row in enumerate(selected, start=1):
        cid = f"FGC_{i:03d}"
        p = tid_to_private.get(row.get("tweet_id", ""), {})
        public = {
            "calibration_id": cid,
            "tweet_id": row.get("tweet_id", ""),
            "text": row.get("text_for_sampling", ""),
            "created_at": row.get("created_at", ""),
            "media_present": str(bool(row.get("media_present"))).lower(),
        }
        master.append({
            **public,
            "target_storyline_quota": p.get("target_storyline_quota", ""),
            "canonical_storyline_id": row.get("storyline_for_sampling", ""),
            "canonical_query_id": row.get("query_for_sampling", ""),
            "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
            "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
            "text_norm_hash": row.get("text_norm_hash", ""),
        })
        private_out.append({"calibration_id": cid, **p})

    stats = {
        "eligible_after_exclusion": len(eligible),
        "exclusion_counts": dict(exclusion_counts),
        "selected_n": len(master),
        "selected_by_target_storyline": dict(Counter(p["target_storyline_quota"] for p in private_out)),
        "selected_by_requested_stratum": dict(Counter(p["requested_stratum"] for p in private_out)),
        "selected_by_actual_stratum": dict(Counter(p["actual_stratum"] for p in private_out)),
        "reallocated_n": sum(1 for p in private_out if p.get("reallocation_reason")),
    }
    return master, private_out, stats


def load_event_card_reference() -> tuple[list[dict], list[dict], list[dict]]:
    pilot_s = read_csv(PILOT_CARDS / "storylines.csv")
    pilot_e = read_csv(PILOT_CARDS / "episodes.csv")
    pilot_a = read_csv(PILOT_CARDS / "atomic_events.csv")
    exp_s = read_csv(FROZEN / "storylines_v3_2_frozen.csv")
    exp_e = read_csv(FROZEN / "episodes_v3_2_frozen.csv")
    exp_a = read_csv(FROZEN / "atomic_events_v3_2_frozen.csv")
    return pilot_s + exp_s, pilot_e + exp_e, pilot_a + exp_a


def write_protocol_files(storylines: list[dict], episodes: list[dict], atomics: list[dict]) -> None:
    public = OUT / "public_protocol"
    public.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FROZEN / "event_card_registry_6storyline_v1.0_frozen.json", public / "frozen_registry_reference.json")
    shutil.copy2(FROZEN / "IFT2_generic_loss_fallback_policy.md", public / "IFT2_generic_loss_fallback_policy.md")

    # Compact Event Card references as CSVs for reviewers.
    s_fields = sorted({k for r in storylines for k in r.keys()})
    e_fields = sorted({k for r in episodes for k in r.keys()})
    a_fields = sorted({k for r in atomics for k in r.keys()})
    # Prefer stable compact fields when available.
    s_fields = [f for f in ["storyline_id", "storyline_name", "description", "time_span"] if f in s_fields] + [f for f in s_fields if f not in {"storyline_id", "storyline_name", "description", "time_span"}][:3]
    e_keep = ["episode_id", "storyline_id", "episode_title", "match_date", "teams", "result", "canonical_event_date", "boundary_note", "stage_unresolved_loss_policy"]
    e_fields = [f for f in e_keep if f in e_fields]
    a_keep = ["atomic_event_id", "episode_id", "storyline_id", "event_type", "canonical_summary", "event_time", "canonical_event_date", "participants", "result_state", "boundary_note", "boundary_clarification_v3_1", "fallback_rule_v3_2", "v3_status", "retained_as_target", "stable_metric_eligible", "generic_fallback_policy"]
    a_fields = [f for f in a_keep if f in a_fields]
    write_csv(public / "event_card_storylines_reference.csv", storylines, s_fields)
    write_csv(public / "event_card_episodes_reference.csv", episodes, e_fields)
    write_csv(public / "event_card_atomic_events_reference.csv", atomics, a_fields)

    protocol = public / "final_gold_annotation_protocol_v1.0.md"
    protocol.write_text(
        "\n".join([
            "# Final Gold Calibration Annotation Protocol v1.0",
            "",
            "Task: assign each post to the most specific supported level in the frozen six-storyline Event Card registry.",
            "",
            "Allowed labels: `atomic_exact`, `episode_only`, `storyline_only`, `multi_event`, `ambiguous`, `none`.",
            "",
            "Use only the post text, created_at, media_present, and the provided frozen Event Card reference. Do not search externally, inspect media, use AI tools, scripts, model predictions, query sources, or other annotation rounds.",
            "",
            "Decision order:",
            "1. If the post clearly does not support any registered Storyline, label `none`; if text is too incomplete to decide, label `ambiguous`.",
            "2. If it clearly supports two or more distinct event nodes, label `multi_event` and fill all supported ID sets.",
            "3. If it supports a specific Atomic Event as the main event anchor, label `atomic_exact`.",
            "4. If it supports only a specific Episode, label `episode_only`.",
            "5. If it supports only a Storyline but no Episode, label `storyline_only`.",
            "",
            "Entity, keyword, or date overlap is not sufficient evidence. The post must support the event as its main event anchor or a clearly intended parent-level reference.",
            "",
            "IFT2 frozen rule: explicit booster/Super Heavy/first-stage loss -> AE33_04A; explicit Ship/upper-stage/second-stage loss -> AE33_04B; both -> multi_event; clear IFT2 loss but unresolved stage -> EP33_02 episode_only; general IFT2 launch/hot-staging discussion without a loss proposition does not support the loss Atomic boundary.",
            "",
            "Field constraints:",
            "- `atomic_exact`: one Storyline, one Episode, at least one Atomic ID.",
            "- `episode_only`: one Storyline, one Episode, empty Atomic field.",
            "- `storyline_only`: one Storyline, empty Episode and Atomic fields.",
            "- `multi_event`: at least two distinct event nodes; fill corresponding ID sets.",
            "- `none`: Event ID fields empty.",
            "- `ambiguous`: Event ID fields should normally be empty.",
            "",
            "`systematic_rule_defect=true` only if the frozen protocol/Event Card cannot handle a repeated class of cases. Do not use it for a single hard example.",
            "",
        ]),
        encoding="utf-8",
    )
    tree = public / "final_label_decision_tree.md"
    tree.write_text(
        "\n".join([
            "# Final Label Decision Tree",
            "",
            "1. Is the post linkable to any frozen Storyline?",
            "   - Clearly no -> `none`.",
            "   - Text insufficient -> `ambiguous`.",
            "2. Does it support two or more distinct event nodes?",
            "   - Yes -> `multi_event`.",
            "3. Does it support one specific Atomic Event as the main anchor?",
            "   - Yes -> `atomic_exact`.",
            "4. Does it support a specific Episode but not a specific Atomic Event?",
            "   - Yes -> `episode_only`.",
            "5. Does it support only the broader Storyline?",
            "   - Yes -> `storyline_only`.",
            "",
            "Primary reason codes: " + ", ".join(REASONS),
            "",
        ]),
        encoding="utf-8",
    )


def reviewer_rows(master: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = list(master)
    rng.shuffle(rows)
    out = []
    for row in rows:
        out.append({
            "calibration_id": row["calibration_id"],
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
    return out


def make_zip(reviewer: str, rows: list[dict]) -> Path:
    dist = OUT / "reviewer_distribution"
    pkg = dist / f"Final_Gold_Calibration_Reviewer_{reviewer}"
    if pkg.exists():
        shutil.rmtree(pkg)
    (pkg / "public_protocol").mkdir(parents=True, exist_ok=True)
    (pkg / f"reviewer_{reviewer}").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "public_protocol").iterdir():
        if f.is_file():
            shutil.copy2(f, pkg / "public_protocol" / f.name)
    fields = [
        "calibration_id", "text", "created_at", "media_present",
        "reviewer_label", "selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids",
        "evidence_span", "review_confidence", "primary_reason_code", "systematic_rule_defect", "review_notes",
    ]
    write_csv(pkg / f"reviewer_{reviewer}" / f"final_gold_calibration_reviewer_{reviewer}.csv", rows, fields)
    zip_path = dist / f"Final_Gold_Calibration_Reviewer_{reviewer}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in pkg.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(pkg.parent))
    return zip_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["public_protocol", "master", "reviewer_distribution", "private"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    seen_ids, seen_hashes, ledger_rows = collect_seen_ids_and_hashes()
    rows = load_canonical()
    master, private_rows, stats = sample_rows(rows, seen_ids, seen_hashes)
    storylines, episodes, atomics = load_event_card_reference()
    write_protocol_files(storylines, episodes, atomics)

    master_fields = [
        "calibration_id", "tweet_id", "text", "created_at", "media_present",
        "target_storyline_quota", "canonical_storyline_id", "canonical_query_id",
        "source_query_ids", "source_storyline_ids", "text_norm_hash",
    ]
    write_csv(OUT / "master" / "final_gold_calibration_120_master.csv", master, master_fields)
    private_fields = [
        "calibration_id", "tweet_id", "target_storyline_quota", "requested_stratum",
        "actual_stratum", "reallocation_reason", "canonical_storyline_id", "canonical_query_id",
        "source_query_ids", "source_storyline_ids",
    ]
    write_csv(OUT / "private" / "sampling_strata_private.csv", private_rows, private_fields)
    write_csv(OUT / "private" / "exclusion_ledger.csv", ledger_rows, ["source_file", "tweet_id_rows_added", "text_hash_rows_added"])

    zip_a = make_zip("A", reviewer_rows([{
        "calibration_id": r["calibration_id"], "text": r["text"],
        "created_at": r["created_at"], "media_present": r["media_present"]
    } for r in master], REVIEWER_A_SEED))
    zip_b = make_zip("B", reviewer_rows([{
        "calibration_id": r["calibration_id"], "text": r["text"],
        "created_at": r["created_at"], "media_present": r["media_present"]
    } for r in master], REVIEWER_B_SEED))

    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    integrity = {str(p.relative_to(OUT)): sha256_file(p) for p in output_files if p.name not in {"integrity_hashes.json", "sampling_manifest.json"}}
    (OUT / "private" / "integrity_hashes.json").write_text(json.dumps(integrity, ensure_ascii=True, indent=2), encoding="utf-8")

    manifest = {
        "version": "final_gold_calibration_v1.0",
        "status": "frozen_before_dual_annotation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": sha256_file(CANONICAL),
        "event_card_registry": str(FROZEN / "event_card_registry_6storyline_v1.0_frozen.json"),
        "event_card_registry_sha256": sha256_file(FROZEN / "event_card_registry_6storyline_v1.0_frozen.json"),
        "pilot_event_cards_reference_policy": "referenced_not_copied_or_edited",
        "expansion_event_card_version": "event_card_v3.2",
        "sample_size": 120,
        "storyline_quota": {s: 20 for s in STORYLINES},
        "requested_strata_per_storyline": dict(TARGET_STRATA),
        "reviewer_A_seed": REVIEWER_A_SEED,
        "reviewer_B_seed": REVIEWER_B_SEED,
        "master_shuffle_seed": RANDOM_MASTER,
        "exclusion_seen_tweet_id_count": len(seen_ids),
        "exclusion_seen_text_hash_count": len(seen_hashes),
        "sampling_stats": stats,
        "reviewer_package_hashes": {
            "Final_Gold_Calibration_Reviewer_A.zip": sha256_file(zip_a),
            "Final_Gold_Calibration_Reviewer_B.zip": sha256_file(zip_b),
        },
        "go_no_go_thresholds": {
            "six_class_cohen_kappa_min": 0.60,
            "hierarchical_compatibility_agreement_min": 0.80,
            "linkable_vs_nonlinkable_agreement_min": 0.90,
            "systematic_rule_defect_required": 0,
            "per_storyline_six_class_agreement_min": 0.70,
        },
    }
    (OUT / "private" / "sampling_manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    report = OUT / "preparation_report.md"
    report.write_text(
        "\n".join([
            "# Final Gold Calibration v1.0 Preparation Report",
            "",
            "## Status",
            "",
            "status = frozen_before_dual_annotation",
            "",
            "## Sample",
            "",
            f"- Total rows: {len(master)}",
            "- Six Storylines: 20 rows each",
            f"- Reallocated rows within same Storyline: {stats['reallocated_n']}",
            "",
            "## Selected by Storyline",
            "",
            *[f"- {k}: {v}" for k, v in sorted(stats["selected_by_target_storyline"].items())],
            "",
            "## Selected by Requested Stratum",
            "",
            *[f"- {k}: {v}" for k, v in sorted(stats["selected_by_requested_stratum"].items())],
            "",
            "## Selected by Actual Stratum",
            "",
            *[f"- {k}: {v}" for k, v in sorted(stats["selected_by_actual_stratum"].items())],
            "",
            "## Exclusion",
            "",
            f"- Seen Tweet IDs collected: {len(seen_ids)}",
            f"- Seen normalized text hashes collected: {len(seen_hashes)}",
            f"- Eligible canonical rows after exclusion: {stats['eligible_after_exclusion']}",
            "",
            "Reviewer packages contain only post text, created_at, media_present, public protocol, and frozen Event Card references. They do not include strata, query names, source paths, prior labels, hidden expectations, or model outputs.",
            "",
        ]),
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(OUT),
        "sample_size": len(master),
        "stats": stats,
        "zip_A": str(zip_a),
        "zip_B": str(zip_b),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
