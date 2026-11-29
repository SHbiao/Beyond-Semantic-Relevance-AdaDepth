import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd


DATA_ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
EXPANSION_ROOT = DATA_ROOT / "annotation" / "event_cards_expansion_draft"
OUT = EXPANSION_ROOT / "26_expansion_clean_gold_pool_v1_0"

CANONICAL = DATA_ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.csv"
PLACEMENT_SUMMARY = DATA_ROOT / "deduplicated_expansion" / "placement_corrected_storyline_summary.csv"
EVENT_CARD_DIR = EXPANSION_ROOT / "14_event_card_v3_2_frozen"
FINAL_CAL_MERGED = EXPANSION_ROOT / "24_final_gold_calibration_v1_2" / "agreement_analysis" / "final_gold_calibration_v1_2_merged_annotations.csv"

SEED = 202607226
STOP_CHECKPOINT_N = 500
HARD_CAP_N = 650
DUAL_SUBSET_N = 200

EXPANSION_STORYLINES = [
    "SL24_CROWDSTRIKE_OUTAGE",
    "SL23_VISION_PRO_ROLLOUT",
    "SL23_STARSHIP_FLIGHT_TESTS",
    "SL24_EU_AI_ACT",
]

POOL_STORYLINES = EXPANSION_STORYLINES + ["HARD_POOL"]

QUEUE_650_QUOTAS = {
    "SL24_CROWDSTRIKE_OUTAGE": 150,
    "SL23_VISION_PRO_ROLLOUT": 150,
    "SL23_STARSHIP_FLIGHT_TESTS": 125,
    "SL24_EU_AI_ACT": 100,
    "HARD_POOL": 125,
}

CHECKPOINT_500_QUOTAS = {
    "SL24_CROWDSTRIKE_OUTAGE": 115,
    "SL23_VISION_PRO_ROLLOUT": 115,
    "SL23_STARSHIP_FLIGHT_TESTS": 95,
    "SL24_EU_AI_ACT": 75,
    "HARD_POOL": 100,
}

DUAL_200_QUOTAS = {
    "SL24_CROWDSTRIKE_OUTAGE": 45,
    "SL23_VISION_PRO_ROLLOUT": 45,
    "SL23_STARSHIP_FLIGHT_TESTS": 40,
    "SL24_EU_AI_ACT": 30,
    "HARD_POOL": 40,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pstr(path: Path) -> str:
    return str(path).replace("\\", "/")


def stable_hash(*parts: object) -> str:
    text = "||".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def normalize_bool(v) -> bool:
    if pd.isna(v):
        return False
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def text_len_bucket(text: str) -> str:
    n = len(str(text or ""))
    if n < 80:
        return "short"
    if n < 180:
        return "medium"
    if n < 320:
        return "long"
    return "very_long"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def select_unique_by_storyline(df: pd.DataFrame, quotas: dict[str, int]) -> pd.DataFrame:
    selected = []
    used_dup = set()
    used_tweet = set()
    for sid, quota in quotas.items():
        part = df[df["pool_storyline_id"] == sid].sort_values("sampling_order_key")
        story_selected = []
        for _, row in part.iterrows():
            if len(story_selected) >= quota:
                break
            tweet_id = row["tweet_id"]
            dup_key = row["exact_text_duplicate_group_id"] or row["text_norm_hash"]
            if tweet_id in used_tweet:
                continue
            if dup_key and dup_key in used_dup:
                continue
            story_selected.append(row)
            used_tweet.add(tweet_id)
            if dup_key:
                used_dup.add(dup_key)

        if len(story_selected) < quota:
            for _, row in part.iterrows():
                if len(story_selected) >= quota:
                    break
                tweet_id = row["tweet_id"]
                if tweet_id in used_tweet:
                    continue
                story_selected.append(row)
                used_tweet.add(tweet_id)

        if len(story_selected) < quota:
            raise RuntimeError(f"Insufficient records for {sid}: selected {len(story_selected)} / {quota}")
        selected.extend(story_selected)
    return pd.DataFrame(selected).reset_index(drop=True)


def build_event_card_sets() -> pd.DataFrame:
    episodes = read_csv(EVENT_CARD_DIR / "episodes_v3_2_frozen.csv")
    atomics = read_csv(EVENT_CARD_DIR / "atomic_events_v3_2_frozen.csv")

    retained_statuses = {"active", "sparse_but_usable"}
    active_atom = atomics[
        atomics["v3_status"].isin(retained_statuses)
        & atomics["retained_as_target"].str.lower().eq("true")
    ].copy()

    rows = []
    for sid in EXPANSION_STORYLINES:
        eps = episodes[episodes["storyline_id"] == sid]["episode_id"].tolist()
        aes = active_atom[active_atom["storyline_id"] == sid]["atomic_event_id"].tolist()
        rows.append(
            {
                "pool_storyline_id": sid,
                "candidate_storyline_ids": sid,
                "candidate_episode_ids": "|".join(eps),
                "candidate_atomic_ids": "|".join(aes),
                "candidate_event_card_count": len(eps) + len(aes),
                "candidate_set_policy": "all frozen Episode cards and active/sparse Atomic cards within canonical Storyline",
            }
        )

    all_eps = episodes[episodes["storyline_id"].isin(EXPANSION_STORYLINES)]["episode_id"].tolist()
    all_aes = active_atom[active_atom["storyline_id"].isin(EXPANSION_STORYLINES)]["atomic_event_id"].tolist()
    rows.append(
        {
            "pool_storyline_id": "HARD_POOL",
            "candidate_storyline_ids": "|".join(EXPANSION_STORYLINES),
            "candidate_episode_ids": "|".join(all_eps),
            "candidate_atomic_ids": "|".join(all_aes),
            "candidate_event_card_count": len(EXPANSION_STORYLINES) + len(all_eps) + len(all_aes),
            "candidate_set_policy": "all four Expansion Storylines for open-scope and hard-negative judgment",
        }
    )
    return pd.DataFrame(rows)


def load_final_calibration_exclusions() -> tuple[set[str], set[str], pd.DataFrame]:
    if not FINAL_CAL_MERGED.exists():
        return set(), set(), pd.DataFrame()
    fc = read_csv(FINAL_CAL_MERGED)
    all_ids = set(fc["tweet_id"].astype(str))
    challenge = fc[fc["label_agree"].astype(str).str.lower() != "true"].copy()
    challenge_ids = set(challenge["tweet_id"].astype(str))
    return all_ids, challenge_ids, challenge


def main() -> None:
    ensure_clean_dir(OUT)
    for name in ["source_snapshot", "candidate_pool", "dual_annotation_subset", "private"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)

    source = read_csv(CANONICAL)
    event_sets = build_event_card_sets()
    final_cal_ids, boundary_challenge_ids, boundary_challenge = load_final_calibration_exclusions()

    source["pool_storyline_id"] = source["canonical_storyline_id"]
    source["text_for_review"] = source["text_clean"].where(source["text_clean"].astype(str).str.len() > 0, source["text_raw"])
    source["text_norm_hash"] = [
        stable_hash(str(t).strip().lower()) for t in source["text_for_review"].fillna("")
    ]
    source["text_length"] = source["text_for_review"].fillna("").astype(str).map(len)
    source["text_length_bucket"] = source["text_for_review"].map(text_len_bucket)
    source["media_present_bool"] = source["media_present"].map(normalize_bool)
    source["sampling_order_key"] = [
        stable_hash(SEED, r.tweet_id, r.text_norm_hash, r.canonical_storyline_id)
        for r in source.itertuples(index=False)
    ]

    eligible = source[
        source["pool_storyline_id"].isin(POOL_STORYLINES)
        & source["text_for_review"].astype(str).str.strip().ne("")
        & ~source["tweet_id"].astype(str).isin(final_cal_ids)
    ].copy()
    eligible["clean_gold_pool_eligible"] = True
    eligible["excluded_from_clean_gold_reason"] = ""

    event_sets_map = event_sets.set_index("pool_storyline_id").to_dict(orient="index")
    for col in [
        "candidate_storyline_ids",
        "candidate_episode_ids",
        "candidate_atomic_ids",
        "candidate_event_card_count",
        "candidate_set_policy",
    ]:
        eligible[col] = eligible["pool_storyline_id"].map(lambda sid: event_sets_map[sid][col])

    full_frame_cols = [
        "tweet_id",
        "mention_id",
        "pool_storyline_id",
        "canonical_storyline_id",
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "query_level_hint",
        "is_hard_pool_source",
        "created_at",
        "media_present",
        "text_for_review",
        "text_norm_hash",
        "text_length",
        "text_length_bucket",
        "exact_text_duplicate_group_id",
        "exact_text_duplicate_count",
        "duplicate_group_id",
        "candidate_storyline_ids",
        "candidate_episode_ids",
        "candidate_atomic_ids",
        "candidate_event_card_count",
        "candidate_set_policy",
        "sampling_order_key",
        "clean_gold_pool_eligible",
        "excluded_from_clean_gold_reason",
    ]
    candidate_source_frame = eligible[full_frame_cols].copy()
    write_df(candidate_source_frame, OUT / "candidate_pool" / "expansion_candidate_source_frame.csv")

    queue_650 = select_unique_by_storyline(eligible, QUEUE_650_QUOTAS)

    # Interleave the first 500 according to the fixed checkpoint quotas, then append the remaining 150.
    checkpoint_parts = []
    tail_parts = []
    for sid in POOL_STORYLINES:
        part = queue_650[queue_650["pool_storyline_id"] == sid].sort_values("sampling_order_key")
        checkpoint_n = CHECKPOINT_500_QUOTAS[sid]
        checkpoint_parts.append(part.head(checkpoint_n))
        tail_parts.append(part.iloc[checkpoint_n:])

    checkpoint_500 = pd.concat(checkpoint_parts).sort_values("sampling_order_key").reset_index(drop=True)
    tail_150 = pd.concat(tail_parts).sort_values("sampling_order_key").reset_index(drop=True)
    queue_650 = pd.concat([checkpoint_500, tail_150]).reset_index(drop=True)
    queue_650.insert(0, "clean_gold_candidate_id", [f"ECGQ_{i:04d}" for i in range(1, len(queue_650) + 1)])
    queue_650.insert(1, "primary_review_order", range(1, len(queue_650) + 1))
    queue_650["review_stop_checkpoint"] = queue_650["primary_review_order"].map(
        lambda x: "checkpoint_500" if int(x) <= STOP_CHECKPOINT_N else "hard_cap_extension_501_650"
    )

    public_cols = [
        "clean_gold_candidate_id",
        "primary_review_order",
        "tweet_id",
        "text_for_review",
        "created_at",
        "media_present",
        "pool_storyline_id",
        "candidate_storyline_ids",
        "candidate_episode_ids",
        "candidate_atomic_ids",
        "candidate_event_card_count",
        "review_stop_checkpoint",
        "text_length_bucket",
        "is_hard_pool_source",
    ]
    private_cols = public_cols + [
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "query_level_hint",
        "exact_text_duplicate_group_id",
        "exact_text_duplicate_count",
        "duplicate_group_id",
        "source_paths",
        "url",
        "author_handle",
        "raw_record_hash",
        "sampling_order_key",
    ]

    write_df(queue_650[public_cols], OUT / "candidate_pool" / "locked_clean_gold_candidate_queue_650.csv")
    write_df(queue_650[queue_650["primary_review_order"] <= STOP_CHECKPOINT_N][public_cols], OUT / "candidate_pool" / "clean_gold_review_checkpoint_500.csv")
    write_df(queue_650[private_cols], OUT / "private" / "locked_clean_gold_candidate_queue_650_private.csv")
    write_df(event_sets, OUT / "candidate_pool" / "neutral_candidate_event_card_sets.csv")

    first_500 = queue_650[queue_650["primary_review_order"] <= STOP_CHECKPOINT_N].copy()
    dual_rows = []
    for sid, quota in DUAL_200_QUOTAS.items():
        part = first_500[first_500["pool_storyline_id"] == sid].copy()
        part["dual_sampling_key"] = [
            stable_hash("dual", SEED, r.tweet_id, r.text_norm_hash, r.text_length_bucket, r.media_present)
            for r in part.itertuples(index=False)
        ]
        dual_rows.append(part.sort_values("dual_sampling_key").head(quota))
    dual = pd.concat(dual_rows).sort_values("dual_sampling_key").reset_index(drop=True)
    dual.insert(0, "dual_subset_id", [f"EDUAL_{i:04d}" for i in range(1, len(dual) + 1)])
    dual_public_cols = ["dual_subset_id"] + public_cols
    dual_private_cols = dual_public_cols + [
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "query_level_hint",
        "exact_text_duplicate_group_id",
        "duplicate_group_id",
        "source_paths",
        "url",
        "author_handle",
        "raw_record_hash",
        "dual_sampling_key",
    ]
    write_df(dual[dual_public_cols], OUT / "dual_annotation_subset" / "dual_annotation_subset_200.csv")
    write_df(dual[["dual_subset_id", "clean_gold_candidate_id", "tweet_id", "primary_review_order", "pool_storyline_id"]], OUT / "dual_annotation_subset" / "dual_annotation_subset_200_ids.csv")
    write_df(dual[dual_private_cols], OUT / "private" / "dual_annotation_subset_200_private_key.csv")

    excluded_log_rows = []
    if final_cal_ids:
        fc = read_csv(FINAL_CAL_MERGED)
        for r in fc.itertuples(index=False):
            label_agree = str(getattr(r, "label_agree"))
            reason = "annotation_boundary_challenge_59" if label_agree.lower() != "true" else "prior_final_calibration_v1_2_not_used_for_clean_gold"
            excluded_log_rows.append(
                {
                    "tweet_id": getattr(r, "tweet_id"),
                    "excluded_from": "Expansion Clean Gold main pool",
                    "exclusion_reason": reason,
                    "source_file": pstr(FINAL_CAL_MERGED),
                    "notes": "Excluded to keep the post-v1.2 Clean Gold construction separate from the failed calibration batch.",
                }
            )
    excluded_log = pd.DataFrame(excluded_log_rows)
    write_df(excluded_log, OUT / "private" / "excluded_from_clean_gold_log.csv")
    if not boundary_challenge.empty:
        challenge_cols = [
            "calibration_id",
            "tweet_id",
            "text",
            "created_at",
            "media_present",
            "canonical_storyline_id",
            "target_core_stratum",
            "A_label",
            "B_label",
            "A_confidence",
            "B_confidence",
            "A_reason_code",
            "B_reason_code",
        ]
        write_df(boundary_challenge[[c for c in challenge_cols if c in boundary_challenge.columns]], OUT / "private" / "annotation_boundary_challenge_59.csv")

    dup_summary = (
        candidate_source_frame.groupby(["pool_storyline_id", "exact_text_duplicate_group_id"], dropna=False)
        .size()
        .reset_index(name="records_in_group")
    )
    dup_summary = dup_summary[dup_summary["exact_text_duplicate_group_id"].astype(str).str.len() > 0]
    write_df(dup_summary, OUT / "candidate_pool" / "near_duplicate_cluster_summary.csv")

    source_summary = candidate_source_frame.groupby("pool_storyline_id").agg(
        source_frame_records=("tweet_id", "count"),
        media_present_records=("media_present", lambda s: sum(normalize_bool(x) for x in s)),
        hard_pool_source_records=("is_hard_pool_source", lambda s: sum(normalize_bool(x) for x in s)),
    ).reset_index()
    queue_summary = queue_650.groupby(["pool_storyline_id", "review_stop_checkpoint"]).size().reset_index(name="queue_records")
    dual_summary = dual.groupby("pool_storyline_id").size().reset_index(name="dual_subset_records")
    write_df(source_summary, OUT / "candidate_pool" / "candidate_source_frame_summary.csv")
    write_df(queue_summary, OUT / "candidate_pool" / "locked_queue_summary.csv")
    write_df(dual_summary, OUT / "dual_annotation_subset" / "dual_subset_summary.csv")

    sampling_config = {
        "version": "expansion_clean_gold_pool_v1.0",
        "status": "frozen_before_annotation_and_blind_prediction",
        "random_seed": SEED,
        "pool_storylines": POOL_STORYLINES,
        "expansion_storylines": EXPANSION_STORYLINES,
        "queue_650_quotas": QUEUE_650_QUOTAS,
        "checkpoint_500_quotas": CHECKPOINT_500_QUOTAS,
        "dual_200_quotas": DUAL_200_QUOTAS,
        "stop_rule": {
            "checkpoint": "After 500 reviewed candidates, stop if Clean Gold reaches 500 and coverage is sufficient.",
            "hard_cap": "Do not continue beyond 650 candidates or lower inclusion standards to reach 650.",
        },
        "sampling_fields_allowed": [
            "canonical_storyline_id",
            "HARD_POOL vs ordinary source",
            "text length bucket",
            "media_present",
            "neutral candidate Event Card count",
            "exact text duplicate group",
            "source query batch",
        ],
        "sampling_fields_forbidden": [
            "GA-HEL predictions",
            "model confidence",
            "human gold labels",
            "Final Calibration candidate strata",
            "atomic_exact_candidate / episode_only_candidate / storyline_only_candidate / none_candidate",
            "main annotator results",
        ],
        "excluded_final_calibration_v1_2_tweets": len(final_cal_ids),
        "annotation_boundary_challenge_tweets": len(boundary_challenge_ids),
    }
    (OUT / "private" / "sampling_config.json").write_text(json.dumps(sampling_config, ensure_ascii=False, indent=2), encoding="utf-8")

    input_hashes = []
    for path in [
        CANONICAL,
        PLACEMENT_SUMMARY,
        EVENT_CARD_DIR / "storylines_v3_2_frozen.csv",
        EVENT_CARD_DIR / "episodes_v3_2_frozen.csv",
        EVENT_CARD_DIR / "atomic_events_v3_2_frozen.csv",
        EVENT_CARD_DIR / "event_card_registry_6storyline_v1.0_frozen.json",
        FINAL_CAL_MERGED,
    ]:
        if path.exists():
            input_hashes.append(
                {
                    "path": pstr(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "role": "input",
                }
            )
    write_df(pd.DataFrame(input_hashes), OUT / "source_snapshot" / "input_file_hashes.csv")

    all_output_files = sorted([p for p in OUT.rglob("*") if p.is_file()])
    # Manifest and hash table are written after this first pass, then refreshed below.
    file_hash_rows = [
        {
            "relative_path": str(p.relative_to(OUT)).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in all_output_files
        if p.name not in {"expansion_clean_gold_pool_v1_0_manifest.json", "expansion_clean_gold_pool_v1_0_file_hashes.csv"}
    ]
    write_df(pd.DataFrame(file_hash_rows), OUT / "expansion_clean_gold_pool_v1_0_file_hashes.csv")
    file_hash_table_sha = sha256_file(OUT / "expansion_clean_gold_pool_v1_0_file_hashes.csv")

    manifest = {
        "version": "expansion_clean_gold_pool_v1.0",
        "status": "frozen_before_annotation_and_blind_prediction",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "method_freeze_dependency": pstr(EXPANSION_ROOT / "25_method_freeze_v1_0" / "gahel_method_freeze_v1_0_manifest.json"),
        "event_card_version": "event_card_v3.2",
        "annotation_protocol_version": "v1.1",
        "canonical_input": pstr(CANONICAL),
        "source_frame_records": int(len(candidate_source_frame)),
        "locked_clean_gold_queue_records": int(len(queue_650)),
        "checkpoint_records": STOP_CHECKPOINT_N,
        "hard_cap_records": HARD_CAP_N,
        "dual_subset_records": int(len(dual)),
        "final_calibration_v1_2_records_excluded_from_clean_gold": len(final_cal_ids),
        "annotation_boundary_challenge_records": len(boundary_challenge_ids),
        "queue_650_quotas": QUEUE_650_QUOTAS,
        "dual_200_quotas": DUAL_200_QUOTAS,
        "gold_label_distribution": "unknown; no Gold labels used for sampling",
        "blind_prediction_policy": "Run frozen methods on locked_clean_gold_candidate_queue_650 before Clean Gold labels are produced; keep predictions hidden from reviewers.",
        "file_hashes": "expansion_clean_gold_pool_v1_0_file_hashes.csv",
        "file_hashes_sha256": file_hash_table_sha,
    }
    (OUT / "expansion_clean_gold_pool_v1_0_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Expansion Clean Gold Pool v1.0

## Status

`frozen_before_annotation_and_blind_prediction`

This pool is frozen after `25_method_freeze_v1_0` and before Expansion Clean Gold annotation.

## Scope

- Expansion Storylines: `{', '.join(EXPANSION_STORYLINES)}`
- Hard Pool: included as open-scope and hard-negative source
- Pilot Storylines: excluded from Expansion Evaluation Set

## Counts

- Source frame records: `{len(candidate_source_frame)}`
- Locked Clean Gold candidate queue: `{len(queue_650)}`
- Stop checkpoint: first `{STOP_CHECKPOINT_N}`
- Hard cap: `{HARD_CAP_N}`
- Fixed dual-annotation subset: `{len(dual)}`
- Final Calibration v1.2 tweets excluded from Clean Gold main pool: `{len(final_cal_ids)}`
- Annotation Boundary Challenge records: `{len(boundary_challenge_ids)}`

## Locked Queue Quotas

| Pool Storyline | Queue 650 | First 500 | Dual 200 |
|---|---:|---:|---:|
""" + "\n".join(
        f"| `{sid}` | {QUEUE_650_QUOTAS[sid]} | {CHECKPOINT_500_QUOTAS[sid]} | {DUAL_200_QUOTAS[sid]} |"
        for sid in POOL_STORYLINES
    ) + f"""

## Sampling Rules

Used non-Gold fields only:

- Storyline / HARD_POOL source;
- text length bucket;
- media_present;
- neutral candidate Event Card count;
- exact text duplicate group;
- source query batch.

Forbidden and not used:

- GA-HEL predictions;
- model confidence;
- human Gold labels;
- Final Calibration candidate strata;
- `atomic_exact_candidate`, `episode_only_candidate`, `storyline_only_candidate`, `none_candidate`;
- main annotator results.

## Stop Rule

Review proceeds in fixed queue order. After the first 500 candidates, stop if Clean Gold reaches 500 and coverage is sufficient. If not, continue in fixed order up to 650. Do not lower inclusion standards to reach 650.

## Boundary Challenge

The 59 Final Calibration v1.2 disagreement records are archived as `Annotation Boundary Challenge` and are not part of the Clean Gold main pool.

## Next Step

Run frozen methods on `candidate_pool/locked_clean_gold_candidate_queue_650.csv` and freeze blind predictions before reviewer packages are distributed.
"""
    (OUT / "expansion_clean_gold_pool_v1_0_report.md").write_text(report, encoding="utf-8")

    # Refresh file hashes after manifest/report are present. Exclude the manifest
    # and the hash table itself so the digest is stable and directly verifiable.
    all_output_files = sorted([p for p in OUT.rglob("*") if p.is_file()])
    file_hash_rows = [
        {
            "relative_path": str(p.relative_to(OUT)).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in all_output_files
        if p.name not in {"expansion_clean_gold_pool_v1_0_file_hashes.csv", "expansion_clean_gold_pool_v1_0_manifest.json"}
    ]
    write_df(pd.DataFrame(file_hash_rows), OUT / "expansion_clean_gold_pool_v1_0_file_hashes.csv")
    final_file_hash_table_sha = sha256_file(OUT / "expansion_clean_gold_pool_v1_0_file_hashes.csv")
    manifest["file_hashes_sha256"] = final_file_hash_table_sha
    (OUT / "expansion_clean_gold_pool_v1_0_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out_dir": pstr(OUT),
        "source_frame_records": len(candidate_source_frame),
        "queue_650_records": len(queue_650),
        "checkpoint_500_records": len(queue_650[queue_650["primary_review_order"] <= STOP_CHECKPOINT_N]),
        "dual_subset_records": len(dual),
        "excluded_final_calibration_records": len(final_cal_ids),
        "annotation_boundary_challenge_records": len(boundary_challenge_ids),
        "file_hashes_sha256": final_file_hash_table_sha,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
