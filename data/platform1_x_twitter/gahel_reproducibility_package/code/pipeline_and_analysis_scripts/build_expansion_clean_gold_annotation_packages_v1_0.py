from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
POOL_DIR = BASE / "26_expansion_clean_gold_pool_v1_0"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"
PROTOCOL_DIR = BASE / "18_protocol_v1_1_final_and_bridge_prep" / "protocol"
BLIND_DIR = BASE / "27_blind_predictions_v1_0"
OUT = BASE / "28_expansion_clean_gold_annotation_v1_0"

QUEUE = POOL_DIR / "candidate_pool" / "locked_clean_gold_candidate_queue_650.csv"
QUEUE_PRIVATE = POOL_DIR / "private" / "locked_clean_gold_candidate_queue_650_private.csv"
DUAL = POOL_DIR / "dual_annotation_subset" / "dual_annotation_subset_200.csv"
DUAL_PRIVATE = POOL_DIR / "private" / "dual_annotation_subset_200_private_key.csv"
POOL_MANIFEST = POOL_DIR / "expansion_clean_gold_pool_v1_0_manifest.json"
METHOD_MANIFEST = BASE / "25_method_freeze_v1_0" / "gahel_method_freeze_v1_0_manifest.json"
BLIND_MANIFEST = BLIND_DIR / "private" / "blind_predictions_manifest.json"
EVENT_MANIFEST = EVENT_DIR / "event_card_v3_2_frozen_manifest.json"
PROTOCOL = PROTOCOL_DIR / "annotation_protocol_v1_1_final.md"
IFT2_POLICY = EVENT_DIR / "IFT2_generic_loss_fallback_policy.md"

SEED = "202607226"

REVIEWER_COLUMNS = [
    "clean_gold_id",
    "text",
    "created_at",
    "media_present",
    "gold_eligibility",
    "exclusion_reason",
    "reviewer_label",
    "selected_storyline_ids",
    "selected_episode_ids",
    "selected_atomic_ids",
    "evidence_span",
    "review_confidence",
    "primary_reason_code",
    "systematic_rule_defect",
    "review_notes",
]

ALLOWED = {
    "gold_eligibility": ["include", "exclude"],
    "exclusion_reason": [
        "insufficient_event_evidence",
        "multiple_equally_supported_paths",
        "unresolvable_context_dependency",
        "duplicate_or_near_duplicate",
        "spam_or_corruption",
        "out_of_registry_structure",
        "missing_required_content",
        "other",
    ],
    "reviewer_label": ["atomic_exact", "episode_only", "storyline_only", "none"],
    "review_confidence": ["high", "medium", "low"],
    "primary_reason_code": [
        "event_proposition_present",
        "entity_mention_only",
        "episode_discriminator_present",
        "episode_discriminator_missing",
        "atomic_minimum_sufficient",
        "atomic_discriminator_missing",
        "deletion_test_retreat",
        "scope_outside_registry",
        "insufficient_context",
        "multiple_equally_supported_paths",
        "out_of_registry_structure",
        "other",
    ],
    "systematic_rule_defect": ["true", "false"],
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pstr(path: Path) -> str:
    return str(path).replace("\\", "/")


def stable_public_id(clean_gold_candidate_id: str) -> str:
    digest = hashlib.sha256(f"{SEED}|{clean_gold_candidate_id}".encode("utf-8")).hexdigest()
    return f"ECGANN_{digest[:10].upper()}"


def stable_order_key(prefix: str, clean_gold_candidate_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{prefix}|{clean_gold_candidate_id}".encode("utf-8")).hexdigest()


def sanitize_text(text: object) -> str:
    if pd.isna(text):
        return ""
    value = str(text)
    value = re.sub(r"https?://\S+", "[URL]", value)
    value = re.sub(r"\bwww\.\S+", "[URL]", value)
    return value.strip()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def make_reviewer_rows(df: pd.DataFrame, public_map: dict[str, str]) -> list[dict]:
    rows: list[dict] = []
    for _, row in df.iterrows():
        rows.append(
            {
                "clean_gold_id": public_map[row["clean_gold_candidate_id"]],
                "text": sanitize_text(row["text_for_review"]),
                "created_at": row.get("created_at", ""),
                "media_present": row.get("media_present", ""),
                "gold_eligibility": "",
                "exclusion_reason": "",
                "reviewer_label": "",
                "selected_storyline_ids": "",
                "selected_episode_ids": "",
                "selected_atomic_ids": "",
                "evidence_span": "",
                "review_confidence": "",
                "primary_reason_code": "",
                "systematic_rule_defect": "",
                "review_notes": "",
            }
        )
    return rows


def build_event_card_view() -> None:
    shared = OUT / "shared"
    story = pd.read_csv(EVENT_DIR / "storylines_v3_2_frozen.csv")
    ep = pd.read_csv(EVENT_DIR / "episodes_v3_2_frozen.csv")
    atom = pd.read_csv(EVENT_DIR / "atomic_events_v3_2_frozen.csv")

    story_cols = ["storyline_id", "storyline_name", "description", "density_type"]
    episode_cols = [
        "episode_id",
        "storyline_id",
        "episode_title",
        "canonical_event_date",
        "boundary_note",
        "accepts_stage_unresolved_loss_mentions",
        "stage_unresolved_loss_policy",
    ]
    atomic_cols = [
        "atomic_event_id",
        "storyline_id",
        "episode_id",
        "event_type",
        "canonical_summary",
        "canonical_event_date",
        "boundary_note",
        "fallback_rule_v3_2",
        "generic_fallback_policy",
    ]

    story[story_cols].to_csv(shared / "event_cards_storylines_annotator_view.csv", index=False, encoding="utf-8-sig")
    ep[episode_cols].to_csv(shared / "event_cards_episodes_annotator_view.csv", index=False, encoding="utf-8-sig")
    atom = atom[atom["retained_as_target"].astype(str).str.lower() == "true"].copy()
    atom["boundary_note"] = atom[["boundary_clarification_v3_1", "review_reason"]].bfill(axis=1).iloc[:, 0]
    atom[atomic_cols].to_csv(shared / "event_cards_atomic_events_annotator_view.csv", index=False, encoding="utf-8-sig")

    registry = {
        "version": "expansion_reviewer_registry_v1.0",
        "event_card_version": "event_card_v3.2",
        "scope": "Expansion Clean Gold annotation: four expansion storylines only; HARD_POOL is not disclosed to reviewers.",
        "storylines": story[story_cols].fillna("").to_dict("records"),
        "episodes": ep[episode_cols].fillna("").to_dict("records"),
        "atomic_events": atom[atomic_cols].fillna("").to_dict("records"),
    }
    (shared / "frozen_registry_reference.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def write_instructions() -> None:
    instructions = OUT / "instructions"
    shared = OUT / "shared"
    instructions.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)

    raw_protocol = PROTOCOL.read_text(encoding="utf-8")
    core_protocol = """# Annotation Protocol v1.1 Core Clean Gold Operating View

Status: frozen for Expansion Clean Gold annotation. This file preserves the v1.1 evidence gates but restricts the current main task to four stable single-event labels.

Allowed `reviewer_label` values for `gold_eligibility=include`:

- `atomic_exact`
- `episode_only`
- `storyline_only`
- `none`

`multi_event` is not a balanced main-label target in this round. If a post appears to contain multiple parallel registered events, apply a conservative single-event parent label only when one unique path remains defensible; otherwise use `gold_eligibility=exclude` with `multiple_equally_supported_paths`.

`ambiguous` is not a reviewer label in this round. If a stable unique Gold cannot be formed, use `gold_eligibility=exclude` with the appropriate exclusion reason.

## Decision Tree

1. **Event proposition test.** Does the post assert, comment on, deny, question, or rely on a registered event proposition? If not, use `include + none`.
2. **Storyline test.** Can a registered Storyline be identified from text and allowed metadata? If not, use `include + none`.
3. **Episode discriminator test.** Is there evidence that uniquely identifies a registered Episode? If not, use `include + storyline_only`.
4. **Atomic minimum sufficient proposition test.** Does the post provide participant/object, concrete action/result/state change, and sibling-Atomic discriminator? If not, use `include + episode_only`.
5. **Deletion test.** Remove the candidate Atomic fact. If the main proposition still stands, use `episode_only`; if it collapses, `atomic_exact` may apply.
6. **Exclusion test.** Use `exclude` only when the sample cannot form reliable, unique, reproducible Gold.

## Atomic Descent Gate

`atomic_exact` requires all three conditions:

```text
core participant/object
+ concrete action, result, or state change
+ discriminator from sibling Atomic Events in the same Episode
```

Do not infer the missing discriminator from collection Query, date proximity, external knowledge, famous event context, or keyword overlap.

Hat-trick or whole-match scoring summaries default to `episode_only` unless one specific goal is the main proposition. If deleting any one goal leaves the claim essentially unchanged, do not label a single goal as `atomic_exact`.

## Episode Discriminator Gate

`episode_only` requires evidence for a unique registered Episode, such as opponent/match, flight-test number, launch/preorder/sales phase, legislative stage, outage/recovery phase, or another explicit phase marker.

Date alone is not sufficient unless the text also contains enough event content to make the registered Episode uniquely identifiable.

## Storyline vs None

Entity mention is not event support. The post must contain an event proposition about the registered Storyline. Product reviews, generic policy philosophy, or brand/entity mentions without a registered event proposition should be `include + none`.

## Relation to the Frozen v1.1 Protocol

This operating view is derived from the frozen Protocol v1.1 gates. It narrows the output interface for the Expansion Clean Gold core task; it does not modify Event Card v3.2 or introduce new labels.
"""
    (shared / "annotation_protocol_v1_1_core_clean_gold.md").write_text(core_protocol, encoding="utf-8")
    (OUT / "private" / "source_annotation_protocol_v1_1_final_sha256.txt").write_text(sha256_bytes(raw_protocol.encode("utf-8")) + "\n", encoding="utf-8")
    copy_file(IFT2_POLICY, shared / "IFT2_generic_loss_fallback_policy.md")

    common = """# Expansion Clean Gold Annotation Instructions v1.0

Use only the post text, `created_at`, `media_present`, Annotation Protocol v1.1, and the frozen Event Card reference files in `shared/`.

Do not use external search, original URLs, media content, AI tools, scripts, model predictions, query folders, author identity, or another reviewer.

## Core Labels

Allowed `reviewer_label` values when `gold_eligibility=include`:

- `atomic_exact`
- `episode_only`
- `storyline_only`
- `none`

`none` and `exclude` are different:

- `none`: the sample is stable and reviewable, but does not support any registered event in the frozen registry.
- `exclude`: the sample cannot form a reliable, unique, reproducible Gold annotation.

Do not use `gold_eligibility=exclude` with `reviewer_label=none`.

## Eligibility

Allowed `gold_eligibility` values:

- `include`
- `exclude`

Use `exclude` only for:

- `insufficient_event_evidence`
- `multiple_equally_supported_paths`
- `unresolvable_context_dependency`
- `duplicate_or_near_duplicate`
- `spam_or_corruption`
- `out_of_registry_structure`
- `missing_required_content`
- `other`

`out_of_registry_structure` means the post clearly concerns an event but the frozen Event Card registry has no path capable of representing it. It does not mean ordinary unrelated content; ordinary unrelated but stable content is `include + none`.

## Matrix Rules

- `include + atomic_exact`: Storyline ID, Episode ID, and Atomic ID are required and must form a valid path.
- `include + episode_only`: Storyline ID and Episode ID are required; Atomic ID must be empty.
- `include + storyline_only`: Storyline ID is required; Episode ID and Atomic ID must be empty.
- `include + none`: all Event ID fields must be empty.
- `exclude`: `reviewer_label` and all Event ID fields must be empty; `exclusion_reason` is required.

## Other Fields

Allowed `review_confidence`: `high`, `medium`, `low`.

Allowed `systematic_rule_defect`: `true`, `false`.

Mark `systematic_rule_defect=true` only when the frozen protocol or Event Card structure appears unable to handle a repeated case type. Single difficult posts are not systematic defects.

Allowed `primary_reason_code`:

- `event_proposition_present`
- `entity_mention_only`
- `episode_discriminator_present`
- `episode_discriminator_missing`
- `atomic_minimum_sufficient`
- `atomic_discriminator_missing`
- `deletion_test_retreat`
- `scope_outside_registry`
- `insufficient_context`
- `multiple_equally_supported_paths`
- `out_of_registry_structure`
- `other`

If a text appears multi-event or ambiguous, do not invent a new label. Apply the conservative single-event decision if possible. If no reliable unique Gold can be formed, use `exclude` and explain.
"""

    primary = common + """
## Primary Reviewer

You received 650 rows in the locked primary review order. Complete rows 1-500 first. After row 500, pause for the project-side checkpoint. Do not change row order, field names, or non-editable fields.

Save the completed file as:

`primary_reviewer_650_completed.csv`
"""
    secondary = common + """
## Secondary Reviewer

You received a fixed 200-row subset in an independently shuffled order. You should not know where these rows appear in the 650-row queue, whether the primary reviewer has seen them, or any model prediction.

Do not change row order, field names, or non-editable fields.

Save the completed file as:

`secondary_reviewer_200_completed.csv`
"""
    (instructions / "primary_reviewer_instructions.md").write_text(primary, encoding="utf-8")
    (instructions / "secondary_reviewer_instructions.md").write_text(secondary, encoding="utf-8")
    copy_file(instructions / "primary_reviewer_instructions.md", shared / "expansion_clean_gold_annotation_instructions.md")

    allowed_rows = [{"field": k, "allowed_value": v} for k, values in ALLOWED.items() for v in values]
    write_csv(shared / "allowed_values.csv", allowed_rows, ["field", "allowed_value"])


def make_zip(src_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir.parent))


def hash_outputs() -> str:
    hash_rows = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file():
            continue
        if path.name in {"package_hashes.csv", "annotation_manifest.json"}:
            continue
        hash_rows.append(
            {
                "relative_path": str(path.relative_to(OUT)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    write_csv(OUT / "private" / "package_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    return sha256_file(OUT / "private" / "package_hashes.csv")


def audit_reviewer_file(path: Path) -> dict:
    df = pd.read_csv(path)
    forbidden = [
        "tweet_id",
        "primary_review_order",
        "dual_subset_id",
        "pool_storyline_id",
        "candidate_storyline_ids",
        "candidate_episode_ids",
        "candidate_atomic_ids",
        "candidate_event_card_count",
        "review_stop_checkpoint",
        "is_hard_pool_source",
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "query_level_hint",
        "source_paths",
        "url",
        "author_handle",
        "raw_record_hash",
        "sampling_order_key",
        "dual_sampling_key",
        "prediction",
        "predicted_label",
        "model_confidence",
    ]
    forbidden_present = [c for c in df.columns if c in forbidden or c.lower().startswith("gahel")]
    url_cells = int(df["text"].astype(str).str.contains(r"https?://|www\.", regex=True, na=False).sum()) if "text" in df else 0
    editable_blank = int(df[["gold_eligibility", "exclusion_reason", "reviewer_label", "selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids", "evidence_span", "review_confidence", "primary_reason_code", "systematic_rule_defect", "review_notes"]].fillna("").ne("").sum().sum())
    return {
        "file": pstr(path),
        "rows": len(df),
        "columns": len(df.columns),
        "forbidden_columns": forbidden_present,
        "url_like_text_cells": url_cells,
        "pre_filled_editable_cells": editable_blank,
    }


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel in ["reviewer_distribution", "master", "dual_subset", "private", "instructions", "shared"]:
        (OUT / rel).mkdir(parents=True, exist_ok=True)

    queue = pd.read_csv(QUEUE)
    queue_private = pd.read_csv(QUEUE_PRIVATE)
    dual = pd.read_csv(DUAL)
    dual_private = pd.read_csv(DUAL_PRIVATE)

    public_map = {cid: stable_public_id(cid) for cid in queue["clean_gold_candidate_id"]}
    if len(set(public_map.values())) != len(public_map):
        raise RuntimeError("Public clean_gold_id collision.")

    primary = queue.sort_values("primary_review_order").copy()
    primary_rows = make_reviewer_rows(primary, public_map)
    primary_csv = OUT / "reviewer_distribution" / "Primary_Reviewer" / "primary_reviewer" / "primary_reviewer_650.csv"
    write_csv(primary_csv, primary_rows, REVIEWER_COLUMNS)

    dual_shuffled = dual.copy()
    dual_shuffled["secondary_order_key"] = dual_shuffled["clean_gold_candidate_id"].map(lambda x: stable_order_key("secondary", x))
    dual_shuffled = dual_shuffled.sort_values("secondary_order_key").reset_index(drop=True)
    secondary_rows = make_reviewer_rows(dual_shuffled, public_map)
    secondary_csv = OUT / "reviewer_distribution" / "Secondary_Reviewer" / "secondary_reviewer" / "secondary_reviewer_200.csv"
    write_csv(secondary_csv, secondary_rows, REVIEWER_COLUMNS)

    master = queue_private.merge(pd.DataFrame({"clean_gold_candidate_id": list(public_map.keys()), "public_clean_gold_id": list(public_map.values())}), on="clean_gold_candidate_id", how="left")
    master["text_for_review_sanitized"] = master["text_for_review"].map(sanitize_text)
    for c in REVIEWER_COLUMNS[4:]:
        master[c] = ""
    master.to_csv(OUT / "master" / "expansion_clean_gold_master_650.csv", index=False, encoding="utf-8-sig")

    dual_map = dual_private.merge(master[["clean_gold_candidate_id", "public_clean_gold_id"]], on="clean_gold_candidate_id", how="left")
    dual_map = dual_map.merge(dual_shuffled[["clean_gold_candidate_id", "secondary_order_key"]], on="clean_gold_candidate_id", how="left")
    dual_map["secondary_review_order"] = dual_map["secondary_order_key"].rank(method="first").astype(int)
    dual_map.to_csv(OUT / "dual_subset" / "dual_annotation_subset_200_private_map.csv", index=False, encoding="utf-8-sig")

    order_map = master[["public_clean_gold_id", "clean_gold_candidate_id", "primary_review_order", "tweet_id", "pool_storyline_id", "is_hard_pool_source"]].copy()
    order_map["in_dual_subset"] = order_map["clean_gold_candidate_id"].isin(set(dual["clean_gold_candidate_id"]))
    order_map = order_map.merge(dual_map[["clean_gold_candidate_id", "secondary_review_order"]], on="clean_gold_candidate_id", how="left")
    order_map.to_csv(OUT / "private" / "reviewer_order_map.csv", index=False, encoding="utf-8-sig")

    write_instructions()
    build_event_card_view()

    # Copy identical shared files into each sendable package.
    for reviewer in ["Primary_Reviewer", "Secondary_Reviewer"]:
        dst = OUT / "reviewer_distribution" / reviewer / "shared"
        dst.mkdir(parents=True, exist_ok=True)
        for item in (OUT / "shared").iterdir():
            if item.is_file():
                copy_file(item, dst / item.name)
        if reviewer == "Primary_Reviewer":
            copy_file(OUT / "instructions" / "primary_reviewer_instructions.md", dst / "reviewer_specific_instructions.md")
        else:
            copy_file(OUT / "instructions" / "secondary_reviewer_instructions.md", dst / "reviewer_specific_instructions.md")

    primary_zip = OUT / "reviewer_distribution" / "Primary_Reviewer.zip"
    secondary_zip = OUT / "reviewer_distribution" / "Secondary_Reviewer.zip"
    make_zip(OUT / "reviewer_distribution" / "Primary_Reviewer", primary_zip)
    make_zip(OUT / "reviewer_distribution" / "Secondary_Reviewer", secondary_zip)

    primary_audit = audit_reviewer_file(primary_csv)
    secondary_audit = audit_reviewer_file(secondary_csv)

    report = f"""# Expansion Clean Gold Annotation v1.0 Sendoff Check

## Status

`ready_for_human_annotation`

## Inputs

- Event Card: `event_card_v3.2`
- Annotation Protocol: `v1.1`
- Candidate pool: `26_expansion_clean_gold_pool_v1_0`
- Blind predictions: `27_blind_predictions_v1_0`, frozen before this package and not included in reviewer packages.

## Reviewer Files

| Package | Records | Order |
|---|---:|---|
| Primary Reviewer | {primary_audit['rows']} | locked primary queue order; complete rows 1-500 first |
| Secondary Reviewer | {secondary_audit['rows']} | independently shuffled fixed dual subset |

## Field Policy

`none` is a valid included label for stable samples outside the frozen event registry. `exclude` is only for samples that cannot form reliable Gold.

## Leakage Audit

| File | Forbidden columns | URL-like text cells | Prefilled editable cells |
|---|---:|---:|---:|
| Primary CSV | {len(primary_audit['forbidden_columns'])} | {primary_audit['url_like_text_cells']} | {primary_audit['pre_filled_editable_cells']} |
| Secondary CSV | {len(secondary_audit['forbidden_columns'])} | {secondary_audit['url_like_text_cells']} | {secondary_audit['pre_filled_editable_cells']} |

Reviewer packages do not include predictions, model scores, query IDs, URLs as fields, author handles, source paths, HARD_POOL identity, original queue IDs, private manifests, or Gold target distributions.

## Checkpoint Policy

Primary reviewer pauses after row 500. The continuation decision may use only inclusion count, source/storyline coverage, NONE/linkable coverage, and exclusion rate. It must not use model outputs, label balance targets, or method performance.
"""
    (OUT / "sendoff_check_report.md").write_text(report, encoding="utf-8")

    hash_sha = hash_outputs()
    manifest = {
        "version": "expansion_clean_gold_annotation_v1.0",
        "status": "ready_for_human_annotation",
        "created_at": now_iso(),
        "event_card_version": "event_card_v3.2",
        "annotation_protocol_version": "v1.1",
        "core_labels": ["atomic_exact", "episode_only", "storyline_only", "none"],
        "gold_eligibility_values": ALLOWED["gold_eligibility"],
        "none_exclude_policy": {
            "none": "stable included sample that supports no frozen registry event",
            "exclude": "sample cannot form reliable, unique, reproducible Gold",
        },
        "primary_records": len(primary_rows),
        "secondary_records": len(secondary_rows),
        "primary_checkpoint_row": 500,
        "primary_hard_cap": 650,
        "reviewer_id_policy": "public clean_gold_id is deterministic hash; original queue order IDs are private",
        "blind_predictions_hidden_from_reviewers": True,
        "prediction_dependency": pstr(BLIND_MANIFEST),
        "candidate_pool_dependency": pstr(POOL_MANIFEST),
        "method_freeze_dependency": pstr(METHOD_MANIFEST),
        "event_card_manifest": pstr(EVENT_MANIFEST),
        "package_hashes": "private/package_hashes.csv",
        "package_hashes_sha256": hash_sha,
        "sendable_packages": {
            "primary": pstr(primary_zip),
            "secondary": pstr(secondary_zip),
        },
        "audits": {"primary": primary_audit, "secondary": secondary_audit},
    }
    (OUT / "private" / "annotation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out_dir": str(OUT).replace("\\", "/"),
        "status": "ready_for_human_annotation",
        "primary_rows": len(primary_rows),
        "secondary_rows": len(secondary_rows),
        "package_hashes_sha256": hash_sha,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
