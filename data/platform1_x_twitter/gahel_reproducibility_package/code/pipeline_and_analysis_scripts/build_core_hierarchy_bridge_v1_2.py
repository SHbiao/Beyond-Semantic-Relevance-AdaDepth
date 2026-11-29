import csv
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
V11B_POOL = BASE / "21_cleaner_bridge_v1_1b_eligibility" / "eligibility_analysis" / "cleaner_bridge_v1_1b_joint_eligible_pool.csv"
V11C_POOL = BASE / "22_cleaner_bridge_v1_1c_targeted_supplement" / "eligibility_analysis" / "cleaner_bridge_v1_1c_new_joint_eligible_pool.csv"
V11C_REPORT = BASE / "22_cleaner_bridge_v1_1c_targeted_supplement" / "eligibility_analysis" / "cleaner_bridge_v1_1c_eligibility_report.md"
FROZEN = BASE / "14_event_card_v3_2_frozen"
PROTO = BASE / "18_protocol_v1_1_final_and_bridge_prep"
BRIDGE19 = BASE / "19_bridge_calibration_30_v1_1"
OUT = BASE / "23_core_hierarchy_bridge_v1_2"

SEED = 20260722_4
TARGETS = {
    ("atomic_vs_episode", "atomic_side"): 5,
    ("atomic_vs_episode", "episode_side"): 5,
    ("episode_vs_storyline", "episode_side"): 5,
    ("episode_vs_storyline", "storyline_side"): 5,
    ("storyline_vs_none", "clean_none_side"): 3,
    ("storyline_vs_none", "event_anchored_reaction_watch"): 3,
}
CORE_LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]
CONFIDENCE = ["high", "medium", "low"]
REASON_CODES = [
    "event_proposition_present",
    "entity_mention_only",
    "episode_discriminator_present",
    "episode_discriminator_missing",
    "atomic_minimum_sufficient",
    "atomic_discriminator_missing",
    "deletion_test_retreat",
    "scope_outside_registry",
    "insufficient_context",
    "other",
]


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


def normalize_side(row: dict) -> str:
    family = row.get("intended_boundary_family", "")
    side = row.get("intended_candidate_side", "")
    if family == "atomic_vs_episode" and side == "atomic_or_episode":
        return "atomic_side"
    return side


def score(row: dict) -> tuple:
    try:
        base = int(float(row.get("candidate_generation_score") or row.get("event_proposition_score") or 0))
    except ValueError:
        base = 0
    return (-base, row.get("canonical_storyline_id", ""), row.get("eligibility_id", ""))


def load_pool() -> list[dict]:
    rows = []
    for source_name, path in [("v1.1b_reserve", V11B_POOL), ("v1.1c_joint", V11C_POOL)]:
        for row in read_csv(path):
            row = dict(row)
            row["pool_source"] = source_name
            row["normalized_candidate_side"] = normalize_side(row)
            row["source_eligibility_id"] = row.get("eligibility_id", "")
            rows.append(row)
    return rows


def select_bridge_rows(pool: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    selected = []
    used_tweet_ids, used_hashes = set(), set()
    story_counts = Counter()

    by_key = defaultdict(list)
    for row in pool:
        row["_rand"] = rng.random()
        by_key[(row.get("intended_boundary_family", ""), row.get("normalized_candidate_side", ""))].append(row)

    for key, target in TARGETS.items():
        candidates = sorted(by_key[key], key=lambda r: (story_counts[r.get("canonical_storyline_id", "")], score(r), r["_rand"]))
        picked = 0
        for row in candidates:
            tid = str(row.get("tweet_id") or "")
            th = row.get("text_hash", "")
            if tid in used_tweet_ids or th in used_hashes:
                continue
            selected.append(row)
            used_tweet_ids.add(tid)
            if th:
                used_hashes.add(th)
            story_counts[row.get("canonical_storyline_id", "")] += 1
            picked += 1
            if picked >= target:
                break
        if picked < target:
            raise RuntimeError(f"Insufficient rows for {key}: {picked}/{target}")

    selected.sort(key=lambda r: (r.get("intended_boundary_family", ""), r.get("normalized_candidate_side", ""), r.get("canonical_storyline_id", ""), r["_rand"]))
    for i, row in enumerate(selected, 1):
        row["core_bridge_sample_id"] = f"CORE26_{i:03d}"
    return selected


def write_reviewer_package(root: Path, reviewer: str, shared_files: list[Path], reviewer_csv: Path) -> Path:
    pkg_root = root / f"Core_Bridge_26_Reviewer_{reviewer}"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    (pkg_root / "shared").mkdir(parents=True)
    (pkg_root / f"reviewer_{reviewer}").mkdir(parents=True)
    for file in shared_files:
        shutil.copy2(file, pkg_root / "shared" / file.name)
    shutil.copy2(reviewer_csv, pkg_root / f"reviewer_{reviewer}" / reviewer_csv.name)
    zip_path = root / f"Core_Bridge_26_Reviewer_{reviewer}.zip"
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

    pool = load_pool()
    selected = select_bridge_rows(pool)

    master_fields = [
        "core_bridge_sample_id",
        "source_eligibility_id",
        "pool_source",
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
        "intended_boundary_family",
        "intended_candidate_side",
        "normalized_candidate_side",
        "target_episode_id",
        "candidate_atomic_id",
        "text_hash",
        "A_relation_to_event",
        "B_relation_to_event",
        "A_relation_group",
        "B_relation_group",
    ]
    master_rows = [{field: row.get(field, "") for field in master_fields} for row in selected]
    write_csv(OUT / "master" / "core_hierarchy_bridge_26_master.csv", master_rows, master_fields)

    private_fields = master_fields + [
        "candidate_generation_score",
        "candidate_generation_reason",
        "candidate_generation_explanation",
        "core_object_found",
        "action_or_state_change_found",
        "sibling_discriminator_found",
        "episode_discriminator_found",
        "event_proposition_score",
        "source_paths",
        "A_eligibility_reason",
        "B_eligibility_reason",
    ]
    private_rows = [{field: row.get(field, "") for field in private_fields} for row in selected]
    write_csv(OUT / "private" / "core_bridge_sampling_strata_private.csv", private_rows, private_fields)

    reviewer_fields = [
        "core_bridge_sample_id",
        "text",
        "created_at",
        "media_present",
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
    reviewer_rows = []
    for row in master_rows:
        reviewer_rows.append({
            "core_bridge_sample_id": row["core_bridge_sample_id"],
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
    reviewer_a = OUT / "reviewer_distribution" / "core_hierarchy_bridge_26_reviewer_A.csv"
    reviewer_b = OUT / "reviewer_distribution" / "core_hierarchy_bridge_26_reviewer_B.csv"
    write_csv(reviewer_a, reviewer_rows, reviewer_fields)
    write_csv(reviewer_b, reviewer_rows, reviewer_fields)

    # Public shared files.
    shutil.copy2(PROTO / "protocol" / "annotation_protocol_v1_1_final.md", OUT / "public_protocol" / "annotation_protocol_v1_1_final.md")
    shutil.copy2(BRIDGE19 / "public_protocol" / "frozen_registry_reference.json", OUT / "public_protocol" / "frozen_registry_reference.json")
    shutil.copy2(FROZEN / "IFT2_generic_loss_fallback_policy.md", OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md")

    instructions = OUT / "public_protocol" / "core_hierarchy_bridge_annotation_instructions.md"
    instructions.write_text(
        "\n".join([
            "# Core Hierarchy Bridge v1.2 Annotation Instructions",
            "",
            "This is a 26-row core hierarchy bridge. It evaluates the stable single-event hierarchy only. Multi-event is not part of this bridge and should not be forced.",
            "",
            "Use only the post text, `created_at`, `media_present`, Protocol v1.1, the frozen registry reference, and the IFT2 fallback policy. Do not use external search, URLs, images, AI tools, query folders, or other annotators.",
            "",
            "Allowed `reviewer_label` values:",
            "",
            *[f"- `{label}`" for label in CORE_LABELS],
            "",
            "Use `atomic_exact` only when the post contains participant/object + action/result/state change + sibling-Atomic discriminating evidence.",
            "",
            "Use `episode_only` when the post can be uniquely assigned to an Episode but lacks Atomic-specific evidence.",
            "",
            "Use `storyline_only` when the post supports a registered Storyline but lacks a unique Episode discriminator.",
            "",
            "Use `none` when the post does not support any registered event proposition in the frozen registry.",
            "",
            "If a row seems multi-event or ambiguous, do not invent a new label. Apply the conservative single-event decision if possible; otherwise choose the highest defensible parent level and explain in `review_notes`. Mark `systematic_rule_defect=true` only if Protocol v1.1 cannot handle the row consistently.",
            "",
            "Allowed `review_confidence` values:",
            "",
            *[f"- `{value}`" for value in CONFIDENCE],
            "",
            "Allowed `primary_reason_code` values:",
            "",
            *[f"- `{value}`" for value in REASON_CODES],
            "",
            "Save completed files as:",
            "",
            "- `core_hierarchy_bridge_26_reviewer_A_completed.csv`",
            "- `core_hierarchy_bridge_26_reviewer_B_completed.csv`",
            "",
        ]),
        encoding="utf-8",
    )

    decision_record = OUT / "core_bridge_v1_2_decision_record.md"
    decision_record.write_text(
        "\n".join([
            "# Core Hierarchy Bridge v1.2 Decision Record",
            "",
            "Cleaner Bridge v1.1c met eligibility targets for Atomic-Episode and Episode-Storyline boundaries and v1.1b already supplied sufficient Storyline-None reserve samples. It yielded zero jointly eligible multi-event samples despite targeted screening.",
            "",
            "Therefore the balanced six-class Bridge route is terminated without lowering standards. Atomic remains part of the stable main hierarchy. Multi-event is moved to a naturally sparse set-valued diagnostic track; ambiguous remains an uncertainty/abstention state without forced quota.",
            "",
            "Core Bridge v1.2 evaluates the stable single-event hierarchy:",
            "",
            "```text",
            "atomic_exact",
            "episode_only",
            "storyline_only",
            "none",
            "```",
            "",
            "Pass criteria:",
            "",
            "- core four-class agreement >= 0.80",
            "- core four-class Cohen's kappa >= 0.60",
            "- Atomic-Episode boundary agreement >= 0.80",
            "- Episode-Storyline boundary agreement >= 0.80",
            "- Storyline-None boundary agreement >= 0.80",
            "- linkable agreement >= 0.90",
            "- hierarchical compatibility >= 0.85",
            "- systematic_rule_defect = 0",
            "",
            "If Core Bridge fails, stop protocol patching and move to native factorized Gold fields.",
            "",
        ]),
        encoding="utf-8",
    )

    shared = [
        OUT / "public_protocol" / "annotation_protocol_v1_1_final.md",
        instructions,
        OUT / "public_protocol" / "frozen_registry_reference.json",
        OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md",
    ]
    zip_a = write_reviewer_package(OUT / "reviewer_distribution", "A", shared, reviewer_a)
    zip_b = write_reviewer_package(OUT / "reviewer_distribution", "B", shared, reviewer_b)

    boundary_counts = Counter(r["intended_boundary_family"] for r in master_rows)
    side_counts = Counter((r["intended_boundary_family"], r["normalized_candidate_side"]) for r in master_rows)
    story_counts = Counter(r["canonical_storyline_id"] for r in master_rows)
    source_counts = Counter(r["pool_source"] for r in master_rows)

    report = OUT / "core_hierarchy_bridge_26_preparation_report.md"
    report.write_text(
        "\n".join([
            "# Core Hierarchy Bridge 26 Preparation Report",
            "",
            "## Status",
            "",
            "Core Hierarchy Bridge v1.2 is prepared for independent double annotation. It uses only strictly eligible rows from v1.1b reserve and v1.1c joint eligible pools.",
            "",
            "## Counts",
            "",
            f"- sample_count: {len(master_rows)}",
            f"- random_seed: `{SEED}`",
            "",
            "## Boundary Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(boundary_counts.items())],
            "",
            "## Boundary Side Counts",
            "",
            *[f"- {k[0]} / {k[1]}: {v}" for k, v in sorted(side_counts.items())],
            "",
            "## Storyline Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(story_counts.items())],
            "",
            "## Pool Source Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(source_counts.items())],
            "",
            "## Reviewer Packages",
            "",
            f"- Reviewer A: `{zip_a}`",
            f"- Reviewer B: `{zip_b}`",
            "",
        ]),
        encoding="utf-8",
    )

    manifest_path = OUT / "private" / "core_hierarchy_bridge_v1_2_manifest.json"
    output_files = [p for p in OUT.rglob("*") if p.is_file() and p != manifest_path]
    manifest = {
        "version": "core_hierarchy_bridge_v1.2",
        "status": "frozen_before_core_bridge_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "sample_count": len(master_rows),
        "source_pools": {
            "v1_1b_reserve": str(V11B_POOL),
            "v1_1c_joint": str(V11C_POOL),
        },
        "source_hashes": {
            "v1_1b_reserve": sha256_file(V11B_POOL),
            "v1_1c_joint": sha256_file(V11C_POOL),
            "v1_1c_report": sha256_file(V11C_REPORT),
        },
        "event_card_version": "event_card_v3.2_frozen_unchanged",
        "protocol_version": "v1.1",
        "balanced_six_class_bridge_status": "stopped_by_preregistered_rule",
        "atomic_status": "stable_main_hierarchy",
        "multi_event_status": "sparse_set_valued_diagnostic_track",
        "core_labels": CORE_LABELS,
        "boundary_counts": dict(boundary_counts),
        "side_counts": {f"{k[0]}::{k[1]}": v for k, v in side_counts.items()},
        "storyline_counts": dict(story_counts),
        "pool_source_counts": dict(source_counts),
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "sample_count": len(master_rows),
        "boundary_counts": dict(boundary_counts),
        "side_counts": {f"{k[0]}::{k[1]}": v for k, v in side_counts.items()},
        "storyline_counts": dict(story_counts),
        "pool_source_counts": dict(source_counts),
        "reviewer_A_zip": str(zip_a),
        "reviewer_B_zip": str(zip_b),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
