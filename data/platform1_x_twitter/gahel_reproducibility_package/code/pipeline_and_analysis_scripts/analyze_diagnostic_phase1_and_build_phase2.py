import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
DIAG = BASE / "16_final_gold_protocol_v1_1_diagnosis"
COMPLETED = DIAG / "diagnostic_expert_phase1_blind_completed.csv"
PRIVATE_KEY = DIAG / "private" / "diagnostic_disagreement_58_private_key_with_AB.csv"
OUT = DIAG / "phase1_analysis_and_phase2_root_cause"

VALID_LABELS = {"atomic_exact", "episode_only", "storyline_only", "multi_event", "ambiguous", "none"}
VALID_SCOPE = {"linkable", "none", "ambiguous"}
VALID_DEEPEST = {"atomic", "episode", "storyline", "not_applicable"}
VALID_MULTIPLICITY = {"single", "multi", "not_applicable"}
VALID_CONF = {"high", "medium", "low"}
VALID_BOOL = {"true", "false"}
LINKABLE = {"atomic_exact", "episode_only", "storyline_only", "multi_event"}
ROOT_CAUSES = [
    "atomic_evidence_threshold",
    "episode_scope_overextension",
    "storyline_scope_overextension",
    "entity_mention_vs_event_support",
    "implicit_fact_inference",
    "parent_child_granularity",
    "open_scope_false_link",
    "multi_event_under_detection",
    "ambiguous_overuse_or_underuse",
    "reviewer_instruction_misread",
    "candidate_definition_issue",
    "sample_intrinsic_ambiguity",
    "other",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def norm(value: str) -> str:
    return (value or "").strip()


def bool_norm(value: str) -> str:
    return norm(value).lower()


def infer_boundary(a_label: str, b_label: str, diag_label: str) -> str:
    labels = {a_label, b_label, diag_label}
    if "atomic_exact" in labels and "episode_only" in labels:
        return "atomic_vs_episode"
    if "episode_only" in labels and "storyline_only" in labels:
        return "episode_vs_storyline"
    if ("none" in labels or "ambiguous" in labels) and any(x in labels for x in LINKABLE):
        return "storyline_or_event_vs_none"
    if "multi_event" in labels:
        return "multi_event_or_ambiguous"
    if "storyline_only" in labels and "none" in labels:
        return "storyline_vs_none"
    return "other"


def suggested_root_cause(a_label: str, b_label: str, diag_label: str, flat_unique: str, alt: str) -> str:
    labels = {a_label, b_label, diag_label}
    if flat_unique == "false" or alt:
        if "atomic_exact" in labels and "episode_only" in labels:
            return "atomic_evidence_threshold"
        if "episode_only" in labels and "storyline_only" in labels:
            return "episode_scope_overextension"
        if "storyline_only" in labels and "none" in labels:
            return "storyline_scope_overextension"
        return "sample_intrinsic_ambiguity"
    if diag_label == "none" and any(x in labels for x in LINKABLE):
        return "entity_mention_vs_event_support"
    if diag_label == "storyline_only" and "episode_only" in labels:
        return "episode_scope_overextension"
    if diag_label == "episode_only" and "atomic_exact" in labels:
        return "atomic_evidence_threshold"
    if diag_label == "episode_only" and "storyline_only" in labels:
        return "parent_child_granularity"
    return "parent_child_granularity"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_csv(COMPLETED)
    private = {r["diagnostic_id"]: r for r in read_csv(PRIVATE_KEY)}

    validation_errors = []
    required_always = [
        "diagnostic_id",
        "calibration_id",
        "adjudicated_scope_status",
        "adjudicated_deepest_level",
        "adjudicated_multiplicity",
        "adjudicated_six_class_label",
        "evidence_span",
        "adjudication_confidence",
        "flat_label_uniquely_determinable",
        "intrinsic_hierarchical_ambiguity",
        "systematic_event_card_defect",
        "adjudication_reason",
    ]
    seen_diag = set()
    seen_cal = set()
    for row in rows:
        did = row.get("diagnostic_id", "")
        cid = row.get("calibration_id", "")
        if did in seen_diag:
            validation_errors.append(f"duplicate diagnostic_id={did}")
        if cid in seen_cal:
            validation_errors.append(f"duplicate calibration_id={cid}")
        seen_diag.add(did)
        seen_cal.add(cid)
        for field in required_always:
            if not norm(row.get(field, "")):
                validation_errors.append(f"{did}: missing {field}")
        label = norm(row.get("adjudicated_six_class_label", ""))
        scope = norm(row.get("adjudicated_scope_status", ""))
        deepest = norm(row.get("adjudicated_deepest_level", ""))
        multiplicity = norm(row.get("adjudicated_multiplicity", ""))
        conf = norm(row.get("adjudication_confidence", ""))
        if label not in VALID_LABELS:
            validation_errors.append(f"{did}: invalid adjudicated_six_class_label={label}")
        if scope not in VALID_SCOPE:
            validation_errors.append(f"{did}: invalid adjudicated_scope_status={scope}")
        if deepest not in VALID_DEEPEST:
            validation_errors.append(f"{did}: invalid adjudicated_deepest_level={deepest}")
        if multiplicity not in VALID_MULTIPLICITY:
            validation_errors.append(f"{did}: invalid adjudicated_multiplicity={multiplicity}")
        if conf not in VALID_CONF:
            validation_errors.append(f"{did}: invalid adjudication_confidence={conf}")
        for field in ["flat_label_uniquely_determinable", "intrinsic_hierarchical_ambiguity", "systematic_event_card_defect"]:
            if bool_norm(row.get(field, "")) not in VALID_BOOL:
                validation_errors.append(f"{did}: invalid {field}={row.get(field, '')!r}")
        if label in LINKABLE and not norm(row.get("adjudicated_target_event_ids", "")):
            validation_errors.append(f"{did}: linkable label without adjudicated_target_event_ids")
        if label in {"none", "ambiguous"} and norm(row.get("adjudicated_target_event_ids", "")):
            validation_errors.append(f"{did}: non-linkable label with adjudicated_target_event_ids")

    merged = []
    phase2 = []
    for row in rows:
        did = row["diagnostic_id"]
        pk = private.get(did, {})
        a_label = pk.get("A_label", "")
        b_label = pk.get("B_label", "")
        diag_label = row.get("adjudicated_six_class_label", "")
        equals = "neither"
        if diag_label == a_label and diag_label == b_label:
            equals = "both"
        elif diag_label == a_label:
            equals = "A"
        elif diag_label == b_label:
            equals = "B"
        boundary = infer_boundary(a_label, b_label, diag_label)
        suggested = suggested_root_cause(
            a_label,
            b_label,
            diag_label,
            bool_norm(row.get("flat_label_uniquely_determinable", "")),
            row.get("alternative_valid_label", ""),
        )
        merged_row = {
            **pk,
            **{f"expert_{k}": v for k, v in row.items() if k not in {"diagnostic_id", "calibration_id", "text", "created_at", "media_present"}},
            "diagnostic_id": did,
            "calibration_id": row["calibration_id"],
            "text": row.get("text", ""),
            "created_at": row.get("created_at", ""),
            "media_present": row.get("media_present", ""),
            "expert_equals": equals,
            "boundary_family": boundary,
            "suggested_root_cause": suggested,
            "diagnostic_reference_only": "true",
            "gold_label": "false",
        }
        merged.append(merged_row)
        phase2.append({
            "diagnostic_id": did,
            "calibration_id": row["calibration_id"],
            "text": row.get("text", ""),
            "A_label": a_label,
            "B_label": b_label,
            "expert_label": diag_label,
            "A_event_ids": "|".join(x for x in [pk.get("A_storyline_ids", ""), pk.get("A_episode_ids", ""), pk.get("A_atomic_ids", "")] if x),
            "B_event_ids": "|".join(x for x in [pk.get("B_storyline_ids", ""), pk.get("B_episode_ids", ""), pk.get("B_atomic_ids", "")] if x),
            "expert_event_ids": row.get("adjudicated_target_event_ids", ""),
            "expert_reason": row.get("adjudication_reason", ""),
            "flat_label_uniquely_determinable": bool_norm(row.get("flat_label_uniquely_determinable", "")),
            "alternative_valid_label": row.get("alternative_valid_label", ""),
            "boundary_family": boundary,
            "suggested_root_cause": suggested,
            "final_root_cause": "",
            "root_cause_options": "|".join(ROOT_CAUSES),
            "protocol_v1_1_rule_implication": "",
            "example_candidate_for_protocol": "",
            "diagnostic_reference_only": "true",
            "gold_label": "false",
        })

    label_counts = Counter(r.get("adjudicated_six_class_label", "") for r in rows)
    scope_counts = Counter(r.get("adjudicated_scope_status", "") for r in rows)
    deepest_counts = Counter(r.get("adjudicated_deepest_level", "") for r in rows)
    boundary_counts = Counter(r["boundary_family"] for r in merged)
    expert_equals_counts = Counter(r["expert_equals"] for r in merged)
    flat_false = sum(bool_norm(r.get("flat_label_uniquely_determinable", "")) == "false" for r in rows)
    intrinsic_true = sum(bool_norm(r.get("intrinsic_hierarchical_ambiguity", "")) == "true" for r in rows)
    event_defect_true = sum(bool_norm(r.get("systematic_event_card_defect", "")) == "true" for r in rows)

    merged_fields = sorted({k for r in merged for k in r.keys()})
    phase2_fields = [
        "diagnostic_id",
        "calibration_id",
        "text",
        "A_label",
        "B_label",
        "expert_label",
        "A_event_ids",
        "B_event_ids",
        "expert_event_ids",
        "expert_reason",
        "flat_label_uniquely_determinable",
        "alternative_valid_label",
        "boundary_family",
        "suggested_root_cause",
        "final_root_cause",
        "root_cause_options",
        "protocol_v1_1_rule_implication",
        "example_candidate_for_protocol",
        "diagnostic_reference_only",
        "gold_label",
    ]
    write_csv(OUT / "diagnostic_phase1_merged_with_AB_private.csv", merged, merged_fields)
    write_csv(OUT / "diagnostic_phase2_root_cause_queue.csv", phase2, phase2_fields)
    write_csv(
        OUT / "diagnostic_phase1_label_distribution.csv",
        [{"metric": "expert_six_class", "value": k, "count": v} for k, v in sorted(label_counts.items())]
        + [{"metric": "scope_status", "value": k, "count": v} for k, v in sorted(scope_counts.items())]
        + [{"metric": "deepest_level", "value": k, "count": v} for k, v in sorted(deepest_counts.items())]
        + [{"metric": "boundary_family", "value": k, "count": v} for k, v in sorted(boundary_counts.items())]
        + [{"metric": "expert_equals", "value": k, "count": v} for k, v in sorted(expert_equals_counts.items())],
        ["metric", "value", "count"],
    )

    metrics = {
        "rows": len(rows),
        "validation_error_count": len(validation_errors),
        "label_distribution": dict(label_counts),
        "scope_distribution": dict(scope_counts),
        "deepest_distribution": dict(deepest_counts),
        "boundary_family_distribution": dict(boundary_counts),
        "expert_equals_distribution": dict(expert_equals_counts),
        "flat_label_uniquely_determinable_false_n": flat_false,
        "flat_label_uniquely_determinable_false_rate": flat_false / len(rows),
        "intrinsic_hierarchical_ambiguity_true_n": intrinsic_true,
        "systematic_event_card_defect_true_n": event_defect_true,
    }
    (OUT / "diagnostic_phase1_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "diagnostic_phase1_validation_errors.txt").write_text("\n".join(validation_errors) if validation_errors else "validation_errors=0\n", encoding="utf-8")

    protocol_targets = OUT / "protocol_v1_1_revision_targets.md"
    protocol_targets.write_text(
        "\n".join([
            "# Protocol v1.1 Revision Targets from Phase 1 Diagnosis",
            "",
            "## Main Findings",
            "",
            f"- Expert labels among 58 disagreements: {dict(label_counts)}",
            f"- Deepest levels: {dict(deepest_counts)}",
            f"- Not uniquely determinable: {flat_false}/{len(rows)} = {flat_false / len(rows):.3f}",
            f"- Intrinsic hierarchical ambiguity: {intrinsic_true}",
            f"- Systematic Event Card defect: {event_defect_true}",
            "",
            "## Required v1.1 Clarifications",
            "",
            "1. Add an explicit event proposition test before any event linking.",
            "2. Require episode-discriminating evidence before `episode_only`; otherwise use `storyline_only` if only the broader Storyline is supported.",
            "3. Require minimum sufficient Atomic proposition: participant/object + action/result/state change + sibling discriminator.",
            "4. Use deletion test to decide `atomic_exact` vs `episode_only`.",
            "5. Add paired positive/negative examples for Atomic vs Episode, Episode vs Storyline, and Storyline vs None.",
            "6. Treat hat-trick summaries as `episode_only` unless one specific goal is the main proposition.",
            "7. Clarify EU AI Act general Act discussion vs specific legislative stage, including when dates are sufficient or insufficient.",
            "",
            "## Recommended Bridge Calibration",
            "",
            "Do not generate a new 120-row calibration yet. First run a 30-row bridge calibration after protocol v1.1 examples are drafted.",
            "",
        ]),
        encoding="utf-8",
    )

    report = OUT / "diagnostic_phase1_summary_report.md"
    report.write_text(
        "\n".join([
            "# Diagnostic Phase 1 Summary Report",
            "",
            "## Completeness",
            "",
            f"- Rows: {len(rows)}",
            f"- Validation errors: {len(validation_errors)}",
            "",
            "## Expert Diagnostic Labels",
            "",
            *[f"- {k}: {v}" for k, v in sorted(label_counts.items())],
            "",
            "## Scope and Deepest Level",
            "",
            f"- Scope: {dict(scope_counts)}",
            f"- Deepest: {dict(deepest_counts)}",
            "",
            "## Ambiguity and Defect Checks",
            "",
            f"- `flat_label_uniquely_determinable=false`: {flat_false}/{len(rows)} = {flat_false / len(rows):.3f}",
            f"- `intrinsic_hierarchical_ambiguity=true`: {intrinsic_true}",
            f"- `systematic_event_card_defect=true`: {event_defect_true}",
            "",
            "## A/B Alignment",
            "",
            f"- Expert equals distribution: {dict(expert_equals_counts)}",
            f"- Boundary family distribution: {dict(boundary_counts)}",
            "",
            "## Interpretation",
            "",
            "The diagnostic review supports the earlier conclusion: Event Card structure is not the failure point. The main issue is operational evidence sufficiency for granularity, especially Episode-vs-Storyline and Episode-vs-Atomic thresholds.",
            "",
        ]),
        encoding="utf-8",
    )

    # Build phase2 root-cause coding package, now intentionally non-blind with A/B and expert labels.
    phase2_dir = OUT / "phase2_root_cause_package"
    phase2_dir.mkdir(parents=True, exist_ok=True)
    for src in [
        OUT / "diagnostic_phase2_root_cause_queue.csv",
        DIAG / "granularity_root_cause_taxonomy.md",
        protocol_targets,
    ]:
        if src.exists():
            target = phase2_dir / src.name
            if target.exists():
                target.unlink()
            target.write_bytes(src.read_bytes())
    instructions = phase2_dir / "phase2_root_cause_instructions.md"
    instructions.write_text(
        "\n".join([
            "# Phase 2 Root Cause Coding Instructions",
            "",
            "This phase is not blind: A/B labels and the expert diagnostic label are visible.",
            "",
            "For each row, fill:",
            "- `final_root_cause` using the taxonomy;",
            "- `protocol_v1_1_rule_implication`; and",
            "- `example_candidate_for_protocol` as `true` or `false`.",
            "",
            "These labels are diagnostic references only. They are not Gold labels and must not be used as final test data.",
            "",
        ]),
        encoding="utf-8",
    )
    zip_path = OUT / "diagnostic_phase2_root_cause_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in phase2_dir.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(OUT))

    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    manifest = {
        "version": "diagnostic_phase1_analysis_and_phase2_root_cause_v1.0",
        "status": "phase1_analyzed_phase2_ready",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_completed_file": str(COMPLETED),
        "source_completed_sha256": sha256_file(COMPLETED),
        "private_key_sha256": sha256_file(PRIVATE_KEY),
        "metrics": metrics,
        "phase2_package": str(zip_path),
        "phase2_package_sha256": sha256_file(zip_path),
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.is_file()},
    }
    (OUT / "diagnostic_phase1_phase2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
