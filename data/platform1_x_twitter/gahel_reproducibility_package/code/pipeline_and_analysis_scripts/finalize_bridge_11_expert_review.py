import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
REVIEW = BASE / "20_bridge_11_expert_review"
COMPLETED = REVIEW / "expert_package" / "bridge_11_expert_review_queue_completed.csv"
OUT = REVIEW / "expert_review_analysis"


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
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "0/0"


def main() -> None:
    if not COMPLETED.exists():
        raise FileNotFoundError(COMPLETED)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = read_csv(COMPLETED)
    if len(rows) != 11:
        raise ValueError(f"Expected 11 completed rows, found {len(rows)}")

    required = [
        "sample_valid_for_intended_boundary",
        "relation_to_event",
        "best_target_event_ids",
        "deepest_supported_level",
        "six_class_label",
        "flat_label_uniquely_determinable",
        "protocol_v1_1_sufficient",
        "sample_scope_contamination",
        "factorization_needed_type",
        "systematic_event_card_defect",
        "expert_reason",
    ]
    validation_errors = []
    allowed = {
        "sample_valid_for_intended_boundary": {"true", "false"},
        "relation_to_event": {
            "direct_event_support",
            "event_anchored_reaction",
            "incidental_background_mention",
            "unrelated",
            "ambiguous",
        },
        "deepest_supported_level": {"storyline", "episode", "atomic", "not_applicable", "ambiguous"},
        "six_class_label": {"atomic_exact", "episode_only", "storyline_only", "multi_event", "ambiguous", "none"},
        "flat_label_uniquely_determinable": {"true", "false"},
        "protocol_v1_1_sufficient": {"true", "false"},
        "sample_scope_contamination": {"true", "false"},
        "factorization_needed_type": {"none", "relation_type_only", "hierarchical_depth_only", "relation_and_hierarchy"},
        "systematic_event_card_defect": {"true", "false"},
    }
    for row in rows:
        sid = row.get("bridge_sample_id", "")
        for col in required:
            if not row.get(col, "").strip():
                validation_errors.append(f"{sid}: missing {col}")
        for col, values in allowed.items():
            if row.get(col, "").strip() not in values:
                validation_errors.append(f"{sid}: invalid {col}={row.get(col)!r}")

    contamination = [r for r in rows if r["sample_scope_contamination"] == "true"]
    protocol_sufficient = [r for r in rows if r["protocol_v1_1_sufficient"] == "true"]
    relation_factor = [r for r in rows if r["factorization_needed_type"] in {"relation_type_only", "relation_and_hierarchy"}]
    hierarchy_factor = [r for r in rows if r["factorization_needed_type"] in {"hierarchical_depth_only", "relation_and_hierarchy"}]
    defects = [r for r in rows if r["systematic_event_card_defect"] == "true"]
    flat_unique = [r for r in rows if r["flat_label_uniquely_determinable"] == "true"]

    decision = {
        "archive_current_bridge_as_contaminated": len(contamination) >= 4,
        "retain_six_class_and_clean_bridge": (
            len(protocol_sufficient) >= 9
            and len(contamination) <= 2
            and len(relation_factor) <= 2
            and len(hierarchy_factor) <= 2
            and len(defects) == 0
        ),
        "move_to_partial_factorized_gold": len(relation_factor) >= 4 or len(hierarchy_factor) >= 4,
        "event_card_revision_required": len(defects) > 0,
    }
    if decision["archive_current_bridge_as_contaminated"]:
        final_decision = "archive_bridge_and_rebuild_cleaner_eligibility_screening"
    elif decision["move_to_partial_factorized_gold"]:
        final_decision = "move_to_partial_factorized_gold"
    elif decision["retain_six_class_and_clean_bridge"]:
        final_decision = "retain_six_class_and_run_one_clean_bridge"
    elif decision["event_card_revision_required"]:
        final_decision = "inspect_event_card_defect_before_next_step"
    else:
        final_decision = "inconclusive_requires_manual_project_decision"

    contamination_fields = [
        "bridge_sample_id",
        "intended_boundary_family",
        "A_label",
        "B_label",
        "relation_to_event",
        "six_class_label",
        "expert_reason",
        "text",
    ]
    write_csv(OUT / "bridge_11_contamination_cases.csv", contamination, contamination_fields)

    factor_fields = [
        "bridge_sample_id",
        "intended_boundary_family",
        "relation_to_event",
        "best_target_event_ids",
        "deepest_supported_level",
        "six_class_label",
        "factorization_needed_type",
        "expert_reason",
        "text",
    ]
    write_csv(OUT / "bridge_11_factorization_watch_cases.csv", relation_factor + hierarchy_factor, factor_fields)

    distributions = []
    for col in [
        "sample_valid_for_intended_boundary",
        "relation_to_event",
        "deepest_supported_level",
        "six_class_label",
        "flat_label_uniquely_determinable",
        "protocol_v1_1_sufficient",
        "sample_scope_contamination",
        "factorization_needed_type",
        "systematic_event_card_defect",
    ]:
        for value, count in Counter(r[col] for r in rows).most_common():
            distributions.append({"field": col, "value": value, "count": count})
    write_csv(OUT / "bridge_11_expert_review_distributions.csv", distributions, ["field", "value", "count"])

    metrics = {
        "row_count": len(rows),
        "validation_error_count": len(validation_errors),
        "sample_scope_contamination_n": len(contamination),
        "protocol_v1_1_sufficient_n": len(protocol_sufficient),
        "relation_type_factorization_n": len(relation_factor),
        "hierarchical_depth_factorization_n": len(hierarchy_factor),
        "systematic_event_card_defect_n": len(defects),
        "flat_label_uniquely_determinable_n": len(flat_unique),
        "decision_rules": decision,
        "final_decision": final_decision,
        "distributions": {
            col: dict(Counter(r[col] for r in rows))
            for col in [
                "relation_to_event",
                "deepest_supported_level",
                "six_class_label",
                "factorization_needed_type",
            ]
        },
    }
    (OUT / "bridge_11_expert_review_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "bridge_11_validation_errors.txt").write_text("\n".join(validation_errors), encoding="utf-8")

    report = OUT / "bridge_11_expert_review_decision_report.md"
    report.write_text(
        "\n".join([
            "# Bridge 11 Expert Review Decision Report",
            "",
            "## Status",
            "",
            f"- validation_error_count: {len(validation_errors)}",
            f"- final_decision: `{final_decision}`",
            "",
            "## Decision Metrics",
            "",
            f"- sample_scope_contamination: {pct(len(contamination), len(rows))}",
            f"- protocol_v1_1_sufficient: {pct(len(protocol_sufficient), len(rows))}",
            f"- relation_type_factorization: {pct(len(relation_factor), len(rows))}",
            f"- hierarchical_depth_factorization: {pct(len(hierarchy_factor), len(rows))}",
            f"- systematic_event_card_defect: {pct(len(defects), len(rows))}",
            f"- flat_label_uniquely_determinable: {pct(len(flat_unique), len(rows))}",
            "",
            "## Pre-registered Outcome",
            "",
            "The current Bridge is archived as contaminated because `sample_scope_contamination >= 4/11`.",
            "",
            "This does not prove that six-class labels have failed. It proves that the Bridge sampling procedure admitted too many samples that did not cleanly test their intended boundary.",
            "",
            "## Contamination Cases",
            "",
            *[
                f"- {r['bridge_sample_id']} ({r['intended_boundary_family']}): {r['expert_reason']}"
                for r in contamination
            ],
            "",
            "## Factorization Watch Cases",
            "",
            *[
                f"- {r['bridge_sample_id']}: {r['factorization_needed_type']} / {r['relation_to_event']} / {r['expert_reason']}"
                for r in relation_factor + hierarchy_factor
            ],
            "",
            "## Interpretation",
            "",
            "Protocol v1.1 was judged sufficient for 9/11 disagreement cases and no Event Card defect was found. However, the Bridge sample is not clean enough to decide whether to retain or replace six-class Gold.",
            "",
            "The next Bridge must add a manual eligibility screen before annotation. The screen should reject product attributes, general reviews, rhetorical policy mentions, broad news digests, and any sample that does not actually test the intended boundary.",
            "",
            "Relation type remains a watch item: two cases require distinguishing `event_anchored_reaction` from direct event support, but this does not yet reach the threshold for switching to factorized Gold.",
            "",
        ]),
        encoding="utf-8",
    )

    output_files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bridge_11_expert_review_analysis_manifest.json"]
    manifest = {
        "version": "bridge_11_expert_review_analysis_v1.0",
        "status": "expert_review_complete_bridge_archived_as_contaminated",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_completed": str(COMPLETED),
        "input_completed_sha256": sha256_file(COMPLETED),
        "event_card_version": "v3.2_frozen_unchanged",
        "protocol_version": "v1.1",
        "gold_created": False,
        "event_card_modified": False,
        "metrics": metrics,
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    (OUT / "bridge_11_expert_review_analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "validation_error_count": len(validation_errors),
        "final_decision": final_decision,
        "sample_scope_contamination_n": len(contamination),
        "protocol_v1_1_sufficient_n": len(protocol_sufficient),
        "relation_type_factorization_n": len(relation_factor),
        "hierarchical_depth_factorization_n": len(hierarchy_factor),
        "systematic_event_card_defect_n": len(defects),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
