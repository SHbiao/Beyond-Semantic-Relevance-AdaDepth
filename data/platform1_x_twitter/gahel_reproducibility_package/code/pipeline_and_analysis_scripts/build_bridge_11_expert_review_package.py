import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
BRIDGE = BASE / "19_bridge_calibration_30_v1_1"
ANALYSIS = BRIDGE / "bridge_agreement_analysis"
OUT = BASE / "20_bridge_11_expert_review"

DISAGREEMENTS = ANALYSIS / "bridge_disagreement_cases.csv"
METRICS = ANALYSIS / "bridge_metrics.json"
REPORT = ANALYSIS / "bridge_agreement_report.md"
PROTOCOL = BRIDGE / "public_protocol" / "annotation_protocol_v1_1_final.md"
REGISTRY = BRIDGE / "public_protocol" / "frozen_registry_reference.json"
IFT2_POLICY = BRIDGE / "public_protocol" / "IFT2_generic_loss_fallback_policy.md"
BRIDGE_MANIFEST = BRIDGE / "private" / "bridge_manifest.json"


RELATION_TO_EVENT = [
    "direct_event_support",
    "event_anchored_reaction",
    "incidental_background_mention",
    "unrelated",
    "ambiguous",
]

DEEPEST_LEVEL = [
    "storyline",
    "episode",
    "atomic",
    "not_applicable",
    "ambiguous",
]

SIX_CLASS = [
    "atomic_exact",
    "episode_only",
    "storyline_only",
    "multi_event",
    "ambiguous",
    "none",
]

FACTORIZATION_TYPE = [
    "none",
    "relation_type_only",
    "hierarchical_depth_only",
    "relation_and_hierarchy",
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
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> None:
    if not DISAGREEMENTS.exists():
        raise FileNotFoundError(DISAGREEMENTS)
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["expert_package", "private", "reference"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    rows = read_csv(DISAGREEMENTS)
    if len(rows) != 11:
        raise ValueError(f"Expected 11 disagreement rows, found {len(rows)}")

    review_fields = [
        "bridge_sample_id",
        "intended_boundary_family",
        "intended_subtarget",
        "text",
        "A_label",
        "B_label",
        "A_storyline_ids",
        "B_storyline_ids",
        "A_episode_ids",
        "B_episode_ids",
        "A_atomic_ids",
        "B_atomic_ids",
        "A_reason_code",
        "B_reason_code",
        "A_evidence_span",
        "B_evidence_span",
        "A_notes",
        "B_notes",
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
    review_rows = []
    for row in rows:
        review_rows.append({
            **{field: row.get(field, "") for field in review_fields},
            "sample_valid_for_intended_boundary": "",
            "relation_to_event": "",
            "best_target_event_ids": "",
            "deepest_supported_level": "",
            "six_class_label": "",
            "flat_label_uniquely_determinable": "",
            "protocol_v1_1_sufficient": "",
            "sample_scope_contamination": "",
            "factorization_needed_type": "",
            "systematic_event_card_defect": "",
            "expert_reason": "",
        })

    queue = OUT / "expert_package" / "bridge_11_expert_review_queue.csv"
    write_csv(queue, review_rows, review_fields)

    field_schema = {
        "sample_valid_for_intended_boundary": ["true", "false"],
        "relation_to_event": RELATION_TO_EVENT,
        "deepest_supported_level": DEEPEST_LEVEL,
        "six_class_label": SIX_CLASS,
        "flat_label_uniquely_determinable": ["true", "false"],
        "protocol_v1_1_sufficient": ["true", "false"],
        "sample_scope_contamination": ["true", "false"],
        "factorization_needed_type": FACTORIZATION_TYPE,
        "systematic_event_card_defect": ["true", "false"],
    }
    (OUT / "expert_package" / "bridge_11_expert_review_field_schema.json").write_text(
        json.dumps(field_schema, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    instructions = OUT / "expert_package" / "bridge_11_expert_review_protocol.md"
    instructions.write_text(
        "\n".join([
            "# Bridge 11 Expert Review Protocol",
            "",
            "## Purpose",
            "",
            "Review the 11 Bridge Calibration v1.1 disagreement cases. This is a diagnostic decision step, not Gold adjudication.",
            "",
            "Do not modify Event Card v3.2. Do not create final Gold labels. The goal is to decide whether the Bridge failure came from sample contamination, insufficient protocol, or the need to factorize relation type and hierarchy.",
            "",
            "## Inputs",
            "",
            "- Post text, created Bridge boundary family, and A/B reviewer outputs.",
            "- Protocol v1.1.",
            "- Frozen registry reference.",
            "",
            "## Required Fields",
            "",
            "Fill every diagnostic field for all 11 rows:",
            "",
            "- `sample_valid_for_intended_boundary`: whether the sample actually tests its intended Bridge boundary.",
            "- `relation_to_event`: one of `direct_event_support`, `event_anchored_reaction`, `incidental_background_mention`, `unrelated`, `ambiguous`.",
            "- `best_target_event_ids`: best Storyline/Episode/Atomic IDs, comma-separated if multiple; use `N/A` for unrelated.",
            "- `deepest_supported_level`: `storyline`, `episode`, `atomic`, `not_applicable`, or `ambiguous`.",
            "- `six_class_label`: best six-class label if forced.",
            "- `flat_label_uniquely_determinable`: whether a single six-class label is uniquely defensible.",
            "- `protocol_v1_1_sufficient`: whether Protocol v1.1 can resolve this case with a stable reusable rule.",
            "- `sample_scope_contamination`: true if the sample is unsuitable for the intended Bridge boundary.",
            "- `factorization_needed_type`: `none`, `relation_type_only`, `hierarchical_depth_only`, or `relation_and_hierarchy`.",
            "- `systematic_event_card_defect`: true only if Event Card structure itself is defective.",
            "- `expert_reason`: concise justification.",
            "",
            "## Diagnostic Criteria",
            "",
            "### Sample contamination",
            "",
            "Mark `sample_scope_contamination=true` when the row was placed in a Bridge boundary family but the post does not actually test that boundary, for example a product-cost analysis placed as Atomic-vs-Episode or a general policy discussion placed as Storyline-vs-None.",
            "",
            "### Relation type",
            "",
            "- `direct_event_support`: the post directly asserts, reports, denies, or asks about the registered event.",
            "- `event_anchored_reaction`: the event is a necessary anchor for a reaction, consequence, interpretation, social response, or follow-on discussion, but the main proposition is not the event fact itself.",
            "- `incidental_background_mention`: the event/entity appears only as background and is not necessary to the main proposition.",
            "- `unrelated`: no registered event relation.",
            "- `ambiguous`: relation type cannot be stably determined from allowed fields.",
            "",
            "### Factorization decision",
            "",
            "Use `relation_type_only` when the event path and depth are stable but the six-class label cannot distinguish direct support from event-anchored reaction.",
            "",
            "Use `hierarchical_depth_only` when relation type is stable but deepest supported level cannot be uniquely expressed.",
            "",
            "Use `relation_and_hierarchy` when both relation type and deepest level require separate native fields.",
            "",
            "## Preregistered Decision Rules After Review",
            "",
            "Retain six-class labels and at most run one cleaner Bridge if all hold:",
            "",
            "```text",
            "protocol_v1_1_sufficient >= 9/11",
            "sample_scope_contamination <= 2/11",
            "relation_type factorization need <= 2/11",
            "hierarchical_depth factorization need <= 2/11",
            "systematic_event_card_defect = 0",
            "```",
            "",
            "Declare current Bridge invalid if:",
            "",
            "```text",
            "sample_scope_contamination >= 4/11",
            "```",
            "",
            "Move to partially factorized Gold if either holds:",
            "",
            "```text",
            "event_anchored_reaction cannot be represented by six-class labels >= 4/11",
            "hierarchical path is stable but deepest level cannot be uniquely determined >= 4/11",
            "```",
            "",
        ]),
        encoding="utf-8",
    )

    decision_rules = OUT / "expert_package" / "post_review_decision_rules.md"
    decision_rules.write_text(
        "\n".join([
            "# Post-Review Decision Rules",
            "",
            "After the expert completes 11 rows, compute:",
            "",
            "```text",
            "sample_scope_contamination_n",
            "protocol_v1_1_sufficient_n",
            "relation_type_factorization_n",
            "hierarchical_depth_factorization_n",
            "relation_and_hierarchy_factorization_n",
            "systematic_event_card_defect_n",
            "flat_label_uniquely_determinable_n",
            "```",
            "",
            "Interpretation:",
            "",
            "- If contamination >= 4, archive this Bridge as partially invalid and rebuild a cleaner Bridge with manual eligibility screening.",
            "- If relation-type factorization >= 4, add `relation_to_event` as a native Gold field.",
            "- If hierarchy-depth factorization >= 4, add hierarchy/path depth fields as native Gold fields.",
            "- If both are high, adopt partial factorized Gold: relation type + target event path + deepest supported level + multiplicity; derive six-class labels only as a view.",
            "- Event Card changes require repeated structural defects, not single-row difficulty.",
            "",
        ]),
        encoding="utf-8",
    )

    shutil.copy2(PROTOCOL, OUT / "reference" / PROTOCOL.name)
    shutil.copy2(REGISTRY, OUT / "reference" / REGISTRY.name)
    shutil.copy2(IFT2_POLICY, OUT / "reference" / IFT2_POLICY.name)
    shutil.copy2(REPORT, OUT / "private" / REPORT.name)
    shutil.copy2(METRICS, OUT / "private" / METRICS.name)
    shutil.copy2(DISAGREEMENTS, OUT / "private" / DISAGREEMENTS.name)
    shutil.copy2(BRIDGE_MANIFEST, OUT / "private" / BRIDGE_MANIFEST.name)

    package_zip = OUT / "Bridge_11_Expert_Review_Package.zip"
    if package_zip.exists():
        package_zip.unlink()
    package_files = [
        queue,
        OUT / "expert_package" / "bridge_11_expert_review_field_schema.json",
        instructions,
        decision_rules,
        OUT / "reference" / PROTOCOL.name,
        OUT / "reference" / REGISTRY.name,
        OUT / "reference" / IFT2_POLICY.name,
    ]
    with zipfile.ZipFile(package_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in package_files:
            zf.write(file, file.relative_to(OUT))

    manifest_path = OUT / "bridge_11_expert_review_manifest.json"
    output_files = [p for p in OUT.rglob("*") if p.is_file() and p != manifest_path]
    manifest = {
        "version": "bridge_11_expert_review_v1.0",
        "status": "ready_for_expert_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_bridge_disagreement_cases": str(DISAGREEMENTS),
        "source_bridge_disagreement_cases_sha256": sha256_file(DISAGREEMENTS),
        "bridge_metrics_sha256": sha256_file(METRICS),
        "protocol_version": "v1.1",
        "event_card_version": "v3.2_frozen_unchanged",
        "row_count": len(rows),
        "gold_created": False,
        "event_card_modified": False,
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "rows": len(rows),
        "package": str(package_zip),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
