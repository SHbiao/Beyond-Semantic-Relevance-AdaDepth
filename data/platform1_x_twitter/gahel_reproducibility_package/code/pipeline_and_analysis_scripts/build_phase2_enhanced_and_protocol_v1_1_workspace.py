import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
DIAG = BASE / "16_final_gold_protocol_v1_1_diagnosis"
PHASE1 = DIAG / "phase1_analysis_and_phase2_root_cause"
OUT = BASE / "17_protocol_v1_1_working_draft"

PHASE2_IN = PHASE1 / "diagnostic_phase2_root_cause_queue.csv"
PHASE1_REPORT = PHASE1 / "diagnostic_phase1_summary_report.md"
REVISION_TARGETS = PHASE1 / "protocol_v1_1_revision_targets.md"
TAXONOMY = DIAG / "granularity_root_cause_taxonomy.md"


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


def default_bias(a_label: str, b_label: str, expert_label: str) -> tuple[str, str]:
    order = {
        "none": 0,
        "ambiguous": 0,
        "storyline_only": 1,
        "episode_only": 2,
        "atomic_exact": 3,
        "multi_event": 3,
    }
    exp = order.get(expert_label, -1)
    a = order.get(a_label, -1)
    b = order.get(b_label, -1)
    a_bias = "aligned"
    b_bias = "aligned"
    if a > exp:
        a_bias = "too_specific"
    elif a < exp:
        a_bias = "too_coarse_or_underlinked"
    if b > exp:
        b_bias = "too_specific"
    elif b < exp:
        b_bias = "too_coarse_or_underlinked"
    return a_bias, b_bias


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["phase2_root_cause", "protocol", "examples", "bridge_plan"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    rows = read_csv(PHASE2_IN)
    enhanced = []
    for row in rows:
        a_bias, b_bias = default_bias(row.get("A_label", ""), row.get("B_label", ""), row.get("expert_label", ""))
        suggested = row.get("suggested_root_cause", "")
        protocol_fixable = suggested in {
            "atomic_evidence_threshold",
            "episode_scope_overextension",
            "storyline_scope_overextension",
            "entity_mention_vs_event_support",
            "implicit_fact_inference",
            "parent_child_granularity",
            "open_scope_false_link",
            "multi_event_under_detection",
            "ambiguous_overuse_or_underuse",
        }
        if suggested in {"sample_intrinsic_ambiguity", "candidate_definition_issue"}:
            reusable_rule = "requires_phase2_review"
            protocol_revision = "requires_phase2_review"
        else:
            reusable_rule = "true" if protocol_fixable else "false"
            protocol_revision = "true" if protocol_fixable else "false"
        factorized_default = "false"
        enhanced.append({
            **row,
            "reusable_protocol_rule_possible": reusable_rule,
            "protocol_revision_needed": protocol_revision,
            "factorized_representation_preferred": factorized_default,
            "reviewer_A_granularity_bias": a_bias,
            "reviewer_B_granularity_bias": b_bias,
            "rule_family_for_v1_1": "",
            "paired_example_role": "",
            "paired_example_group_id": "",
            "positive_or_negative_example": "",
            "bridge_boundary_family": row.get("boundary_family", ""),
            "phase2_coder_notes": "",
        })

    fields = list(enhanced[0].keys())
    enhanced_queue = OUT / "phase2_root_cause" / "diagnostic_phase2_root_cause_queue_enhanced.csv"
    write_csv(enhanced_queue, enhanced, fields)

    # Copy source context.
    shutil.copy2(TAXONOMY, OUT / "phase2_root_cause" / TAXONOMY.name)
    shutil.copy2(PHASE1_REPORT, OUT / "phase2_root_cause" / PHASE1_REPORT.name)
    shutil.copy2(REVISION_TARGETS, OUT / "phase2_root_cause" / REVISION_TARGETS.name)

    instructions = OUT / "phase2_root_cause" / "phase2_enhanced_coding_instructions.md"
    instructions.write_text(
        "\n".join([
            "# Phase 2 Enhanced Root-Cause Coding Instructions",
            "",
            "Goal: convert 58 diagnostic disagreements into reusable protocol v1.1 rules and paired examples.",
            "",
            "Fill or confirm these fields:",
            "",
            "- `final_root_cause`: choose one taxonomy code.",
            "- `reusable_protocol_rule_possible`: `true` if this case can be resolved by a general annotation rule.",
            "- `protocol_revision_needed`: `true` if v1.1 should explicitly address this pattern.",
            "- `factorized_representation_preferred`: `true` only if six-class labeling appears inadequate even with clearer rules.",
            "- `reviewer_A_granularity_bias` / `reviewer_B_granularity_bias`: `aligned`, `too_specific`, `too_coarse_or_underlinked`, or short note.",
            "- `rule_family_for_v1_1`: `event_proposition`, `episode_discriminator`, `atomic_minimum_sufficient_proposition`, `deletion_test`, `storyline_vs_none`, `multi_event`, `ambiguous`, or `other`.",
            "- `paired_example_role`: `candidate_positive`, `candidate_negative`, `not_example`, or blank.",
            "- `positive_or_negative_example`: `positive`, `negative`, or blank.",
            "- `protocol_v1_1_rule_implication`: one sentence stating how v1.1 should change.",
            "",
            "Keep `diagnostic_reference_only=true` and `gold_label=false`.",
            "",
        ]),
        encoding="utf-8",
    )

    zip_path = OUT / "phase2_root_cause" / "phase2_enhanced_root_cause_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in (OUT / "phase2_root_cause").glob("*"):
            if file.is_file() and file.name != zip_path.name:
                zf.write(file, file.relative_to(OUT))

    protocol = OUT / "protocol" / "annotation_protocol_v1_1_working_draft.md"
    protocol.write_text(
        "\n".join([
            "# Annotation Protocol v1.1 Working Draft",
            "",
            "Status: working draft after v1.0 failed granularity calibration. Event Card v3.2 and six-class labels remain unchanged.",
            "",
            "## Core Decision",
            "",
            "Keep six-class labels for now. Do not switch to factorized Gold unless the 30-row bridge calibration fails after v1.1.",
            "",
            "## Evidence Sufficiency Gates",
            "",
            "### Gate 1: Event Proposition",
            "",
            "A post is linkable only if it asserts, comments on, denies, questions, or relies on a registered event proposition. Entity mention, keyword overlap, product comparison, list/ad/background mention, or general industry discussion is not enough.",
            "",
            "### Gate 2: Episode Discriminator",
            "",
            "`episode_only` requires evidence that uniquely identifies a registered Episode: match/opponent, flight-test number, legislative stage, product launch/preorder/sales phase, outage impact/recovery phase, or date plus event-stage combination.",
            "",
            "If only the broader Storyline is supported, use `storyline_only`.",
            "",
            "### Gate 3: Atomic Minimum Sufficient Proposition",
            "",
            "`atomic_exact` requires all three components:",
            "",
            "1. core participant or object;",
            "2. concrete action, result, or state change;",
            "3. discriminator from sibling Atomic Events in the same Episode.",
            "",
            "Do not infer missing Atomic facts from external knowledge, collection Query, temporal proximity, or causal assumptions.",
            "",
            "### Gate 4: Deletion Test",
            "",
            "Delete the candidate Atomic fact from the post. If the main event proposition still basically stands, label no deeper than `episode_only`. If the main proposition collapses, `atomic_exact` can be considered.",
            "",
            "## Stable Boundary Rules from Diagnosis",
            "",
            "- Hat-trick summaries are `episode_only` unless one specific goal is the main proposition.",
            "- General EU AI Act discussion is `storyline_only` unless a concrete legislative stage is evidenced.",
            "- Product/entity comparisons are `none` unless they support a registered rollout event proposition.",
            "- General Starship/IFT discussion without a loss/flight-test proposition does not support a loss Atomic.",
            "",
            "## Bridge Calibration Gate",
            "",
            "After this protocol and examples are finalized, run a 30-row bridge calibration before any new 120-row calibration.",
            "",
        ]),
        encoding="utf-8",
    )

    examples_template = OUT / "examples" / "protocol_v1_1_paired_examples_template.csv"
    example_fields = [
        "example_id",
        "boundary_family",
        "example_role",
        "source_diagnostic_id",
        "post_text",
        "correct_label",
        "correct_event_path",
        "why_not_coarser",
        "why_not_finer",
        "triggering_evidence",
        "protocol_rule",
        "filled_after_phase2",
    ]
    example_rows = []
    targets = [
        ("atomic_vs_episode", 12),
        ("episode_vs_storyline", 12),
        ("storyline_vs_none", 8),
    ]
    idx = 1
    for boundary, n in targets:
        for _ in range(n):
            example_rows.append({
                "example_id": f"PV11_EX_{idx:03d}",
                "boundary_family": boundary,
                "example_role": "",
                "source_diagnostic_id": "",
                "post_text": "",
                "correct_label": "",
                "correct_event_path": "",
                "why_not_coarser": "",
                "why_not_finer": "",
                "triggering_evidence": "",
                "protocol_rule": "",
                "filled_after_phase2": "false",
            })
            idx += 1
    write_csv(examples_template, example_rows, example_fields)

    bridge_spec = OUT / "bridge_plan" / "bridge_calibration_30_sampling_spec.md"
    bridge_spec.write_text(
        "\n".join([
            "# Bridge Calibration 30 Sampling Spec",
            "",
            "Run only after Phase 2 root-cause coding and protocol v1.1 examples are finalized.",
            "",
            "Target composition:",
            "",
            "```text",
            "Atomic vs Episode       10",
            "Episode vs Storyline    10",
            "Storyline vs None        6",
            "multi_event/ambiguous    4",
            "Total                   30",
            "```",
            "",
            "Exclusions:",
            "- all v1.0 120 calibration rows;",
            "- all prior Pilot, Round A/B/C/C2/C3/C3b samples;",
            "- same Tweet ID;",
            "- exact normalized text duplicate.",
            "",
            "Bridge pass thresholds:",
            "",
            "```text",
            "six-class agreement >= 0.80",
            "six-class kappa >= 0.60",
            "Atomic-Episode boundary agreement >= 0.80",
            "Episode-Storyline boundary agreement >= 0.80",
            "Storyline-None boundary agreement >= 0.80",
            "linkable agreement >= 0.90",
            "hierarchical compatibility >= 0.85",
            "systematic_rule_defect = 0",
            "```",
            "",
        ]),
        encoding="utf-8",
    )

    counts = Counter(row.get("suggested_root_cause", "") for row in enhanced)
    bias_a = Counter(row.get("reviewer_A_granularity_bias", "") for row in enhanced)
    bias_b = Counter(row.get("reviewer_B_granularity_bias", "") for row in enhanced)
    report = OUT / "protocol_v1_1_workspace_report.md"
    report.write_text(
        "\n".join([
            "# Protocol v1.1 Workspace Report",
            "",
            "## Status",
            "",
            "Phase 2 enhanced root-cause queue and protocol v1.1 working draft are ready.",
            "",
            "## Current Decision",
            "",
            "- Event Card v3.2 remains frozen.",
            "- Six-class labels remain active.",
            "- Factorized Gold is deferred until after bridge calibration, if needed.",
            "- Atomic descent is tightened through minimum sufficient proposition and deletion test.",
            "",
            "## Auto-Suggested Root Causes",
            "",
            *[f"- {k}: {v}" for k, v in sorted(counts.items())],
            "",
            "## Auto-Inferred Reviewer Bias",
            "",
            f"- Reviewer A: {dict(bias_a)}",
            f"- Reviewer B: {dict(bias_b)}",
            "",
            "These bias values are prefilled suggestions for Phase 2 coding, not final diagnostic findings.",
            "",
        ]),
        encoding="utf-8",
    )

    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    manifest = {
        "version": "protocol_v1.1_working_draft_workspace",
        "status": "phase2_enhanced_queue_ready_protocol_v1_1_draft_ready",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_phase2_queue": str(PHASE2_IN),
        "source_phase2_queue_sha256": sha256_file(PHASE2_IN),
        "decision": {
            "event_card_v3_2": "frozen_unchanged",
            "six_class_labels": "retained_for_bridge_test",
            "factorized_gold": "deferred",
            "bridge_calibration_required": True,
        },
        "output_hashes": {p.name: sha256_file(p) for p in output_files},
    }
    (OUT / "protocol_v1_1_workspace_manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "enhanced_rows": len(enhanced),
        "phase2_package": str(zip_path),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
