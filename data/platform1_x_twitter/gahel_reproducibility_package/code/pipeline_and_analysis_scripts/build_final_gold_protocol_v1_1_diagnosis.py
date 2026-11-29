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
CAL = BASE / "15_final_gold_calibration_v1_0"
ANALYSIS = CAL / "calibration_agreement_analysis"
OUT = BASE / "16_final_gold_protocol_v1_1_diagnosis"

DISAGREE = ANALYSIS / "final_gold_calibration_disagreements.csv"
COMPARISON = ANALYSIS / "final_gold_calibration_comparison.csv"
METRICS = ANALYSIS / "final_gold_calibration_metrics.json"
PER_STORY = ANALYSIS / "final_gold_calibration_per_storyline_metrics.csv"
CONFUSION = ANALYSIS / "final_gold_calibration_label_confusion_matrix.csv"
MASTER = CAL / "master" / "final_gold_calibration_120_master.csv"
PUBLIC = CAL / "public_protocol"


LABELS = "atomic_exact|episode_only|storyline_only|multi_event|ambiguous|none"
CONFIDENCE = "high|medium|low"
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["public_reference", "private", "expert_package"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    disagreements = read_csv(DISAGREE)
    comparison = read_csv(COMPARISON)
    master = {r["calibration_id"]: r for r in read_csv(MASTER)}
    per_story = read_csv(PER_STORY)
    confusion = read_csv(CONFUSION)

    status = {
        "version": "final_gold_calibration_v1.0",
        "status": "failed_granularity_calibration",
        "gold_eligible": False,
        "adjudication_for_gold": "prohibited",
        "usable_for_protocol_diagnosis": True,
        "raw_A_B_results_immutable": True,
        "excluded_from_final_test_set": True,
        "model_performance_reporting_allowed": False,
        "failure_reason": "six-class granularity calibration failed while linkability and hierarchical compatibility passed",
        "metrics": {
            "six_class_kappa": metrics["six_class_cohen_kappa"],
            "six_class_agreement": metrics["six_class_agreement"],
            "linkable_agreement": metrics["linkable_agreement"],
            "hierarchical_compatibility_agreement": metrics["hierarchical_compatibility_agreement"],
            "systematic_rule_defect_any_n": metrics["systematic_rule_defect_any_n"],
        },
    }
    status_path = OUT / "final_gold_calibration_v1_0_status.json"
    status_path.write_text(json.dumps(status, ensure_ascii=True, indent=2), encoding="utf-8")

    # Blind diagnostic table for expert. No A/B labels, strata, query IDs, tweet IDs, source paths, or model outputs.
    blind_rows = []
    private_rows = []
    for i, row in enumerate(disagreements, start=1):
        cid = row["calibration_id"]
        m = master.get(cid, {})
        did = f"DGN_{i:03d}"
        blind_rows.append({
            "diagnostic_id": did,
            "calibration_id": cid,
            "text": m.get("text", row.get("text", "")),
            "created_at": m.get("created_at", ""),
            "media_present": m.get("media_present", ""),
            "diagnostic_final_label": "",
            "diagnostic_storyline_ids": "",
            "diagnostic_episode_ids": "",
            "diagnostic_atomic_ids": "",
            "minimum_sufficient_evidence": "",
            "granularity_boundary": "",
            "diagnostic_confidence": "",
            "protocol_gap": "",
            "diagnostic_reason": "",
            "diagnostic_reference_only": "true",
            "gold_label": "false",
        })
        private_rows.append({
            "diagnostic_id": did,
            "calibration_id": cid,
            "tweet_id": row.get("tweet_id", ""),
            "target_storyline_quota": row.get("target_storyline_quota", ""),
            "requested_stratum": row.get("requested_stratum", ""),
            "actual_stratum": row.get("actual_stratum", ""),
            "A_label": row.get("A_label", ""),
            "B_label": row.get("B_label", ""),
            "A_storyline_ids": row.get("A_storyline_ids", ""),
            "B_storyline_ids": row.get("B_storyline_ids", ""),
            "A_episode_ids": row.get("A_episode_ids", ""),
            "B_episode_ids": row.get("B_episode_ids", ""),
            "A_atomic_ids": row.get("A_atomic_ids", ""),
            "B_atomic_ids": row.get("B_atomic_ids", ""),
            "A_reason": row.get("A_reason", ""),
            "B_reason": row.get("B_reason", ""),
            "A_confidence": row.get("A_confidence", ""),
            "B_confidence": row.get("B_confidence", ""),
            "post_diagnostic_root_cause": "",
            "root_cause_options": "|".join(ROOT_CAUSES),
            "diagnostic_reference_only": "true",
            "gold_label": "false",
        })

    blind_fields = [
        "diagnostic_id",
        "calibration_id",
        "text",
        "created_at",
        "media_present",
        "diagnostic_final_label",
        "diagnostic_storyline_ids",
        "diagnostic_episode_ids",
        "diagnostic_atomic_ids",
        "minimum_sufficient_evidence",
        "granularity_boundary",
        "diagnostic_confidence",
        "protocol_gap",
        "diagnostic_reason",
        "diagnostic_reference_only",
        "gold_label",
    ]
    blind_path = OUT / "diagnostic_disagreement_58_blind.csv"
    write_csv(blind_path, blind_rows, blind_fields)
    private_path = OUT / "private" / "diagnostic_disagreement_58_private_key_with_AB.csv"
    write_csv(private_path, private_rows, list(private_rows[0].keys()))

    taxonomy_path = OUT / "granularity_root_cause_taxonomy.md"
    taxonomy_path.write_text(
        "\n".join([
            "# Granularity Root Cause Taxonomy",
            "",
            "Use this taxonomy only after the blind expert diagnosis has been completed and A/B labels are merged back for root-cause coding.",
            "",
            "| Code | Meaning | Typical signal |",
            "| --- | --- | --- |",
            "| atomic_evidence_threshold | Annotators use different evidence thresholds for atomic_exact. | One labels atomic_exact, another episode_only. |",
            "| episode_scope_overextension | Episode is selected without sufficient episode discriminator. | Episode_only where only broader storyline is evidenced. |",
            "| storyline_scope_overextension | Storyline is selected from entity/topic mention without event proposition. | Storyline_only or linkable label for generic discussion. |",
            "| entity_mention_vs_event_support | Entity/keyword appears but does not support a registered event. | Product/person/org appears in background. |",
            "| implicit_fact_inference | Annotator fills missing event facts from external/common knowledge. | Atomic selected despite missing proposition components. |",
            "| parent_child_granularity | Disagreement between parent and child event level. | Atomic vs episode, episode vs storyline. |",
            "| open_scope_false_link | Out-of-scope content is linked to the nearest registered event. | none vs linkable disagreement. |",
            "| multi_event_under_detection | Multiple distinct event nodes are not recognized. | multi_event should be considered but one event is selected. |",
            "| ambiguous_overuse_or_underuse | Ambiguous is used too often or avoided when text lacks enough context. | ambiguous vs deterministic label. |",
            "| reviewer_instruction_misread | Reviewer appears to ignore a protocol rule. | Repeated pattern inconsistent with written rule. |",
            "| candidate_definition_issue | Frozen Event Card/protocol cannot handle a repeated case type. | Consider protocol v1.1 clarification; do not edit v3.2 in place. |",
            "| sample_intrinsic_ambiguity | The post itself remains genuinely unresolved after applying protocol. | Multiple reasonable interpretations remain. |",
            "| other | Does not fit the above. | Explain in diagnostic_reason. |",
            "",
            "Diagnostic entries are `diagnostic_reference_only=true` and `gold_label=false`; they are not Gold adjudication labels.",
            "",
        ]),
        encoding="utf-8",
    )

    # Protocol v1.1 draft focused on evidence sufficiency. This is a draft for diagnosis, not a new frozen protocol.
    protocol_v11 = OUT / "protocol_v1_1_evidence_sufficiency_draft.md"
    protocol_v11.write_text(
        "\n".join([
            "# Annotation Protocol v1.1 Draft: Evidence Sufficiency",
            "",
            "This draft addresses the v1.0 failure mode: stable linkability and hierarchical compatibility, but unstable six-class granularity.",
            "",
            "## Step 1: Event Proposition Test",
            "",
            "Ask whether the post asserts, comments on, denies, questions, or relies on a registered event proposition, not merely an entity or keyword.",
            "",
            "Usually not linkable:",
            "- product name only;",
            "- organization/person mention only;",
            "- generic industry discussion;",
            "- keyword overlap;",
            "- entity in advertisement, list, joke, or background context.",
            "",
            "If the semantics are clear but no registered event proposition is supported, use `none`.",
            "",
            "## Step 2: Storyline vs Episode",
            "",
            "`episode_only` requires enough episode-discriminating evidence, such as a specific match, flight test number, legislative stage, launch/sales phase, outage impact area, or date plus event-stage combination.",
            "",
            "If the post is only known to concern the broader Storyline but cannot uniquely support an Episode, use `storyline_only`.",
            "",
            "Never assign an Episode solely because of the collection Query source.",
            "",
            "## Step 3: Episode vs Atomic",
            "",
            "`atomic_exact` requires a main event proposition that distinguishes one Atomic Event from other Atomic Events in the same Episode.",
            "",
            "Minimum sufficient proposition:",
            "- core participant/object;",
            "- core action, result, or state change;",
            "- necessary discriminator from sibling Atomic Events.",
            "",
            "If the parent Episode is clear but the Atomic discriminator is missing, use `episode_only`.",
            "",
            "Do not fill Atomic facts from external knowledge, temporal proximity, or causal inference.",
            "",
            "## Deletion Test",
            "",
            "If deleting the candidate Atomic fact leaves the post's main event proposition basically intact, the label is usually only `episode_only`.",
            "",
            "If deleting the candidate Atomic fact breaks the post's main event proposition, `atomic_exact` can be considered.",
            "",
            "If only the broad storyline topic remains, consider `storyline_only`.",
            "",
            "## IFT2 Frozen Rule",
            "",
            "Explicit booster/Super Heavy/first-stage loss -> AE33_04A. Explicit Ship/upper-stage/second-stage loss -> AE33_04B. Both -> multi_event. Clear IFT2 loss but stage unresolved -> EP33_02 episode_only. General IFT2 launch/hot-staging discussion without loss proposition does not support the loss Atomic boundary.",
            "",
        ]),
        encoding="utf-8",
    )

    failure_report = OUT / "protocol_v1_0_failure_report.md"
    label_dist_a = metrics["reviewer_A_label_distribution"]
    label_dist_b = metrics["reviewer_B_label_distribution"]
    top_confusions = sorted(confusion, key=lambda r: int(r["count"]), reverse=True)
    failure_report.write_text(
        "\n".join([
            "# Protocol v1.0 Failure Report",
            "",
            "## Status",
            "",
            "Final Gold Calibration v1.0 is archived as `failed_granularity_calibration`.",
            "",
            "```text",
            "gold_eligible = false",
            "adjudication_for_gold = prohibited",
            "usable_for_protocol_diagnosis = true",
            "```",
            "",
            "## Metrics",
            "",
            f"- Six-class agreement: {metrics['six_class_agreement']:.3f}",
            f"- Six-class Cohen's kappa: {metrics['six_class_cohen_kappa']:.3f}",
            f"- Linkable vs non-linkable agreement: {metrics['linkable_agreement']:.3f}",
            f"- Hierarchical compatibility agreement: {metrics['hierarchical_compatibility_agreement']:.3f}",
            f"- Systematic rule defect rows: {metrics['systematic_rule_defect_any_n']}",
            "",
            "## Reviewer Label Distributions",
            "",
            f"- Reviewer A: {label_dist_a}",
            f"- Reviewer B: {label_dist_b}",
            "",
            "## Main Confusion Pairs",
            "",
            *[f"- {r['A_label']} vs {r['B_label']}: {r['count']}" for r in top_confusions[:8]],
            "",
            "## Interpretation",
            "",
            "The Event Card registry supports scope/linkability and hierarchical path judgments, but v1.0 did not calibrate the operational thresholds for final six-class granularity. Reviewer A compresses many cases to `episode_only` or `none`; Reviewer B more often descends to `atomic_exact` or backs off to `storyline_only`.",
            "",
            "Therefore, the next step is diagnostic expert review and protocol v1.1 evidence-sufficiency clarification, not Gold adjudication or a new 120-row calibration.",
            "",
        ]),
        encoding="utf-8",
    )

    # Copy public references into diagnosis package.
    for name in [
        "event_card_storylines_reference.csv",
        "event_card_episodes_reference.csv",
        "event_card_atomic_events_reference.csv",
        "frozen_registry_reference.json",
        "IFT2_generic_loss_fallback_policy.md",
    ]:
        src = PUBLIC / name
        if src.exists():
            shutil.copy2(src, OUT / "public_reference" / name)

    expert_instructions = OUT / "expert_package" / "diagnostic_expert_instructions.md"
    expert_instructions.write_text(
        "\n".join([
            "# Diagnostic Expert Instructions",
            "",
            "You are not producing Gold labels. This is a diagnostic review to identify granularity rule gaps in protocol v1.0.",
            "",
            "Review only `diagnostic_disagreement_58_blind.csv` plus the frozen Event Card references. You must not inspect A/B labels, previous annotation rounds, Query sources, model outputs, or external webpages.",
            "",
            "Fill:",
            "- `diagnostic_final_label`",
            "- `diagnostic_storyline_ids`",
            "- `diagnostic_episode_ids`",
            "- `diagnostic_atomic_ids`",
            "- `minimum_sufficient_evidence`",
            "- `granularity_boundary`",
            "- `diagnostic_confidence`",
            "- `protocol_gap`",
            "- `diagnostic_reason`",
            "",
            "Leave `diagnostic_reference_only=true` and `gold_label=false` unchanged.",
            "",
            f"Allowed diagnostic labels: `{LABELS}`.",
            f"Allowed confidence values: `{CONFIDENCE}`.",
            "",
        ]),
        encoding="utf-8",
    )
    shutil.copy2(blind_path, OUT / "expert_package" / blind_path.name)
    for f in (OUT / "public_reference").iterdir():
        if f.is_file():
            shutil.copy2(f, OUT / "expert_package" / f.name)
    shutil.copy2(protocol_v11, OUT / "expert_package" / protocol_v11.name)

    zip_path = OUT / "diagnostic_expert_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in (OUT / "expert_package").rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(OUT))

    output_files = [
        status_path,
        blind_path,
        private_path,
        taxonomy_path,
        protocol_v11,
        failure_report,
        expert_instructions,
        zip_path,
    ] + [p for p in (OUT / "public_reference").glob("*") if p.is_file()]
    manifest = {
        "version": "final_gold_protocol_v1.1_diagnosis",
        "status": "diagnostic_package_frozen_before_expert_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_calibration_version": "final_gold_calibration_v1.0",
        "source_calibration_status": "failed_granularity_calibration",
        "gold_eligible": False,
        "adjudication_for_gold": "prohibited",
        "usable_for_protocol_diagnosis": True,
        "disagreement_count": len(disagreements),
        "diagnostic_reference_only": True,
        "input_hashes": {
            "final_gold_calibration_disagreements.csv": sha256_file(DISAGREE),
            "final_gold_calibration_comparison.csv": sha256_file(COMPARISON),
            "final_gold_calibration_metrics.json": sha256_file(METRICS),
            "final_gold_calibration_120_master.csv": sha256_file(MASTER),
        },
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.exists()},
        "expert_package": str(zip_path),
        "expert_package_sha256": sha256_file(zip_path),
    }
    manifest_path = OUT / "diagnostic_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "disagreement_count": len(disagreements),
        "expert_package": str(zip_path),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
