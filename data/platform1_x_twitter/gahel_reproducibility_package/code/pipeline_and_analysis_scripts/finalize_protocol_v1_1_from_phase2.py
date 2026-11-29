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
WORK = BASE / "17_protocol_v1_1_working_draft"
PHASE2 = WORK / "phase2_root_cause" / "diagnostic_phase2_root_cause_completed.csv"
OUT = BASE / "18_protocol_v1_1_final_and_bridge_prep"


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
    return f"{(100 * n / d):.1f}%" if d else "0.0%"


def counter_rows(counter: Counter, total: int, name: str) -> list[dict]:
    return [
        {"field": name, "value": key, "count": value, "percent": pct(value, total)}
        for key, value in counter.most_common()
    ]


def main() -> None:
    if not PHASE2.exists():
        raise FileNotFoundError(PHASE2)

    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["phase2_summary", "protocol", "examples", "bridge_plan", "release_package"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    rows = read_csv(PHASE2)
    total = len(rows)
    if total != 58:
        raise ValueError(f"Expected 58 phase-2 rows, found {total}")

    required = [
        "diagnostic_id",
        "text",
        "A_label",
        "B_label",
        "expert_label",
        "final_root_cause",
        "protocol_v1_1_rule_implication",
        "reusable_protocol_rule_possible",
        "protocol_revision_needed",
        "factorized_representation_preferred",
        "reviewer_A_granularity_bias",
        "reviewer_B_granularity_bias",
        "rule_family_for_v1_1",
        "paired_example_role",
        "positive_or_negative_example",
        "bridge_boundary_family",
    ]
    missing_cols = [col for col in required if col not in rows[0]]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    empty_required = {
        col: sum(1 for row in rows if not row.get(col, "").strip())
        for col in required
    }

    final_root = Counter(row["final_root_cause"] for row in rows)
    boundary = Counter(row["bridge_boundary_family"] for row in rows)
    a_bias = Counter(row["reviewer_A_granularity_bias"] for row in rows)
    b_bias = Counter(row["reviewer_B_granularity_bias"] for row in rows)
    rule_family = Counter(row["rule_family_for_v1_1"] for row in rows)
    factorized = Counter(row["factorized_representation_preferred"] for row in rows)

    distribution_rows = []
    for name, counter in [
        ("final_root_cause", final_root),
        ("bridge_boundary_family", boundary),
        ("reviewer_A_granularity_bias", a_bias),
        ("reviewer_B_granularity_bias", b_bias),
        ("rule_family_for_v1_1", rule_family),
        ("factorized_representation_preferred", factorized),
    ]:
        distribution_rows.extend(counter_rows(counter, total, name))
    dist_csv = OUT / "phase2_summary" / "phase2_root_cause_distributions.csv"
    write_csv(dist_csv, distribution_rows, ["field", "value", "count", "percent"])

    example_fields = [
        "example_id",
        "diagnostic_id",
        "boundary_family",
        "final_root_cause",
        "rule_family_for_v1_1",
        "example_role",
        "positive_or_negative_example",
        "post_text",
        "expert_label",
        "expert_event_ids",
        "A_label",
        "B_label",
        "why_A_or_B_failed",
        "protocol_v1_1_rule_implication",
        "diagnostic_reference_only",
        "gold_label",
    ]
    example_rows = []
    for idx, row in enumerate(rows, 1):
        fail_bits = []
        if row["A_label"] != row["expert_label"]:
            fail_bits.append(f"A={row['A_label']}")
        if row["B_label"] != row["expert_label"]:
            fail_bits.append(f"B={row['B_label']}")
        example_rows.append({
            "example_id": f"PV11_DIAG_EX_{idx:03d}",
            "diagnostic_id": row["diagnostic_id"],
            "boundary_family": row["bridge_boundary_family"],
            "final_root_cause": row["final_root_cause"],
            "rule_family_for_v1_1": row["rule_family_for_v1_1"],
            "example_role": row["paired_example_role"],
            "positive_or_negative_example": row["positive_or_negative_example"],
            "post_text": row["text"],
            "expert_label": row["expert_label"],
            "expert_event_ids": row["expert_event_ids"],
            "A_label": row["A_label"],
            "B_label": row["B_label"],
            "why_A_or_B_failed": "; ".join(fail_bits) if fail_bits else "both_aligned",
            "protocol_v1_1_rule_implication": row["protocol_v1_1_rule_implication"],
            "diagnostic_reference_only": "true",
            "gold_label": "false",
        })
    examples_csv = OUT / "examples" / "protocol_v1_1_diagnostic_examples.csv"
    write_csv(examples_csv, example_rows, example_fields)

    metrics = {
        "phase2_rows": total,
        "validation": {
            "missing_columns": missing_cols,
            "empty_required_counts": empty_required,
        },
        "distributions": {
            "final_root_cause": dict(final_root),
            "bridge_boundary_family": dict(boundary),
            "reviewer_A_granularity_bias": dict(a_bias),
            "reviewer_B_granularity_bias": dict(b_bias),
            "rule_family_for_v1_1": dict(rule_family),
            "factorized_representation_preferred": dict(factorized),
        },
        "decision": {
            "event_card_v3_2": "frozen_unchanged",
            "six_class_labels": "retained_for_bridge_calibration",
            "factorized_gold": "deferred",
            "protocol_v1_1_required": True,
            "bridge_calibration_30_required": True,
        },
    }
    metrics_json = OUT / "phase2_summary" / "phase2_root_cause_metrics.json"
    metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    report = OUT / "phase2_summary" / "phase2_root_cause_final_report.md"
    report.write_text(
        "\n".join([
            "# Phase 2 Root-Cause Final Report",
            "",
            "## Status",
            "",
            "Phase 2 root-cause coding is complete. The result supports revising Protocol v1.1 while retaining the six-class label system for one bridge calibration.",
            "",
            "## Root-Cause Distribution",
            "",
            *[f"- {k}: {v} ({pct(v, total)})" for k, v in final_root.most_common()],
            "",
            "## Reviewer Bias",
            "",
            "Reviewer A:",
            *[f"- {k}: {v} ({pct(v, total)})" for k, v in a_bias.most_common()],
            "",
            "Reviewer B:",
            *[f"- {k}: {v} ({pct(v, total)})" for k, v in b_bias.most_common()],
            "",
            "## Protocol Decision",
            "",
            "- `reusable_protocol_rule_possible=true`: 58 / 58.",
            "- `protocol_revision_needed=true`: 58 / 58.",
            f"- `factorized_representation_preferred=true`: {factorized.get('true', 0)} / 58.",
            "",
            "The four factorization-preferred cases are retained as bridge-risk cases. They do not trigger an immediate switch to factorized Gold.",
            "",
            "## Interpretation",
            "",
            "The dominant failure mode is overly permissive Atomic descent. Protocol v1.1 therefore makes Atomic labels conservative: a post must contain a participant/object, a concrete action or state change, and sibling-discriminating evidence. If deleting the candidate Atomic fact leaves the main proposition intact, the label must retreat to the parent Episode.",
            "",
            "The second failure mode is insufficient Episode discrimination, especially for EU AI Act stages. Protocol v1.1 requires explicit stage evidence; date or broad topic alone is insufficient.",
            "",
            "Entity or product mentions are not event support unless the post asserts, comments on, denies, questions, or relies on a registered event proposition.",
            "",
        ]),
        encoding="utf-8",
    )

    protocol = OUT / "protocol" / "annotation_protocol_v1_1_final.md"
    protocol.write_text(
        "\n".join([
            "# Annotation Protocol v1.1",
            "",
            "Status: finalized for bridge calibration. Event Card v3.2 remains frozen. Six-class labels remain active until bridge calibration decides otherwise.",
            "",
            "## Labels",
            "",
            "- `atomic_exact`: the post's main event proposition uniquely supports one registered Atomic Event.",
            "- `episode_only`: the post supports one registered Episode but not any single Atomic Event as the main anchor.",
            "- `storyline_only`: the post supports one registered Storyline but lacks evidence for a unique Episode.",
            "- `multi_event`: two or more registered events are parallel main propositions.",
            "- `ambiguous`: the post is event-related but multiple labels or paths remain genuinely plausible after applying this protocol.",
            "- `none`: the post does not support the registered event space.",
            "",
            "## Decision Tree",
            "",
            "1. **Event proposition test.** Does the post assert, comment on, deny, question, or rely on a registered event proposition? If not, label `none`.",
            "2. **Storyline test.** Can a registered Storyline be identified from text and allowed metadata? If not, label `none` or `ambiguous`.",
            "3. **Episode discriminator test.** Is there evidence that uniquely identifies a registered Episode? If not, label `storyline_only`.",
            "4. **Atomic minimum sufficient proposition test.** Does the post provide participant/object, concrete action/result/state change, and sibling-Atomic discriminator? If not, label `episode_only`.",
            "5. **Deletion test.** Remove the candidate Atomic fact. If the main proposition still stands, label `episode_only`; if it collapses, `atomic_exact` may apply.",
            "6. **Multi-event test.** If two or more registered events are parallel main propositions, label `multi_event`.",
            "7. **Ambiguity test.** Use `ambiguous` only when evidence remains genuinely underdetermined after all gates.",
            "",
            "## Atomic Descent Gate",
            "",
            "`atomic_exact` requires all three conditions:",
            "",
            "```text",
            "core participant/object",
            "+ concrete action, result, or state change",
            "+ discriminator from sibling Atomic Events in the same Episode",
            "```",
            "",
            "Do not infer the missing discriminator from collection Query, date proximity, external knowledge, famous event context, or keyword overlap.",
            "",
            "Hat-trick or whole-match scoring summaries default to `episode_only` unless one specific goal is the main proposition. If deleting any one goal leaves the claim essentially unchanged, do not label a single goal as `atomic_exact`.",
            "",
            "## Episode Discriminator Gate",
            "",
            "`episode_only` requires evidence for a unique registered Episode, such as opponent/match, flight-test number, product phase, legislative stage, outage phase, or date plus an explicit stage cue.",
            "",
            "Date alone is insufficient when adjacent Episodes or stages are semantically similar. Query source is never evidence.",
            "",
            "For EU AI Act posts, general regulation discussion is `storyline_only` unless the text identifies a legislative stage such as political agreement, Parliament adoption, Council adoption, or entry into force.",
            "",
            "## Entity Mention vs Event Support",
            "",
            "Mentioning Apple Vision Pro, Starship, CrowdStrike, EU AI Act, Messi, Argentina, or a related organization is not enough. The post must make the registered event proposition necessary to its main meaning.",
            "",
            "Product comparisons, capability lists, generic policy commentary, ads, unrelated news, and background mentions are `none` unless they directly support the registered event space.",
            "",
            "## Scope and External Inference",
            "",
            "Do not use external facts, hidden query folders, URLs, authors, images, or background knowledge to fill missing event evidence. If the post cannot support the event path from allowed fields, retreat to a coarser valid label or `none`.",
            "",
            "## Factorization Watchlist",
            "",
            "Four diagnostic cases preferred factorized representation. For bridge calibration, six-class labels remain primary, but these patterns should be intentionally sampled. If bridge calibration fails while scope and event path are stable, factorized Gold becomes the next design.",
            "",
        ]),
        encoding="utf-8",
    )

    bridge = OUT / "bridge_plan" / "bridge_calibration_30_preregistered_plan.md"
    bridge.write_text(
        "\n".join([
            "# Bridge Calibration 30 Preregistered Plan",
            "",
            "## Purpose",
            "",
            "Bridge calibration tests whether Protocol v1.1 fixes the v1.0 granularity failure while keeping six-class labels usable.",
            "",
            "## Sample Composition",
            "",
            "```text",
            "Atomic vs Episode       10",
            "Episode vs Storyline    10",
            "Storyline vs None        6",
            "multi_event/ambiguous    4",
            "Total                   30",
            "```",
            "",
            "The 4 factorization-preferred Phase 2 patterns must be represented when possible.",
            "",
            "## Exclusions",
            "",
            "- Exclude all Final Gold Calibration v1.0 120 rows.",
            "- Exclude all diagnostic Phase 1/2 rows.",
            "- Exclude prior Pilot and Event Card validation rows where identifiable.",
            "- Exclude duplicate Tweet IDs and exact normalized-text duplicates.",
            "",
            "## Pass Criteria",
            "",
            "```text",
            "six-class agreement >= 0.80",
            "six-class Cohen's kappa >= 0.60",
            "Atomic-Episode boundary agreement >= 0.80",
            "Episode-Storyline boundary agreement >= 0.80",
            "Storyline-None boundary agreement >= 0.80",
            "linkable agreement >= 0.90",
            "hierarchical compatibility >= 0.85",
            "systematic_rule_defect = 0",
            "```",
            "",
            "## Decision",
            "",
            "If bridge passes, run a fresh 120-row Final Gold Calibration v1.1. If bridge fails with stable scope/path but persistent level swaps, switch native Gold to factorized fields and derive six-class labels.",
            "",
        ]),
        encoding="utf-8",
    )

    # Build a compact release package for protocol distribution.
    release_zip = OUT / "release_package" / "protocol_v1_1_bridge_prep_package.zip"
    if release_zip.exists():
        release_zip.unlink()
    release_files = [
        report,
        dist_csv,
        examples_csv,
        protocol,
        bridge,
        metrics_json,
    ]
    with zipfile.ZipFile(release_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in release_files:
            zf.write(file, file.relative_to(OUT))

    output_files = [p for p in OUT.rglob("*") if p.is_file()]
    manifest = {
        "version": "protocol_v1.1_final_bridge_prep",
        "status": "phase2_complete_protocol_v1_1_ready_for_bridge_sampling",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_phase2_completed": str(PHASE2),
        "source_phase2_completed_sha256": sha256_file(PHASE2),
        "event_card_version": "v3.2_frozen_unchanged",
        "six_class_labels": "retained_for_bridge_calibration",
        "factorized_gold": "deferred",
        "bridge_calibration_required": True,
        "output_hashes": {p.name: sha256_file(p) for p in output_files},
    }
    manifest_path = OUT / "protocol_v1_1_final_bridge_prep_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "rows": total,
        "root_causes": dict(final_root),
        "factorized_preferred": factorized.get("true", 0),
        "release_package": str(release_zip),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
