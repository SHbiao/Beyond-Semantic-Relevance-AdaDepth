import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
BRIDGE = BASE / "19_bridge_calibration_30_v1_1"
OUT = BRIDGE / "bridge_agreement_analysis"

A_PATH = BRIDGE / "reviewer_distribution" / "Bridge_30_Reviewer_A" / "reviewer_A" / "bridge_calibration_30_reviewer_A_completed.csv"
B_PATH = BRIDGE / "reviewer_distribution" / "Bridge_30_Reviewer_B" / "reviewer_B" / "bridge_calibration_30_reviewer_B_completed.csv"
MASTER_PATH = BRIDGE / "master" / "bridge_calibration_30_master.csv"
PRIVATE_STRATA = BRIDGE / "private" / "bridge_sampling_strata_private.csv"
REGISTRY_PATH = BRIDGE / "public_protocol" / "frozen_registry_reference.json"
MANIFEST_PATH = BRIDGE / "private" / "bridge_manifest.json"

LABELS = ["atomic_exact", "episode_only", "storyline_only", "multi_event", "ambiguous", "none"]
CONFIDENCE = {"high", "medium", "low"}
REASON_CODES = {
    "event_proposition_present",
    "entity_mention_only",
    "episode_discriminator_present",
    "episode_discriminator_missing",
    "atomic_minimum_sufficient",
    "atomic_discriminator_missing",
    "deletion_test_retreat",
    "multi_event_parallel",
    "insufficient_context",
    "scope_outside_registry",
    "other",
}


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


def pct(n: int, d: int) -> float:
    return n / d if d else float("nan")


def cohen_kappa(a: list[str], b: list[str], labels: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = Counter(a)
    cb = Counter(b)
    expected = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if math.isclose(1 - expected, 0):
        return 1.0 if math.isclose(observed, 1.0) else float("nan")
    return (observed - expected) / (1 - expected)


def split_ids(value: str) -> list[str]:
    if not value:
        return []
    value = value.strip()
    if not value:
        return []
    for sep in [";", "|"]:
        value = value.replace(sep, ",")
    return [part.strip() for part in value.split(",") if part.strip()]


def linkable(label: str) -> str:
    return "nonlinkable" if label == "none" else "linkable"


def boundary_side(label: str, family: str) -> str:
    if family == "atomic_vs_episode":
        if label == "atomic_exact":
            return "atomic"
        if label in {"episode_only", "multi_event"}:
            return "episode_or_multi"
        return "other"
    if family == "episode_vs_storyline":
        if label == "episode_only":
            return "episode"
        if label == "storyline_only":
            return "storyline"
        return "other"
    if family == "storyline_vs_none":
        if label == "none":
            return "none"
        if label == "storyline_only":
            return "storyline"
        return "other"
    if family == "multi_event_or_ambiguous":
        if label in {"multi_event", "ambiguous"}:
            return label
        return "other"
    return "other"


def selected_path_compatible(a: dict, b: dict) -> bool:
    if a["reviewer_label"] == b["reviewer_label"]:
        if a["reviewer_label"] == "none":
            return True
        if set(split_ids(a.get("selected_storyline_ids", ""))) == set(split_ids(b.get("selected_storyline_ids", ""))):
            if a["reviewer_label"] == "storyline_only":
                return True
            if set(split_ids(a.get("selected_episode_ids", ""))) == set(split_ids(b.get("selected_episode_ids", ""))):
                if a["reviewer_label"] in {"episode_only", "ambiguous"}:
                    return True
                return set(split_ids(a.get("selected_atomic_ids", ""))) == set(split_ids(b.get("selected_atomic_ids", "")))
    # Coarser/finer labels can still be hierarchically compatible if they share the deepest provided parent.
    a_story = set(split_ids(a.get("selected_storyline_ids", "")))
    b_story = set(split_ids(b.get("selected_storyline_ids", "")))
    if a["reviewer_label"] != "none" and b["reviewer_label"] != "none" and a_story and a_story == b_story:
        a_eps = set(split_ids(a.get("selected_episode_ids", "")))
        b_eps = set(split_ids(b.get("selected_episode_ids", "")))
        if a_eps and b_eps and a_eps == b_eps:
            return True
        if not a_eps or not b_eps:
            return True
    return False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a_rows = read_csv(A_PATH)
    b_rows = read_csv(B_PATH)
    master_rows = read_csv(MASTER_PATH)
    strata_rows = read_csv(PRIVATE_STRATA)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    story_ids = {r["storyline_id"] for r in registry["storylines"]}
    episode_ids = {r["episode_id"] for r in registry["episodes"]}
    atomic_ids = {r["atomic_event_id"] for r in registry["atomic_events"]}

    a_by_id = {r["bridge_sample_id"]: r for r in a_rows}
    b_by_id = {r["bridge_sample_id"]: r for r in b_rows}
    master_by_id = {r["bridge_sample_id"]: r for r in master_rows}
    strata_by_id = {r["bridge_sample_id"]: r for r in strata_rows}

    validation_errors = []
    if len(a_rows) != 30:
        validation_errors.append(f"A row count expected 30, found {len(a_rows)}")
    if len(b_rows) != 30:
        validation_errors.append(f"B row count expected 30, found {len(b_rows)}")
    if set(a_by_id) != set(b_by_id):
        validation_errors.append("A/B bridge_sample_id sets differ")
    if set(a_by_id) != set(master_by_id):
        validation_errors.append("Reviewer ids do not match master ids")

    for who, rows in [("A", a_rows), ("B", b_rows)]:
        for row in rows:
            sid = row.get("bridge_sample_id", "")
            label = row.get("reviewer_label", "").strip()
            if label not in LABELS:
                validation_errors.append(f"{who} {sid}: invalid reviewer_label={label!r}")
            if row.get("review_confidence", "").strip() not in CONFIDENCE:
                validation_errors.append(f"{who} {sid}: invalid confidence={row.get('review_confidence')!r}")
            if row.get("primary_reason_code", "").strip() not in REASON_CODES:
                validation_errors.append(f"{who} {sid}: invalid reason={row.get('primary_reason_code')!r}")
            if row.get("systematic_rule_defect", "").strip().lower() not in {"true", "false"}:
                validation_errors.append(f"{who} {sid}: invalid systematic_rule_defect={row.get('systematic_rule_defect')!r}")
            for story in split_ids(row.get("selected_storyline_ids", "")):
                if story not in story_ids:
                    validation_errors.append(f"{who} {sid}: unknown storyline_id={story}")
            for episode in split_ids(row.get("selected_episode_ids", "")):
                if episode not in episode_ids:
                    validation_errors.append(f"{who} {sid}: unknown episode_id={episode}")
            for atom in split_ids(row.get("selected_atomic_ids", "")):
                if atom not in atomic_ids:
                    validation_errors.append(f"{who} {sid}: unknown atomic_id={atom}")
            if label == "none" and any(split_ids(row.get(col, "")) for col in ["selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids"]):
                validation_errors.append(f"{who} {sid}: none label has selected ids")
            if label == "atomic_exact" and len(split_ids(row.get("selected_atomic_ids", ""))) != 1:
                validation_errors.append(f"{who} {sid}: atomic_exact must have exactly one atomic id")
            if label == "episode_only" and not split_ids(row.get("selected_episode_ids", "")):
                validation_errors.append(f"{who} {sid}: episode_only missing episode id")
            if label == "storyline_only" and not split_ids(row.get("selected_storyline_ids", "")):
                validation_errors.append(f"{who} {sid}: storyline_only missing storyline id")

    merged = []
    for sid in sorted(a_by_id):
        ar = a_by_id[sid]
        br = b_by_id[sid]
        mr = master_by_id[sid]
        sr = strata_by_id[sid]
        exact = ar["reviewer_label"] == br["reviewer_label"]
        link = linkable(ar["reviewer_label"]) == linkable(br["reviewer_label"])
        family = sr["intended_boundary_family"]
        side_a = boundary_side(ar["reviewer_label"], family)
        side_b = boundary_side(br["reviewer_label"], family)
        row = {
            "bridge_sample_id": sid,
            "intended_boundary_family": family,
            "intended_subtarget": sr["intended_subtarget"],
            "text": mr["text"],
            "A_label": ar["reviewer_label"],
            "B_label": br["reviewer_label"],
            "A_storyline_ids": ar.get("selected_storyline_ids", ""),
            "B_storyline_ids": br.get("selected_storyline_ids", ""),
            "A_episode_ids": ar.get("selected_episode_ids", ""),
            "B_episode_ids": br.get("selected_episode_ids", ""),
            "A_atomic_ids": ar.get("selected_atomic_ids", ""),
            "B_atomic_ids": br.get("selected_atomic_ids", ""),
            "A_confidence": ar.get("review_confidence", ""),
            "B_confidence": br.get("review_confidence", ""),
            "A_reason_code": ar.get("primary_reason_code", ""),
            "B_reason_code": br.get("primary_reason_code", ""),
            "A_evidence_span": ar.get("evidence_span", ""),
            "B_evidence_span": br.get("evidence_span", ""),
            "A_notes": ar.get("review_notes", ""),
            "B_notes": br.get("review_notes", ""),
            "six_class_agree": str(exact).lower(),
            "linkable_agree": str(link).lower(),
            "boundary_side_A": side_a,
            "boundary_side_B": side_b,
            "boundary_side_agree": str(side_a == side_b).lower(),
            "hierarchical_compatible": str(selected_path_compatible(ar, br)).lower(),
            "systematic_rule_defect_any": str(
                ar.get("systematic_rule_defect", "").lower() == "true"
                or br.get("systematic_rule_defect", "").lower() == "true"
            ).lower(),
        }
        merged.append(row)

    labels_a = [r["A_label"] for r in merged]
    labels_b = [r["B_label"] for r in merged]
    link_a = [linkable(x) for x in labels_a]
    link_b = [linkable(x) for x in labels_b]

    def rate(rows: list[dict], field: str) -> float:
        return pct(sum(1 for r in rows if r[field] == "true"), len(rows))

    family_metrics = []
    for family in ["atomic_vs_episode", "episode_vs_storyline", "storyline_vs_none", "multi_event_or_ambiguous"]:
        subset = [r for r in merged if r["intended_boundary_family"] == family]
        family_metrics.append({
            "boundary_family": family,
            "n": len(subset),
            "six_class_agreement": rate(subset, "six_class_agree"),
            "boundary_side_agreement": rate(subset, "boundary_side_agree"),
            "hierarchical_compatibility": rate(subset, "hierarchical_compatible"),
            "pass_boundary_agreement_0_80": str(rate(subset, "boundary_side_agree") >= 0.80).lower(),
        })

    metrics = {
        "sample_count": len(merged),
        "validation_error_count": len(validation_errors),
        "six_class_agreement": rate(merged, "six_class_agree"),
        "six_class_kappa": cohen_kappa(labels_a, labels_b, LABELS),
        "linkable_agreement": pct(sum(1 for x, y in zip(link_a, link_b) if x == y), len(link_a)),
        "linkable_kappa": cohen_kappa(link_a, link_b, ["linkable", "nonlinkable"]),
        "hierarchical_compatibility": rate(merged, "hierarchical_compatible"),
        "systematic_rule_defect_any_n": sum(1 for r in merged if r["systematic_rule_defect_any"] == "true"),
        "label_distribution_A": dict(Counter(labels_a)),
        "label_distribution_B": dict(Counter(labels_b)),
        "confusion_matrix": dict(Counter(f"{r['A_label']} -> {r['B_label']}" for r in merged)),
        "family_metrics": family_metrics,
        "pass_thresholds": {},
    }
    metrics["pass_thresholds"] = {
        "six_class_agreement_ge_0_80": metrics["six_class_agreement"] >= 0.80,
        "six_class_kappa_ge_0_60": metrics["six_class_kappa"] >= 0.60,
        "atomic_episode_boundary_agreement_ge_0_80": next(r for r in family_metrics if r["boundary_family"] == "atomic_vs_episode")["boundary_side_agreement"] >= 0.80,
        "episode_storyline_boundary_agreement_ge_0_80": next(r for r in family_metrics if r["boundary_family"] == "episode_vs_storyline")["boundary_side_agreement"] >= 0.80,
        "storyline_none_boundary_agreement_ge_0_80": next(r for r in family_metrics if r["boundary_family"] == "storyline_vs_none")["boundary_side_agreement"] >= 0.80,
        "linkable_agreement_ge_0_90": metrics["linkable_agreement"] >= 0.90,
        "hierarchical_compatibility_ge_0_85": metrics["hierarchical_compatibility"] >= 0.85,
        "systematic_rule_defect_eq_0": metrics["systematic_rule_defect_any_n"] == 0,
    }
    metrics["overall_pass"] = all(metrics["pass_thresholds"].values())

    merged_fields = list(merged[0].keys())
    write_csv(OUT / "bridge_merged_reviewer_labels.csv", merged, merged_fields)
    disagreements = [r for r in merged if r["six_class_agree"] != "true"]
    write_csv(OUT / "bridge_disagreement_cases.csv", disagreements, merged_fields)
    write_csv(OUT / "bridge_boundary_family_metrics.csv", family_metrics, list(family_metrics[0].keys()))

    confusion_rows = [
        {"A_label": k.split(" -> ")[0], "B_label": k.split(" -> ")[1], "count": v}
        for k, v in sorted(metrics["confusion_matrix"].items())
    ]
    write_csv(OUT / "bridge_six_class_confusion_matrix.csv", confusion_rows, ["A_label", "B_label", "count"])

    (OUT / "bridge_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "bridge_validation_errors.txt").write_text("\n".join(validation_errors), encoding="utf-8")

    report = OUT / "bridge_agreement_report.md"
    report.write_text(
        "\n".join([
            "# Bridge Calibration 30 Agreement Report",
            "",
            "## Status",
            "",
            f"- validation_error_count: {len(validation_errors)}",
            f"- overall_pass: `{str(metrics['overall_pass']).lower()}`",
            "",
            "## Core Metrics",
            "",
            f"- Six-class agreement: {metrics['six_class_agreement']:.3f} ({sum(1 for r in merged if r['six_class_agree']=='true')}/30)",
            f"- Six-class Cohen's kappa: {metrics['six_class_kappa']:.3f}",
            f"- Linkable agreement: {metrics['linkable_agreement']:.3f}",
            f"- Linkable Cohen's kappa: {metrics['linkable_kappa']:.3f}",
            f"- Hierarchical compatibility: {metrics['hierarchical_compatibility']:.3f}",
            f"- systematic_rule_defect_any_n: {metrics['systematic_rule_defect_any_n']}",
            "",
            "## Boundary Metrics",
            "",
            "| Boundary | n | six-class agreement | boundary-side agreement | hierarchical compatibility | pass side>=0.80 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
            *[
                f"| {r['boundary_family']} | {r['n']} | {r['six_class_agreement']:.3f} | {r['boundary_side_agreement']:.3f} | {r['hierarchical_compatibility']:.3f} | {r['pass_boundary_agreement_0_80']} |"
                for r in family_metrics
            ],
            "",
            "## Pass Thresholds",
            "",
            *[f"- {k}: `{str(v).lower()}`" for k, v in metrics["pass_thresholds"].items()],
            "",
            "## Label Distributions",
            "",
            f"- Reviewer A: {metrics['label_distribution_A']}",
            f"- Reviewer B: {metrics['label_distribution_B']}",
            "",
            "## Main Confusions",
            "",
            *[f"- {k}: {v}" for k, v in Counter(f"{r['A_label']} -> {r['B_label']}" for r in disagreements).most_common()],
            "",
            "## Interpretation",
            "",
            "Bridge Calibration 30 does not pass the preregistered gate. Protocol v1.1 improved some Atomic decisions, but agreement remains unstable at the six-class level and fails the linkable and Storyline-vs-None gates. Because `systematic_rule_defect` is zero, the result points to residual annotation boundary uncertainty rather than a discovered Event Card defect.",
            "",
        ]),
        encoding="utf-8",
    )

    output_files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bridge_analysis_manifest.json"]
    manifest = {
        "version": "bridge_calibration_30_v1.1_agreement_analysis",
        "status": "bridge_analysis_complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "reviewer_A_completed": str(A_PATH),
            "reviewer_A_completed_sha256": sha256_file(A_PATH),
            "reviewer_B_completed": str(B_PATH),
            "reviewer_B_completed_sha256": sha256_file(B_PATH),
            "master": str(MASTER_PATH),
            "master_sha256": sha256_file(MASTER_PATH),
            "bridge_manifest": str(MANIFEST_PATH),
            "bridge_manifest_sha256": sha256_file(MANIFEST_PATH),
        },
        "metrics": metrics,
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    (OUT / "bridge_analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "validation_error_count": len(validation_errors),
        "six_class_agreement": metrics["six_class_agreement"],
        "six_class_kappa": metrics["six_class_kappa"],
        "linkable_agreement": metrics["linkable_agreement"],
        "hierarchical_compatibility": metrics["hierarchical_compatibility"],
        "systematic_rule_defect_any_n": metrics["systematic_rule_defect_any_n"],
        "overall_pass": metrics["overall_pass"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
