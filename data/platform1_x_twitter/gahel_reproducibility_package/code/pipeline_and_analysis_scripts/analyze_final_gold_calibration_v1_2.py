import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6/annotation/event_cards_expansion_draft/24_final_gold_calibration_v1_2")
A_PATH = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_A/reviewer_A/final_gold_calibration_v1_2_reviewer_A_completed.csv"
B_PATH = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_B/reviewer_B/final_gold_calibration_v1_2_reviewer_B_completed.csv"
PRIVATE = ROOT / "private/sampling_strata_private.csv"
OUT_DIR = ROOT / "agreement_analysis"

CORE_LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]
CONFIDENCE = {"high", "medium", "low"}
REASON_CODES = {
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
}
PASS_THRESHOLDS = {
    "core_four_agreement": 0.80,
    "core_four_kappa": 0.60,
    "linkable_agreement": 0.90,
    "hierarchical_compatibility": 0.85,
    "systematic_rule_defect_total": 0,
}


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(value):
    return (value or "").strip()


def lower(value):
    return norm(value).lower()


def empty_or_na(value):
    return lower(value) in {"", "n/a", "na", "none", "null"}


def nonempty_id(value):
    return not empty_or_na(value)


def index_by(rows, key):
    out, dup = {}, []
    for row in rows:
        k = norm(row.get(key))
        if k in out:
            dup.append(k)
        out[k] = row
    return out, dup


def cohen_kappa(labels_a, labels_b, labels):
    n = len(labels_a)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def compatible(row):
    label = lower(row.get("reviewer_label"))
    s = row.get("selected_storyline_ids", "")
    e = row.get("selected_episode_ids", "")
    a = row.get("selected_atomic_ids", "")
    if label == "atomic_exact":
        return nonempty_id(s) and nonempty_id(e) and nonempty_id(a)
    if label == "episode_only":
        return nonempty_id(s) and nonempty_id(e) and empty_or_na(a)
    if label == "storyline_only":
        return nonempty_id(s) and empty_or_na(e) and empty_or_na(a)
    if label == "none":
        return empty_or_na(s) and empty_or_na(e) and empty_or_na(a)
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a_rows = read_csv(A_PATH)
    b_rows = read_csv(B_PATH)
    strata_rows = read_csv(PRIVATE)
    a_by_id, a_dup = index_by(a_rows, "calibration_id")
    b_by_id, b_dup = index_by(b_rows, "calibration_id")
    strata_by_id, s_dup = index_by(strata_rows, "calibration_id")

    validation_errors = []
    if len(a_rows) != len(b_rows):
        validation_errors.append(f"A/B row count mismatch: {len(a_rows)} vs {len(b_rows)}")
    if set(a_by_id) != set(b_by_id):
        validation_errors.append("A/B calibration_id sets differ")
    if set(a_by_id) != set(strata_by_id):
        validation_errors.append("Reviewer IDs differ from private strata")
    for name, dup in [("A", a_dup), ("B", b_dup), ("private", s_dup)]:
        if dup:
            validation_errors.append(f"{name} duplicate calibration IDs: {dup[:10]}")

    illegal = []
    for reviewer, rows in [("A", a_rows), ("B", b_rows)]:
        for row in rows:
            sid = norm(row.get("calibration_id"))
            label = lower(row.get("reviewer_label"))
            if label not in CORE_LABELS:
                illegal.append({"reviewer": reviewer, "calibration_id": sid, "field": "reviewer_label", "value": row.get("reviewer_label", ""), "issue": "illegal_or_blank"})
            conf = lower(row.get("review_confidence"))
            if conf not in CONFIDENCE:
                illegal.append({"reviewer": reviewer, "calibration_id": sid, "field": "review_confidence", "value": row.get("review_confidence", ""), "issue": "illegal_or_blank"})
            reason = lower(row.get("primary_reason_code"))
            if reason not in REASON_CODES:
                illegal.append({"reviewer": reviewer, "calibration_id": sid, "field": "primary_reason_code", "value": row.get("primary_reason_code", ""), "issue": "illegal_or_blank"})
            defect = lower(row.get("systematic_rule_defect"))
            if defect not in {"true", "false"}:
                illegal.append({"reviewer": reviewer, "calibration_id": sid, "field": "systematic_rule_defect", "value": row.get("systematic_rule_defect", ""), "issue": "illegal_or_blank"})
    if illegal:
        validation_errors.append(f"Illegal fields: {len(illegal)}")

    merged = []
    labels_a, labels_b = [], []
    stratum_agree = Counter()
    stratum_total = Counter()
    story_agree = Counter()
    story_total = Counter()
    linkable_agree = 0
    compatible_count = 0
    systematic_defects = 0

    for cid in sorted(a_by_id):
        a = a_by_id[cid]
        b = b_by_id[cid]
        s = strata_by_id[cid]
        la = lower(a.get("reviewer_label"))
        lb = lower(b.get("reviewer_label"))
        labels_a.append(la)
        labels_b.append(lb)
        stratum = s.get("target_core_stratum", "")
        story = s.get("canonical_storyline_id", "")
        stratum_total[stratum] += 1
        story_total[story] += 1
        if la == lb:
            stratum_agree[stratum] += 1
            story_agree[story] += 1
        if (la != "none") == (lb != "none"):
            linkable_agree += 1
        ca = compatible(a)
        cb = compatible(b)
        if ca:
            compatible_count += 1
        if cb:
            compatible_count += 1
        if lower(a.get("systematic_rule_defect")) == "true":
            systematic_defects += 1
        if lower(b.get("systematic_rule_defect")) == "true":
            systematic_defects += 1
        merged.append({
            **s,
            "A_label": la,
            "B_label": lb,
            "label_agree": str(la == lb).lower(),
            "A_confidence": a.get("review_confidence", ""),
            "B_confidence": b.get("review_confidence", ""),
            "A_reason_code": a.get("primary_reason_code", ""),
            "B_reason_code": b.get("primary_reason_code", ""),
            "A_systematic_rule_defect": a.get("systematic_rule_defect", ""),
            "B_systematic_rule_defect": b.get("systematic_rule_defect", ""),
            "A_hierarchical_compatible": str(ca).lower(),
            "B_hierarchical_compatible": str(cb).lower(),
            "A_evidence_span": a.get("evidence_span", ""),
            "B_evidence_span": b.get("evidence_span", ""),
            "A_notes": a.get("review_notes", ""),
            "B_notes": b.get("review_notes", ""),
        })

    n = len(labels_a)
    agreement = sum(a == b for a, b in zip(labels_a, labels_b)) / n if n else 0
    kappa = cohen_kappa(labels_a, labels_b, CORE_LABELS)
    linkable_agreement = linkable_agree / n if n else 0
    hierarchical_compat = compatible_count / (2 * n) if n else 0

    stratum_rows = []
    for key in sorted(stratum_total):
        stratum_rows.append({
            "target_core_stratum": key,
            "agreement_n": stratum_agree[key],
            "total_n": stratum_total[key],
            "agreement_rate": round(stratum_agree[key] / stratum_total[key], 4),
        })
    story_rows = []
    for key in sorted(story_total):
        story_rows.append({
            "canonical_storyline_id": key,
            "agreement_n": story_agree[key],
            "total_n": story_total[key],
            "agreement_rate": round(story_agree[key] / story_total[key], 4),
        })

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_errors": validation_errors,
        "sample_count": n,
        "core_four_agreement": round(agreement, 4),
        "core_four_kappa": round(kappa, 4) if kappa is not None else None,
        "linkable_agreement": round(linkable_agreement, 4),
        "hierarchical_compatibility": round(hierarchical_compat, 4),
        "systematic_rule_defect_total": systematic_defects,
        "stratum_agreement": stratum_rows,
        "storyline_agreement": story_rows,
        "label_distribution_A": dict(Counter(labels_a)),
        "label_distribution_B": dict(Counter(labels_b)),
    }
    pass_checks = {
        "core_four_agreement": metrics["core_four_agreement"] >= PASS_THRESHOLDS["core_four_agreement"],
        "core_four_kappa": metrics["core_four_kappa"] is not None and metrics["core_four_kappa"] >= PASS_THRESHOLDS["core_four_kappa"],
        "linkable_agreement": metrics["linkable_agreement"] >= PASS_THRESHOLDS["linkable_agreement"],
        "hierarchical_compatibility": metrics["hierarchical_compatibility"] >= PASS_THRESHOLDS["hierarchical_compatibility"],
        "systematic_rule_defect_total": systematic_defects == 0,
    }
    metrics["pass_checks"] = pass_checks
    metrics["final_gold_calibration_v1_2_pass"] = all(pass_checks.values()) and not validation_errors

    fields = list(merged[0].keys()) if merged else []
    write_csv(OUT_DIR / "final_gold_calibration_v1_2_merged_annotations.csv", merged, fields)
    write_csv(OUT_DIR / "final_gold_calibration_v1_2_stratum_agreement.csv", stratum_rows, ["target_core_stratum", "agreement_n", "total_n", "agreement_rate"])
    write_csv(OUT_DIR / "final_gold_calibration_v1_2_storyline_agreement.csv", story_rows, ["canonical_storyline_id", "agreement_n", "total_n", "agreement_rate"])
    if illegal:
        write_csv(OUT_DIR / "final_gold_calibration_v1_2_illegal_fields.csv", illegal, ["reviewer", "calibration_id", "field", "value", "issue"])
    with (OUT_DIR / "final_gold_calibration_v1_2_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report = [
        "# Final Gold Calibration v1.2 Agreement Report",
        "",
        f"Generated at: {metrics['generated_at']}",
        "",
        "## Validation",
        "",
        f"- validation_errors: {len(validation_errors)}",
        f"- sample_count: {n}",
        "",
        "## Metrics",
        "",
        f"- core_four_agreement: {metrics['core_four_agreement']}",
        f"- core_four_kappa: {metrics['core_four_kappa']}",
        f"- linkable_agreement: {metrics['linkable_agreement']}",
        f"- hierarchical_compatibility: {metrics['hierarchical_compatibility']}",
        f"- systematic_rule_defect_total: {systematic_defects}",
        "",
        "## Stratum Agreement",
        "",
        "| Stratum | Agreement | Rate |",
        "|---|---:|---:|",
    ]
    for row in stratum_rows:
        report.append(f"| {row['target_core_stratum']} | {row['agreement_n']}/{row['total_n']} | {row['agreement_rate']} |")
    report.extend([
        "",
        "## Storyline Agreement",
        "",
        "| Storyline | Agreement | Rate |",
        "|---|---:|---:|",
    ])
    for row in story_rows:
        report.append(f"| {row['canonical_storyline_id']} | {row['agreement_n']}/{row['total_n']} | {row['agreement_rate']} |")
    report.extend([
        "",
        "## Pass Checks",
        "",
        *[f"- {k}: {str(v).lower()}" for k, v in pass_checks.items()],
        "",
        f"Final Gold Calibration v1.2 pass: **{str(metrics['final_gold_calibration_v1_2_pass']).lower()}**",
    ])
    (OUT_DIR / "final_gold_calibration_v1_2_agreement_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    outputs = [p for p in OUT_DIR.rglob("*") if p.is_file()]
    manifest = {
        "generated_at": metrics["generated_at"],
        "status": "final_gold_calibration_v1_2_agreement_analysis_complete",
        "input_hashes": {
            "reviewer_A_completed": sha256(A_PATH),
            "reviewer_B_completed": sha256(B_PATH),
            "private_strata": sha256(PRIVATE),
        },
        "output_hashes": {p.name: sha256(p) for p in outputs},
        "final_gold_calibration_v1_2_pass": metrics["final_gold_calibration_v1_2_pass"],
    }
    with (OUT_DIR / "final_gold_calibration_v1_2_analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "validation_errors": len(validation_errors),
        "sample_count": n,
        "core_four_agreement": metrics["core_four_agreement"],
        "core_four_kappa": metrics["core_four_kappa"],
        "linkable_agreement": metrics["linkable_agreement"],
        "hierarchical_compatibility": metrics["hierarchical_compatibility"],
        "systematic_rule_defect_total": systematic_defects,
        "final_gold_calibration_v1_2_pass": metrics["final_gold_calibration_v1_2_pass"],
        "out_dir": str(OUT_DIR),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
