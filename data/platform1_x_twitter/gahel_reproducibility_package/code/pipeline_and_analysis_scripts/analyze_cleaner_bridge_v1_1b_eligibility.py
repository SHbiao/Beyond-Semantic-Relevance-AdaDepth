import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6/annotation/event_cards_expansion_draft/21_cleaner_bridge_v1_1b_eligibility")
A_PATH = ROOT / "screener_distribution/Cleaner_Bridge_Eligibility_Screener_A/screener_A/cleaner_bridge_v1_1b_screener_A_completed.csv"
B_PATH = ROOT / "screener_distribution/Cleaner_Bridge_Eligibility_Screener_B/screener_B/cleaner_bridge_v1_1b_screener_B_completed.csv"
PRIVATE_STRATA = ROOT / "private/cleaner_bridge_v1_1b_private_strata.csv"
MANIFEST_IN = ROOT / "private/cleaner_bridge_v1_1b_eligibility_manifest.json"
OUT_DIR = ROOT / "eligibility_analysis"

BOOL_FIELDS = [
    "event_proposition_present",
    "intended_boundary_applicable",
    "candidate_side_identifiable",
    "requires_external_inference",
    "incidental_or_background_only",
    "eligible_for_clean_bridge",
]
CAT_FIELDS = ["relation_to_event"]
HARD_FIELDS = BOOL_FIELDS + CAT_FIELDS
REQUIRED_MANUAL_FIELDS = HARD_FIELDS + ["eligibility_reason"]
LEGAL_BOOL = {"true", "false"}
LEGAL_RELATION = {
    "direct_event_support",
    "event_anchored_reaction",
    "incidental_background_mention",
    "unrelated",
    "ambiguous",
}
TARGETS = {
    "atomic_vs_episode": 10,
    "episode_vs_storyline": 10,
    "storyline_vs_none": 6,
    "multi_event_or_ambiguous": 4,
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


def boolish(value):
    return lower(value)


def index_by(rows, key):
    out = {}
    dup = []
    for row in rows:
        k = norm(row.get(key))
        if k in out:
            dup.append(k)
        out[k] = row
    return out, dup


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a_rows = read_csv(A_PATH)
    b_rows = read_csv(B_PATH)
    strata_rows = read_csv(PRIVATE_STRATA)
    strata_by_id, strata_dups = index_by(strata_rows, "eligibility_id")
    a_by_id, a_dups = index_by(a_rows, "eligibility_id")
    b_by_id, b_dups = index_by(b_rows, "eligibility_id")

    validation_errors = []
    if len(a_rows) != len(b_rows):
        validation_errors.append(f"A/B row count mismatch: {len(a_rows)} vs {len(b_rows)}")
    if set(a_by_id) != set(b_by_id):
        validation_errors.append("A/B eligibility_id sets differ")
    if set(a_by_id) != set(strata_by_id):
        validation_errors.append("Completed IDs differ from private strata IDs")
    for label, dups in [("A", a_dups), ("B", b_dups), ("private", strata_dups)]:
        if dups:
            validation_errors.append(f"{label} duplicate eligibility_id: {dups[:10]}")

    illegal_rows = []
    for screener, rows in [("A", a_rows), ("B", b_rows)]:
        for row in rows:
            eid = norm(row.get("eligibility_id"))
            for field in REQUIRED_MANUAL_FIELDS:
                if norm(row.get(field)) == "":
                    illegal_rows.append({
                        "screener": screener,
                        "eligibility_id": eid,
                        "field": field,
                        "issue": "blank",
                        "value": row.get(field, ""),
                    })
            for field in BOOL_FIELDS:
                value = boolish(row.get(field))
                if value and value not in LEGAL_BOOL:
                    illegal_rows.append({
                        "screener": screener,
                        "eligibility_id": eid,
                        "field": field,
                        "issue": "illegal_bool",
                        "value": row.get(field, ""),
                    })
            rel = lower(row.get("relation_to_event"))
            if rel and rel not in LEGAL_RELATION:
                illegal_rows.append({
                    "screener": screener,
                    "eligibility_id": eid,
                    "field": "relation_to_event",
                    "issue": "illegal_relation",
                    "value": row.get("relation_to_event", ""),
                })
    if illegal_rows:
        validation_errors.append(f"Illegal or blank manual fields: {len(illegal_rows)}")

    merged = []
    joint_eligible = []
    excluded = []
    field_agreement = []
    for eid in sorted(a_by_id.keys()):
        a = a_by_id[eid]
        b = b_by_id[eid]
        s = strata_by_id.get(eid, {})
        hard_agree = all(lower(a.get(f)) == lower(b.get(f)) for f in HARD_FIELDS)
        both_eligible = lower(a.get("eligible_for_clean_bridge")) == "true" and lower(b.get("eligible_for_clean_bridge")) == "true"
        joint = hard_agree and both_eligible
        row = {}
        row.update(s)
        for f in HARD_FIELDS + ["eligibility_reason"]:
            row[f"A_{f}"] = norm(a.get(f))
            row[f"B_{f}"] = norm(b.get(f))
        row["hard_fields_agree"] = str(hard_agree).lower()
        row["both_screeners_eligible"] = str(both_eligible).lower()
        row["joint_eligible_for_clean_bridge"] = str(joint).lower()
        if not joint:
            reasons = []
            for f in HARD_FIELDS:
                if lower(a.get(f)) != lower(b.get(f)):
                    reasons.append(f"field_disagreement:{f}")
            if lower(a.get("eligible_for_clean_bridge")) != "true":
                reasons.append("A_ineligible")
            if lower(b.get("eligible_for_clean_bridge")) != "true":
                reasons.append("B_ineligible")
            row["exclusion_reason"] = "|".join(reasons) if reasons else "not_joint_eligible"
            excluded.append(row)
        else:
            row["exclusion_reason"] = ""
            joint_eligible.append(row)
        merged.append(row)

    for f in HARD_FIELDS:
        agree_n = sum(1 for eid in a_by_id if lower(a_by_id[eid].get(f)) == lower(b_by_id[eid].get(f)))
        field_agreement.append({
            "field": f,
            "agreement_n": agree_n,
            "total_n": len(a_by_id),
            "agreement_rate": round(agree_n / len(a_by_id), 4) if a_by_id else None,
        })

    def count_by(rows, fields):
        c = Counter(tuple(norm(r.get(f)) for f in fields) for r in rows)
        return [dict(zip(fields, key), count=value) for key, value in sorted(c.items())]

    boundary_counts = []
    joint_by_boundary = Counter(norm(r.get("intended_boundary_family")) for r in joint_eligible)
    boundary_screening_flow = []
    for boundary, target in TARGETS.items():
        count = joint_by_boundary.get(boundary, 0)
        boundary_counts.append({
            "intended_boundary_family": boundary,
            "target_n": target,
            "joint_eligible_n": count,
            "shortage_n": max(0, target - count),
            "target_met": str(count >= target).lower(),
        })
        boundary_rows = [r for r in merged if norm(r.get("intended_boundary_family")) == boundary]
        boundary_screening_flow.append({
            "intended_boundary_family": boundary,
            "candidate_pool_n": len(boundary_rows),
            "A_eligible_n": sum(1 for r in boundary_rows if lower(r.get("A_eligible_for_clean_bridge")) == "true"),
            "B_eligible_n": sum(1 for r in boundary_rows if lower(r.get("B_eligible_for_clean_bridge")) == "true"),
            "both_screeners_eligible_n": sum(1 for r in boundary_rows if r["both_screeners_eligible"] == "true"),
            "hard_fields_agree_n": sum(1 for r in boundary_rows if r["hard_fields_agree"] == "true"),
            "joint_eligible_n": count,
            "target_n": target,
            "shortage_n": max(0, target - count),
            "target_met": str(count >= target).lower(),
        })

    screener_counts = {
        "A_eligible_n": sum(1 for r in a_rows if lower(r.get("eligible_for_clean_bridge")) == "true"),
        "B_eligible_n": sum(1 for r in b_rows if lower(r.get("eligible_for_clean_bridge")) == "true"),
        "hard_fields_agree_n": sum(1 for r in merged if r["hard_fields_agree"] == "true"),
        "both_screeners_eligible_n": sum(1 for r in merged if r["both_screeners_eligible"] == "true"),
        "joint_eligible_n": len(joint_eligible),
    }
    overall_can_sample_30 = all(int(r["target_met"] == "true") for r in boundary_counts)

    rejection_stats = []
    for screener, rows in [("A", a_rows), ("B", b_rows)]:
        for field, bad_value in [
            ("event_proposition_present", "false"),
            ("intended_boundary_applicable", "false"),
            ("candidate_side_identifiable", "false"),
            ("requires_external_inference", "true"),
            ("incidental_or_background_only", "true"),
            ("eligible_for_clean_bridge", "false"),
        ]:
            rejection_stats.append({
                "screener": screener,
                "criterion": f"{field}={bad_value}",
                "count": sum(1 for r in rows if lower(r.get(field)) == bad_value),
            })

    merged_fields = list(merged[0].keys()) if merged else []
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_eligibility_merged.csv", merged, merged_fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_pool.csv", joint_eligible, merged_fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_excluded_by_screening.csv", excluded, merged_fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_field_agreement.csv", field_agreement, ["field", "agreement_n", "total_n", "agreement_rate"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_boundary_eligible_counts.csv", boundary_counts, ["intended_boundary_family", "target_n", "joint_eligible_n", "shortage_n", "target_met"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_boundary_screening_flow.csv", boundary_screening_flow, ["intended_boundary_family", "candidate_pool_n", "A_eligible_n", "B_eligible_n", "both_screeners_eligible_n", "hard_fields_agree_n", "joint_eligible_n", "target_n", "shortage_n", "target_met"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_by_storyline.csv", count_by(joint_eligible, ["canonical_storyline_id"]), ["canonical_storyline_id", "count"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_by_boundary_side.csv", count_by(joint_eligible, ["intended_boundary_family", "intended_candidate_side"]), ["intended_boundary_family", "intended_candidate_side", "count"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1b_rejection_stats.csv", rejection_stats, ["screener", "criterion", "count"])
    if illegal_rows:
        write_csv(OUT_DIR / "cleaner_bridge_v1_1b_illegal_or_blank_fields.csv", illegal_rows, ["screener", "eligibility_id", "field", "issue", "value"])

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_rows_A": len(a_rows),
        "input_rows_B": len(b_rows),
        "validation_errors": validation_errors,
        **screener_counts,
        "field_agreement": field_agreement,
        "boundary_eligible_counts": boundary_counts,
        "boundary_screening_flow": boundary_screening_flow,
        "joint_eligible_by_boundary": dict(joint_by_boundary),
        "joint_eligible_by_storyline": Counter(norm(r.get("canonical_storyline_id")) for r in joint_eligible),
        "can_sample_cleaner_bridge_30": bool(overall_can_sample_30),
        "targets": TARGETS,
    }
    metrics["joint_eligible_by_storyline"] = dict(metrics["joint_eligible_by_storyline"])
    with (OUT_DIR / "cleaner_bridge_v1_1b_eligibility_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report_lines = [
        "# Cleaner Bridge v1.1b Eligibility Screening Report",
        "",
        f"Generated at: {metrics['generated_at']}",
        "",
        "## Validation",
        "",
        f"- Screener A rows: {len(a_rows)}",
        f"- Screener B rows: {len(b_rows)}",
        f"- Validation errors: {len(validation_errors)}",
    ]
    if validation_errors:
        report_lines.extend([f"  - {e}" for e in validation_errors])
    report_lines.extend([
        "",
        "## Core Counts",
        "",
        f"- Screener A eligible: {screener_counts['A_eligible_n']}",
        f"- Screener B eligible: {screener_counts['B_eligible_n']}",
        f"- Hard-field agreement: {screener_counts['hard_fields_agree_n']} / {len(a_rows)}",
        f"- Both screeners marked eligible: {screener_counts['both_screeners_eligible_n']}",
        f"- Joint eligible after strict intersection: {len(joint_eligible)}",
        "",
        "## Boundary Targets",
        "",
        "| Boundary | Target | Joint eligible | Shortage | Target met |",
        "|---|---:|---:|---:|---|",
    ])
    for r in boundary_counts:
        report_lines.append(f"| {r['intended_boundary_family']} | {r['target_n']} | {r['joint_eligible_n']} | {r['shortage_n']} | {r['target_met']} |")
    report_lines.extend([
        "",
        "## Boundary Screening Flow",
        "",
        "| Boundary | Pool | A eligible | B eligible | Both eligible | Hard agree | Joint eligible |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in boundary_screening_flow:
        report_lines.append(f"| {r['intended_boundary_family']} | {r['candidate_pool_n']} | {r['A_eligible_n']} | {r['B_eligible_n']} | {r['both_screeners_eligible_n']} | {r['hard_fields_agree_n']} | {r['joint_eligible_n']} |")
    report_lines.extend([
        "",
        f"Can sample Cleaner Bridge 30 under preregistered targets: **{str(overall_can_sample_30).lower()}**",
        "",
        "## Field Agreement",
        "",
        "| Field | Agreement | Rate |",
        "|---|---:|---:|",
    ])
    for r in field_agreement:
        report_lines.append(f"| {r['field']} | {r['agreement_n']}/{r['total_n']} | {r['agreement_rate']:.4f} |")
    report_lines.extend([
        "",
        "## Interpretation",
        "",
        "Rows enter the clean bridge pool only when both screeners mark `eligible_for_clean_bridge=true` and all hard eligibility fields agree. Rows with hard-field disagreement are excluded without adjudication, as preregistered.",
    ])
    (OUT_DIR / "cleaner_bridge_v1_1b_eligibility_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    outputs = [
        OUT_DIR / "cleaner_bridge_v1_1b_eligibility_merged.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_pool.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_excluded_by_screening.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_field_agreement.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_boundary_eligible_counts.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_boundary_screening_flow.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_by_storyline.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_joint_eligible_by_boundary_side.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_rejection_stats.csv",
        OUT_DIR / "cleaner_bridge_v1_1b_eligibility_metrics.json",
        OUT_DIR / "cleaner_bridge_v1_1b_eligibility_report.md",
    ]
    if illegal_rows:
        outputs.append(OUT_DIR / "cleaner_bridge_v1_1b_illegal_or_blank_fields.csv")
    manifest = {
        "generated_at": metrics["generated_at"],
        "status": "eligibility_analysis_complete",
        "input_hashes": {
            "screener_A_completed": sha256(A_PATH),
            "screener_B_completed": sha256(B_PATH),
            "private_strata": sha256(PRIVATE_STRATA),
            "source_manifest": sha256(MANIFEST_IN) if MANIFEST_IN.exists() else None,
        },
        "output_hashes": {p.name: sha256(p) for p in outputs},
        "strict_intersection_rule": "eligible only if both screeners marked eligible_for_clean_bridge=true and all hard fields agree",
        "can_sample_cleaner_bridge_30": bool(overall_can_sample_30),
    }
    with (OUT_DIR / "cleaner_bridge_v1_1b_eligibility_analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "validation_errors": len(validation_errors),
        **screener_counts,
        "boundary_eligible_counts": boundary_counts,
        "can_sample_cleaner_bridge_30": bool(overall_can_sample_30),
        "out_dir": str(OUT_DIR),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
