import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6/annotation/event_cards_expansion_draft/22_cleaner_bridge_v1_1c_targeted_supplement")
A_PATH = ROOT / "screener_distribution/Cleaner_Bridge_v1_1c_Screener_A/screener_A/cleaner_bridge_v1_1c_screener_A_completed.csv"
B_PATH = ROOT / "screener_distribution/Cleaner_Bridge_v1_1c_Screener_B/screener_B/cleaner_bridge_v1_1c_screener_B_completed.csv"
PRIVATE_STRATA = ROOT / "private/cleaner_bridge_v1_1c_private_strata.csv"
RESERVE = ROOT / "reserve/cleaner_bridge_v1_1b_joint_eligible_reserve.csv"
OUT_DIR = ROOT / "eligibility_analysis"

BOOL_FIELDS = [
    "event_proposition_present",
    "intended_boundary_applicable",
    "candidate_side_identifiable",
    "requires_external_inference",
    "incidental_or_background_only",
    "eligible_for_clean_bridge",
]
HARD_BOOL_FIELDS = BOOL_FIELDS
REQUIRED_MANUAL_FIELDS = BOOL_FIELDS + ["relation_to_event", "eligibility_reason"]
LEGAL_BOOL = {"true", "false"}
LEGAL_RELATION = {
    "direct_event_support",
    "event_anchored_reaction",
    "incidental_background_mention",
    "unrelated",
    "ambiguous",
}
STOP_TARGET_NEW_JOINT = {
    "atomic_vs_episode": 9,
    "episode_vs_storyline": 5,
    "multi_event": 4,
}
FINAL_BRIDGE_TARGET_WITH_RESERVE = {
    "atomic_vs_episode": 10,
    "episode_vs_storyline": 10,
    "storyline_vs_none": 6,
    "multi_event": 4,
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


def relation_group(value):
    value = lower(value)
    if value in {"direct_event_support", "event_anchored_reaction"}:
        return "substantive_event_relation"
    if value in {"incidental_background_mention", "unrelated"}:
        return "background_or_unrelated"
    if value == "ambiguous":
        return "ambiguous"
    return ""


def index_by(rows, key):
    out, dup = {}, []
    for row in rows:
        k = norm(row.get(key))
        if k in out:
            dup.append(k)
        out[k] = row
    return out, dup


def count_by(rows, fields):
    c = Counter(tuple(norm(r.get(f)) for f in fields) for r in rows)
    return [dict(zip(fields, key), count=value) for key, value in sorted(c.items())]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a_rows = read_csv(A_PATH)
    b_rows = read_csv(B_PATH)
    strata_rows = read_csv(PRIVATE_STRATA)
    reserve_rows = read_csv(RESERVE)
    a_by_id, a_dups = index_by(a_rows, "eligibility_id")
    b_by_id, b_dups = index_by(b_rows, "eligibility_id")
    strata_by_id, strata_dups = index_by(strata_rows, "eligibility_id")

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
                    illegal_rows.append({"screener": screener, "eligibility_id": eid, "field": field, "issue": "blank", "value": row.get(field, "")})
            for field in BOOL_FIELDS:
                value = lower(row.get(field))
                if value and value not in LEGAL_BOOL:
                    illegal_rows.append({"screener": screener, "eligibility_id": eid, "field": field, "issue": "illegal_bool", "value": row.get(field, "")})
            rel = lower(row.get("relation_to_event"))
            if rel and rel not in LEGAL_RELATION:
                illegal_rows.append({"screener": screener, "eligibility_id": eid, "field": "relation_to_event", "issue": "illegal_relation", "value": row.get("relation_to_event", "")})
    if illegal_rows:
        validation_errors.append(f"Illegal or blank manual fields: {len(illegal_rows)}")

    merged, joint_eligible, excluded = [], [], []
    for eid in sorted(a_by_id):
        a = a_by_id[eid]
        b = b_by_id[eid]
        s = strata_by_id[eid]
        bool_agree = all(lower(a.get(f)) == lower(b.get(f)) for f in HARD_BOOL_FIELDS)
        rel_group_a = relation_group(a.get("relation_to_event"))
        rel_group_b = relation_group(b.get("relation_to_event"))
        rel_group_agree = rel_group_a == rel_group_b
        substantive_relation = rel_group_a == "substantive_event_relation" and rel_group_b == "substantive_event_relation"
        both_eligible = lower(a.get("eligible_for_clean_bridge")) == "true" and lower(b.get("eligible_for_clean_bridge")) == "true"
        joint = bool_agree and rel_group_agree and substantive_relation and both_eligible
        row = dict(s)
        for field in REQUIRED_MANUAL_FIELDS:
            row[f"A_{field}"] = norm(a.get(field))
            row[f"B_{field}"] = norm(b.get(field))
        row["A_relation_group"] = rel_group_a
        row["B_relation_group"] = rel_group_b
        row["hard_bool_fields_agree"] = str(bool_agree).lower()
        row["relation_group_agree"] = str(rel_group_agree).lower()
        row["both_substantive_relation"] = str(substantive_relation).lower()
        row["both_screeners_eligible"] = str(both_eligible).lower()
        row["joint_eligible_for_clean_bridge_v1_1c"] = str(joint).lower()
        reasons = []
        if not bool_agree:
            for f in HARD_BOOL_FIELDS:
                if lower(a.get(f)) != lower(b.get(f)):
                    reasons.append(f"field_disagreement:{f}")
        if not rel_group_agree:
            reasons.append("relation_group_disagreement")
        if rel_group_agree and not substantive_relation:
            reasons.append(f"non_substantive_relation_group:{rel_group_a or rel_group_b}")
        if lower(a.get("eligible_for_clean_bridge")) != "true":
            reasons.append("A_ineligible")
        if lower(b.get("eligible_for_clean_bridge")) != "true":
            reasons.append("B_ineligible")
        row["exclusion_reason"] = "" if joint else "|".join(reasons) if reasons else "not_joint_eligible"
        merged.append(row)
        (joint_eligible if joint else excluded).append(row)

    field_agreement = []
    for f in HARD_BOOL_FIELDS:
        agree_n = sum(1 for eid in a_by_id if lower(a_by_id[eid].get(f)) == lower(b_by_id[eid].get(f)))
        field_agreement.append({"field": f, "agreement_n": agree_n, "total_n": len(a_by_id), "agreement_rate": round(agree_n / len(a_by_id), 4)})
    rel_subtype_agree = sum(1 for eid in a_by_id if lower(a_by_id[eid].get("relation_to_event")) == lower(b_by_id[eid].get("relation_to_event")))
    rel_group_agree = sum(1 for eid in a_by_id if relation_group(a_by_id[eid].get("relation_to_event")) == relation_group(b_by_id[eid].get("relation_to_event")))
    field_agreement.append({"field": "relation_to_event_subtype", "agreement_n": rel_subtype_agree, "total_n": len(a_by_id), "agreement_rate": round(rel_subtype_agree / len(a_by_id), 4)})
    field_agreement.append({"field": "relation_group", "agreement_n": rel_group_agree, "total_n": len(a_by_id), "agreement_rate": round(rel_group_agree / len(a_by_id), 4)})

    new_counts = Counter(r["intended_boundary_family"] for r in joint_eligible)
    reserve_counts = Counter(r["intended_boundary_family"] for r in reserve_rows)
    combined_counts = Counter(reserve_counts)
    combined_counts.update(new_counts)

    stop_rows = []
    for boundary, target in STOP_TARGET_NEW_JOINT.items():
        count = new_counts.get(boundary, 0)
        stop_rows.append({"intended_boundary_family": boundary, "new_joint_target_n": target, "new_joint_eligible_n": count, "shortage_n": max(0, target - count), "target_met": str(count >= target).lower()})
    final_target_rows = []
    for boundary, target in FINAL_BRIDGE_TARGET_WITH_RESERVE.items():
        count = combined_counts.get(boundary, 0)
        final_target_rows.append({"intended_boundary_family": boundary, "final_target_n": target, "reserve_plus_new_joint_eligible_n": count, "shortage_n": max(0, target - count), "target_met": str(count >= target).lower()})
    can_continue = all(r["target_met"] == "true" for r in stop_rows) and all(r["target_met"] == "true" for r in final_target_rows)

    fields = list(merged[0].keys()) if merged else []
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_eligibility_merged.csv", merged, fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_new_joint_eligible_pool.csv", joint_eligible, fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_excluded_by_screening.csv", excluded, fields)
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_field_agreement.csv", field_agreement, ["field", "agreement_n", "total_n", "agreement_rate"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_new_joint_targets.csv", stop_rows, ["intended_boundary_family", "new_joint_target_n", "new_joint_eligible_n", "shortage_n", "target_met"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_final_bridge_targets_with_reserve.csv", final_target_rows, ["intended_boundary_family", "final_target_n", "reserve_plus_new_joint_eligible_n", "shortage_n", "target_met"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_new_joint_by_storyline.csv", count_by(joint_eligible, ["canonical_storyline_id"]), ["canonical_storyline_id", "count"])
    write_csv(OUT_DIR / "cleaner_bridge_v1_1c_new_joint_by_boundary_side.csv", count_by(joint_eligible, ["intended_boundary_family", "intended_candidate_side"]), ["intended_boundary_family", "intended_candidate_side", "count"])
    if illegal_rows:
        write_csv(OUT_DIR / "cleaner_bridge_v1_1c_illegal_or_blank_fields.csv", illegal_rows, ["screener", "eligibility_id", "field", "issue", "value"])

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_errors": validation_errors,
        "input_rows_A": len(a_rows),
        "input_rows_B": len(b_rows),
        "A_eligible_n": sum(1 for r in a_rows if lower(r.get("eligible_for_clean_bridge")) == "true"),
        "B_eligible_n": sum(1 for r in b_rows if lower(r.get("eligible_for_clean_bridge")) == "true"),
        "hard_bool_fields_agree_n": sum(1 for r in merged if r["hard_bool_fields_agree"] == "true"),
        "relation_group_agree_n": rel_group_agree,
        "both_substantive_relation_n": sum(1 for r in merged if r["both_substantive_relation"] == "true"),
        "new_joint_eligible_n": len(joint_eligible),
        "new_joint_by_boundary": dict(new_counts),
        "reserve_counts": dict(reserve_counts),
        "combined_counts": dict(combined_counts),
        "stop_targets_new_joint": stop_rows,
        "final_bridge_targets_with_reserve": final_target_rows,
        "can_build_final_cleaner_bridge_30": bool(can_continue),
        "decision_if_failed": "stop balanced six-class bridge route; do not lower standards",
    }
    with (OUT_DIR / "cleaner_bridge_v1_1c_eligibility_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report = [
        "# Cleaner Bridge v1.1c Eligibility Analysis Report",
        "",
        f"Generated at: {metrics['generated_at']}",
        "",
        "## Validation",
        "",
        f"- Screener A rows: {len(a_rows)}",
        f"- Screener B rows: {len(b_rows)}",
        f"- Validation errors: {len(validation_errors)}",
        "",
        "## Core Counts",
        "",
        f"- A eligible: {metrics['A_eligible_n']}",
        f"- B eligible: {metrics['B_eligible_n']}",
        f"- Hard boolean-field agreement: {metrics['hard_bool_fields_agree_n']} / {len(a_rows)}",
        f"- Relation-group agreement: {rel_group_agree} / {len(a_rows)}",
        f"- New joint eligible under v1.1c rule: {len(joint_eligible)}",
        "",
        "## v1.1c Stop Targets",
        "",
        "| Boundary | New target | New joint eligible | Shortage | Met |",
        "|---|---:|---:|---:|---|",
    ]
    for r in stop_rows:
        report.append(f"| {r['intended_boundary_family']} | {r['new_joint_target_n']} | {r['new_joint_eligible_n']} | {r['shortage_n']} | {r['target_met']} |")
    report.extend([
        "",
        "## Final Bridge Targets With v1.1b Reserve",
        "",
        "| Boundary | Final target | Reserve + new | Shortage | Met |",
        "|---|---:|---:|---:|---|",
    ])
    for r in final_target_rows:
        report.append(f"| {r['intended_boundary_family']} | {r['final_target_n']} | {r['reserve_plus_new_joint_eligible_n']} | {r['shortage_n']} | {r['target_met']} |")
    report.extend([
        "",
        f"Can build final Cleaner Bridge 30: **{str(can_continue).lower()}**",
        "",
        "If false, stop the balanced six-class Bridge route and do not lower eligibility standards.",
    ])
    (OUT_DIR / "cleaner_bridge_v1_1c_eligibility_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    outputs = [p for p in OUT_DIR.rglob("*") if p.is_file()]
    manifest = {
        "generated_at": metrics["generated_at"],
        "status": "eligibility_analysis_complete",
        "input_hashes": {
            "screener_A_completed": sha256(A_PATH),
            "screener_B_completed": sha256(B_PATH),
            "private_strata": sha256(PRIVATE_STRATA),
            "reserve": sha256(RESERVE),
        },
        "output_hashes": {p.name: sha256(p) for p in outputs},
        "relation_group_rule": "direct_event_support and event_anchored_reaction are treated as substantive_event_relation",
        "can_build_final_cleaner_bridge_30": bool(can_continue),
    }
    with (OUT_DIR / "cleaner_bridge_v1_1c_eligibility_analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "validation_errors": len(validation_errors),
        "input_rows": len(a_rows),
        "new_joint_eligible_n": len(joint_eligible),
        "new_joint_by_boundary": dict(new_counts),
        "combined_counts": dict(combined_counts),
        "can_build_final_cleaner_bridge_30": bool(can_continue),
        "out_dir": str(OUT_DIR),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
