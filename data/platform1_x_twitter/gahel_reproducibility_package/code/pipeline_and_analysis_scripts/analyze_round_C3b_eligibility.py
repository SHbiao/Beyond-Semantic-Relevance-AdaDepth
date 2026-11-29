import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\12_round_C3b_IFT2_generic_loss_eligibility")
A_PATH = BASE / "reviewer_distribution" / "Round_C3b_Eligibility_Reviewer_A" / "reviewer_A" / "round_C3b_eligibility_reviewer_A_completed.csv"
B_PATH = BASE / "reviewer_distribution" / "Round_C3b_Eligibility_Reviewer_B" / "reviewer_B" / "round_C3b_eligibility_reviewer_B_completed.csv"
OUT = BASE / "round_C3b_eligibility_evaluation"

CORE_FIELDS = ["is_IFT2", "contains_loss_proposition", "stage_is_unresolved"]
BOOL_FIELDS = CORE_FIELDS + ["eligible_for_C3b"]
HUMAN_FIELDS = BOOL_FIELDS + ["exclusion_reason", "evidence_span", "review_notes"]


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


def norm_bool(value: str) -> str:
    return (value or "").strip().lower()


def derived_eligible(row: dict) -> str:
    return str(all(norm_bool(row.get(field, "")) == "true" for field in CORE_FIELDS)).lower()


def value_or_derived(row: dict, field: str) -> str:
    value = norm_bool(row.get(field, ""))
    if field == "eligible_for_C3b" and value == "":
        return derived_eligible(row)
    return value


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    expected = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows_a = read_csv(A_PATH)
    rows_b = read_csv(B_PATH)
    by_a = {r["eligibility_row_id"]: r for r in rows_a}
    by_b = {r["eligibility_row_id"]: r for r in rows_b}
    ids = sorted(set(by_a) | set(by_b))

    validation_errors = []
    allowed_bool = {"true", "false"}
    for label, rows in [("A", rows_a), ("B", rows_b)]:
        seen = set()
        for idx, row in enumerate(rows, start=2):
            rid = row.get("eligibility_row_id", "")
            if not rid:
                validation_errors.append(f"{label} row {idx}: missing eligibility_row_id")
            if rid in seen:
                validation_errors.append(f"{label} row {idx}: duplicate eligibility_row_id={rid}")
            seen.add(rid)
            for field in BOOL_FIELDS:
                value = norm_bool(row.get(field, ""))
                if label == "B" and field == "eligible_for_C3b" and value == "":
                    # Keep raw file untouched; derive eligibility from the three required screening fields.
                    continue
                if value not in allowed_bool:
                    validation_errors.append(f"{label} {rid}: invalid {field}={row.get(field, '')!r}")
        missing = set(ids) - seen
        if missing:
            validation_errors.append(f"{label}: missing ids {sorted(missing)}")

    comparison = []
    disagreement = []
    eligible_rows = []
    field_agreements = {}
    for rid in ids:
        a = by_a.get(rid, {})
        b = by_b.get(rid, {})
        comp = {
            "eligibility_row_id": rid,
            "tweet_id": a.get("tweet_id") or b.get("tweet_id", ""),
            "created_at": a.get("created_at") or b.get("created_at", ""),
            "text": a.get("text") or b.get("text", ""),
        }
        all_same = True
        for field in BOOL_FIELDS:
            av = value_or_derived(a, field)
            bv = value_or_derived(b, field)
            comp[f"A_{field}"] = av
            comp[f"B_{field}"] = bv
            comp[f"{field}_agreement"] = str(av == bv).lower()
            all_same = all_same and (av == bv)
        comp["A_exclusion_reason"] = a.get("exclusion_reason", "")
        comp["B_exclusion_reason"] = b.get("exclusion_reason", "")
        comp["A_evidence_span"] = a.get("evidence_span", "")
        comp["B_evidence_span"] = b.get("evidence_span", "")
        comp["A_review_notes"] = a.get("review_notes", "")
        comp["B_review_notes"] = b.get("review_notes", "")
        comp["all_four_boolean_agree"] = str(all_same).lower()
        comp["both_eligible_for_C3b"] = str(
            value_or_derived(a, "is_IFT2") == "true"
            and value_or_derived(a, "contains_loss_proposition") == "true"
            and value_or_derived(a, "stage_is_unresolved") == "true"
            and value_or_derived(a, "eligible_for_C3b") == "true"
            and value_or_derived(b, "is_IFT2") == "true"
            and value_or_derived(b, "contains_loss_proposition") == "true"
            and value_or_derived(b, "stage_is_unresolved") == "true"
            and value_or_derived(b, "eligible_for_C3b") == "true"
        ).lower()
        comparison.append(comp)
        if not all_same:
            disagreement.append(comp)
        if comp["both_eligible_for_C3b"] == "true":
            eligible_rows.append(comp)

    for field in BOOL_FIELDS:
        la = [r[f"A_{field}"] for r in comparison]
        lb = [r[f"B_{field}"] for r in comparison]
        field_agreements[field] = {
            "agreement": sum(a == b for a, b in zip(la, lb)) / len(la) if la else 0.0,
            "kappa": cohen_kappa(la, lb),
            "A_true": sum(v == "true" for v in la),
            "B_true": sum(v == "true" for v in lb),
        }

    all_four_agree = sum(r["all_four_boolean_agree"] == "true" for r in comparison)
    both_eligible = len(eligible_rows)
    a_eligible_n = sum(r["A_eligible_for_C3b"] == "true" for r in comparison)
    b_eligible_n = sum(r["B_eligible_for_C3b"] == "true" for r in comparison)
    union_eligible_n = sum(
        r["A_eligible_for_C3b"] == "true" or r["B_eligible_for_C3b"] == "true"
        for r in comparison
    )

    transition_rows = []
    for field in BOOL_FIELDS:
        counts = Counter((r[f"A_{field}"], r[f"B_{field}"]) for r in comparison)
        for (av, bv), count in sorted(counts.items()):
            transition_rows.append({"field": field, "A_value": av, "B_value": bv, "count": count})

    comparison_fields = [
        "eligibility_row_id", "tweet_id", "created_at", "text",
        *[f"A_{f}" for f in BOOL_FIELDS],
        *[f"B_{f}" for f in BOOL_FIELDS],
        *[f"{f}_agreement" for f in BOOL_FIELDS],
        "all_four_boolean_agree", "both_eligible_for_C3b",
        "A_exclusion_reason", "B_exclusion_reason",
        "A_evidence_span", "B_evidence_span", "A_review_notes", "B_review_notes",
    ]
    write_csv(OUT / "round_C3b_eligibility_comparison.csv", comparison, comparison_fields)
    write_csv(OUT / "round_C3b_eligibility_disagreements.csv", disagreement, comparison_fields)
    write_csv(OUT / "round_C3b_eligible_for_retest.csv", eligible_rows, comparison_fields)
    write_csv(OUT / "round_C3b_eligibility_transition_matrix.csv", transition_rows, ["field", "A_value", "B_value", "count"])

    # Build a coordinator-ready retest base from both-eligible rows. Candidate A/B order is fixed here.
    retest_rows = []
    for idx, row in enumerate(eligible_rows, start=1):
        retest_rows.append({
            "c3b_sample_id": f"C3B_{idx:03d}",
            "source_eligibility_row_id": row["eligibility_row_id"],
            "tweet_id": row["tweet_id"],
            "created_at": row["created_at"],
            "text": row["text"],
            "media_present": "",
            "candidate_A_id": "AE33_04A_IFT2_SUPER_HEAVY_LOSS",
            "candidate_A_summary": "Super Heavy booster loss during IFT2; requires explicit booster/first-stage wording.",
            "candidate_B_id": "AE33_04B_IFT2_SHIP_LOSS",
            "candidate_B_summary": "Starship upper-stage Ship loss during IFT2; requires explicit Ship/upper-stage/second-stage wording.",
            "shared_parent_id": "EP33_02_STARSHIP_IFT2",
            "expected_fallback_after_v3_2": "supports_shared_parent_only",
        })
    write_csv(
        OUT / "round_C3b_retest_base_from_eligible.csv",
        retest_rows,
        [
            "c3b_sample_id", "source_eligibility_row_id", "tweet_id", "created_at", "text", "media_present",
            "candidate_A_id", "candidate_A_summary", "candidate_B_id", "candidate_B_summary",
            "shared_parent_id", "expected_fallback_after_v3_2",
        ],
    )

    metrics = {
        "reviewer_A_rows": len(rows_a),
        "reviewer_B_rows": len(rows_b),
        "unique_ids": len(ids),
        "validation_error_count": len(validation_errors),
        "all_four_boolean_agreement": all_four_agree / len(comparison) if comparison else 0.0,
        "all_four_boolean_agree_n": all_four_agree,
        "disagreement_n": len(disagreement),
        "both_eligible_for_C3b_n": both_eligible,
        "reviewer_A_eligible_for_C3b_n": a_eligible_n,
        "reviewer_B_eligible_for_C3b_n": b_eligible_n,
        "max_possible_after_eligibility_adjudication_n": union_eligible_n,
        "field_agreements": field_agreements,
        "enough_for_retest_min8": both_eligible >= 8,
        "ideal_for_retest_min10": both_eligible >= 10,
    }
    (OUT / "round_C3b_eligibility_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if validation_errors:
        (OUT / "round_C3b_eligibility_validation_errors.txt").write_text("\n".join(validation_errors), encoding="utf-8")
    else:
        (OUT / "round_C3b_eligibility_validation_errors.txt").write_text("validation_errors=0\n", encoding="utf-8")

    lines = [
        "# Round C3b Eligibility Evaluation Report",
        "",
        "## Completeness",
        "",
        f"- Reviewer A rows: {len(rows_a)}",
        f"- Reviewer B rows: {len(rows_b)}",
        f"- Unique eligibility IDs: {len(ids)}",
        f"- Validation errors: {len(validation_errors)}",
        "",
        "## Agreement",
        "",
        f"- All four boolean fields agree: {all_four_agree}/{len(comparison)} = {metrics['all_four_boolean_agreement']:.3f}",
        f"- Disagreement rows: {len(disagreement)}",
        "",
        "| Field | Agreement | Kappa | A true | B true |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for field, stat in field_agreements.items():
        lines.append(f"| {field} | {stat['agreement']:.3f} | {stat['kappa']:.3f} | {stat['A_true']} | {stat['B_true']} |")
    lines += [
        "",
        "## Eligible Rows",
        "",
        f"- Both reviewers marked all three conditions and eligibility as true: {both_eligible}",
        f"- Reviewer A eligible rows: {a_eligible_n}",
        f"- Reviewer B eligible rows: {b_eligible_n}",
        f"- Maximum possible eligible rows after adjudicating all eligibility disagreements: {union_eligible_n}",
        f"- Meets minimum C3b retest size (>=8): {str(metrics['enough_for_retest_min8']).lower()}",
        f"- Meets ideal C3b retest size (>=10): {str(metrics['ideal_for_retest_min10']).lower()}",
        "",
        "## Interpretation",
        "",
    ]
    if both_eligible >= 8:
        lines.append("The eligibility audit found enough jointly accepted generic-loss rows to build a narrow C3b fallback retest.")
    else:
        lines.append("The eligibility audit did not find enough jointly accepted rows for a stable C3b retest; the strict natural sample pool is sparse.")
        if union_eligible_n < 8:
            lines.append("Even if every eligibility disagreement were adjudicated in favor of inclusion, the pool would remain below the pre-registered minimum of 8 rows.")
    lines += [
        "",
        "Outputs:",
        "- `round_C3b_eligibility_comparison.csv`",
        "- `round_C3b_eligibility_disagreements.csv`",
        "- `round_C3b_eligible_for_retest.csv`",
        "- `round_C3b_retest_base_from_eligible.csv`",
        "",
    ]
    (OUT / "round_C3b_eligibility_evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    output_files = list(OUT.glob("*"))
    manifest = {
        "version": "round_C3b_eligibility_evaluation_v1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "evaluated_after_dual_eligibility_review",
        "input_hashes": {
            "reviewer_A_completed": sha256_file(A_PATH),
            "reviewer_B_completed": sha256_file(B_PATH),
        },
        "metrics": metrics,
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.is_file()},
    }
    (OUT / "round_C3b_eligibility_evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
