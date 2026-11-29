from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
DIST_DIR = DATASET_ROOT / "annotation" / "round_B_reviewer_distribution"
DRAFT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"

PRIMARY_COMPLETED = DIST_DIR / "Round_B_Primary_Package" / "round_B_primary_reviewer_completed.csv"
PRIMARY_FALLBACK = DIST_DIR / "Round_B_Primary_Package" / "round_B_primary_reviewer.csv"
SECOND_COMPLETED = DIST_DIR / "Round_B_Second_Package" / "round_B_second_reviewer_completed.csv"
SECOND_FALLBACK = DIST_DIR / "Round_B_Second_Package" / "round_B_second_reviewer.csv"
SECOND_KEY = DIST_DIR / "Coordinator_Internal_Do_Not_Send" / "round_B_second_reviewer_key.csv"

QUEUE_OUT = DRAFT_DIR / "round_B_disagreement_queue.csv"
REPORT_OUT = DRAFT_DIR / "round_B_disagreement_queue_report.md"
SUMMARY_OUT = DRAFT_DIR / "round_B_double_review_agreement_summary.csv"
MANIFEST_OUT = DRAFT_DIR / "round_B_disagreement_queue_manifest.json"


LABELS = [
    "exact_candidate_support",
    "parent_level_only_support",
    "background_mention",
    "out_of_scope",
    "noise",
]
CONFIDENCE = ["high", "medium", "low"]
BOOLS = ["true", "false"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0].keys()) if rows else ["id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def chosen_inputs() -> tuple[Path, Path]:
    primary = PRIMARY_COMPLETED if PRIMARY_COMPLETED.exists() else PRIMARY_FALLBACK
    second = SECOND_COMPLETED if SECOND_COMPLETED.exists() else SECOND_FALLBACK
    return primary, second


def norm(value: str | None) -> str:
    return (value or "").strip()


def normalized_bool(value: str | None) -> tuple[str, bool]:
    value = norm(value).lower()
    if value == "":
        return "false", True
    return value, False


def exact_binary(label: str) -> str:
    return "exact" if label == "exact_candidate_support" else "nonexact"


def cohen_kappa(pairs: list[tuple[str, str]], categories: list[str]) -> float:
    if not pairs:
        return 0.0
    n = len(pairs)
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    pe = sum((a_counts[c] / n) * (b_counts[c] / n) for c in categories)
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def validate(rows: list[dict[str, str]], expected_n: int, reviewer_name: str, allow_blank_systematic: bool = False) -> list[str]:
    errors = []
    if len(rows) != expected_n:
        errors.append(f"{reviewer_name}: expected {expected_n} rows, found {len(rows)}")
    seen = set()
    for idx, row in enumerate(rows, start=2):
        key = (row.get("event_id"), row.get("tweet_id"))
        if key in seen:
            errors.append(f"{reviewer_name}: duplicate event_id+tweet_id at csv row {idx}: {key}")
        seen.add(key)
        label = norm(row.get("reviewer_label"))
        confidence = norm(row.get("review_confidence"))
        systematic = norm(row.get("systematic_boundary_error")).lower()
        if label not in LABELS:
            errors.append(f"{reviewer_name}: invalid reviewer_label at csv row {idx}: {label!r}")
        if confidence not in CONFIDENCE:
            errors.append(f"{reviewer_name}: invalid review_confidence at csv row {idx}: {confidence!r}")
        if systematic not in BOOLS:
            if not (allow_blank_systematic and systematic == ""):
                errors.append(f"{reviewer_name}: invalid systematic_boundary_error at csv row {idx}: {systematic!r}")
    return errors


def main() -> None:
    primary_path, second_path = chosen_inputs()
    primary_rows = read_csv(primary_path)
    second_rows = read_csv(second_path)
    key_rows = read_csv(SECOND_KEY)

    validation_errors = []
    validation_errors.extend(validate(primary_rows, 1484, "primary", allow_blank_systematic=False))
    validation_errors.extend(validate(second_rows, 1011, "second", allow_blank_systematic=True))

    second_keys = {(r["event_id"], r["tweet_id"]) for r in second_rows}
    key_keys = {(r["event_id"], r["tweet_id"]) for r in key_rows}
    if second_keys != key_keys:
        validation_errors.append(f"second reviewer rows do not match second key: missing={len(key_keys - second_keys)}, extra={len(second_keys - key_keys)}")

    if validation_errors:
        error_path = DRAFT_DIR / "round_B_disagreement_queue_validation_errors.json"
        error_path.write_text(json.dumps(validation_errors, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError(f"Validation failed. See {error_path}")

    primary_by_key = {(r["event_id"], r["tweet_id"]): r for r in primary_rows}
    key_reason = {(r["event_id"], r["tweet_id"]): r.get("second_review_reason", "") for r in key_rows}

    compared = []
    queue = []
    blank_second_systematic = 0
    for second in second_rows:
        key = (second["event_id"], second["tweet_id"])
        primary = primary_by_key.get(key)
        if primary is None:
            raise RuntimeError(f"Second review key not present in primary: {key}")

        a_label = norm(primary["reviewer_label"])
        b_label = norm(second["reviewer_label"])
        a_conf = norm(primary["review_confidence"])
        b_conf = norm(second["review_confidence"])
        a_sys, a_sys_blank = normalized_bool(primary.get("systematic_boundary_error"))
        b_sys, b_sys_blank = normalized_bool(second.get("systematic_boundary_error"))
        blank_second_systematic += 1 if b_sys_blank else 0
        compared.append((a_label, b_label, a_conf, b_conf, a_sys, b_sys))

        reasons = []
        if a_label != b_label:
            reasons.append("label_disagreement")
        if exact_binary(a_label) != exact_binary(b_label):
            reasons.append("exact_vs_nonexact_disagreement")
        if a_sys == "true" or b_sys == "true":
            reasons.append("systematic_boundary_error_marked")
        if a_conf == "low" and b_conf == "low":
            reasons.append("both_low_confidence")

        if not reasons:
            continue

        queue.append({
            "queue_id": f"RBQ_{len(queue)+1:04d}",
            "event_id": second["event_id"],
            "tweet_id": second["tweet_id"],
            "event_level": second.get("event_level", ""),
            "storyline_id": second.get("storyline_id", ""),
            "episode_id": second.get("episode_id", ""),
            "atomic_event_id": second.get("atomic_event_id", ""),
            "created_at": second.get("created_at", ""),
            "media_present": second.get("media_present", ""),
            "text_clean": second.get("text_clean", ""),
            "heuristic_support_reason": second.get("heuristic_support_reason", ""),
            "second_review_reason": second.get("second_review_reason") or key_reason.get(key, ""),
            "disagreement_reasons": "|".join(reasons),
            "reviewer_A_label": a_label,
            "reviewer_B_label": b_label,
            "reviewer_A_confidence": a_conf,
            "reviewer_B_confidence": b_conf,
            "reviewer_A_evidence_span": primary.get("evidence_span", ""),
            "reviewer_B_evidence_span": second.get("evidence_span", ""),
            "reviewer_A_systematic_boundary_error": a_sys,
            "reviewer_B_systematic_boundary_error": b_sys,
            "reviewer_A_notes": primary.get("review_notes", ""),
            "reviewer_B_notes": second.get("review_notes", ""),
            "adjudicated_label": "",
            "adjudication_confidence": "",
            "adjudication_reason": "",
            "systematic_boundary_error_final": "",
        })

    five_pairs = [(a, b) for a, b, *_ in compared]
    binary_pairs = [(exact_binary(a), exact_binary(b)) for a, b, *_ in compared]
    five_agree = sum(1 for a, b in five_pairs if a == b)
    binary_agree = sum(1 for a, b in binary_pairs if a == b)
    label_disagreement_n = sum(1 for a, b in five_pairs if a != b)
    exact_disagreement_n = sum(1 for a, b in binary_pairs if a != b)
    both_low_n = sum(1 for _, _, ac, bc, _, _ in compared if ac == "low" and bc == "low")
    sys_marked_n = sum(1 for *_, a_sys, b_sys in compared if a_sys == "true" or b_sys == "true")

    summary_rows = [
        {"metric": "compared_rows", "value": len(compared)},
        {"metric": "queue_rows", "value": len(queue)},
        {"metric": "five_class_exact_agreement", "value": round(five_agree / len(compared), 6)},
        {"metric": "five_class_cohen_kappa", "value": round(cohen_kappa(five_pairs, LABELS), 6)},
        {"metric": "exact_vs_nonexact_agreement", "value": round(binary_agree / len(compared), 6)},
        {"metric": "exact_vs_nonexact_cohen_kappa", "value": round(cohen_kappa(binary_pairs, ["exact", "nonexact"]), 6)},
        {"metric": "label_disagreement_rows", "value": label_disagreement_n},
        {"metric": "exact_vs_nonexact_disagreement_rows", "value": exact_disagreement_n},
        {"metric": "systematic_boundary_marked_rows", "value": sys_marked_n},
        {"metric": "both_low_confidence_rows", "value": both_low_n},
        {"metric": "second_blank_systematic_boundary_error_normalized_to_false", "value": blank_second_systematic},
    ]

    write_csv(queue, QUEUE_OUT)
    write_csv(summary_rows, SUMMARY_OUT, fields=["metric", "value"])

    reason_counts = Counter()
    for row in queue:
        for reason in row["disagreement_reasons"].split("|"):
            reason_counts[reason] += 1
    label_pair_counts = Counter((a, b) for a, b in five_pairs if a != b)
    queue_by_storyline = Counter(row["storyline_id"] for row in queue)
    queue_by_second_reason = Counter(row["second_review_reason"] for row in queue)

    report = [
        "# Round B Disagreement Queue Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Primary input: `{primary_path.name}`",
        f"- Primary SHA-256: `{sha256_file(primary_path)}`",
        f"- Second input: `{second_path.name}`",
        f"- Second SHA-256: `{sha256_file(second_path)}`",
        f"- Second key SHA-256: `{sha256_file(SECOND_KEY)}`",
        "",
        "## Validation",
        "",
        "- Primary rows: 1484",
        "- Second rows: 1011",
        "- Second rows match internal key: yes",
        f"- Second reviewer blank `systematic_boundary_error` values normalized to `false`: {blank_second_systematic}",
        "",
        "## Agreement",
        "",
        f"- Compared rows: {len(compared)}",
        f"- Five-class exact agreement: {five_agree}/{len(compared)} = {five_agree / len(compared):.4f}",
        f"- Five-class Cohen's kappa: {cohen_kappa(five_pairs, LABELS):.4f}",
        f"- Exact-vs-nonexact agreement: {binary_agree}/{len(compared)} = {binary_agree / len(compared):.4f}",
        f"- Exact-vs-nonexact Cohen's kappa: {cohen_kappa(binary_pairs, ['exact', 'nonexact']):.4f}",
        "",
        "## Queue",
        "",
        f"- Queue rows: {len(queue)}",
        f"- Label disagreement rows: {label_disagreement_n}",
        f"- Exact-vs-nonexact disagreement rows: {exact_disagreement_n}",
        f"- Systematic-boundary rows: {sys_marked_n}",
        f"- Both-low-confidence rows: {both_low_n}",
        "",
        "## Queue Reason Counts",
        "",
        "| Reason | Rows |",
        "| --- | ---: |",
    ]
    for reason, count in reason_counts.most_common():
        report.append(f"| {reason} | {count} |")
    report.extend(["", "## Queue By Second-review Reason", "", "| Reason | Rows |", "| --- | ---: |"])
    for reason, count in queue_by_second_reason.most_common():
        report.append(f"| {reason} | {count} |")
    report.extend(["", "## Queue By Storyline", "", "| Storyline | Rows |", "| --- | ---: |"])
    for story, count in queue_by_storyline.most_common():
        report.append(f"| {story} | {count} |")
    report.extend(["", "## Top Label Disagreement Pairs", "", "| Reviewer A | Reviewer B | Rows |", "| --- | --- | ---: |"])
    for (a, b), count in label_pair_counts.most_common(20):
        report.append(f"| {a} | {b} | {count} |")
    report.extend(
        [
            "",
            "## Next Step",
            "",
            "Send only `round_B_disagreement_queue.csv` plus the adjudication protocol and v2 Event Cards to Reviewer C. Do not send primary/second full files or the internal key.",
        ]
    )
    REPORT_OUT.write_text("\n".join(report), encoding="utf-8")

    manifest = {
        "version": "round_B_disagreement_queue_v1.0",
        "status": "ready_for_adjudication",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "primary": str(primary_path),
            "primary_sha256": sha256_file(primary_path),
            "second": str(second_path),
            "second_sha256": sha256_file(second_path),
            "second_key": str(SECOND_KEY),
            "second_key_sha256": sha256_file(SECOND_KEY),
        },
        "outputs": {
            "queue": str(QUEUE_OUT),
            "queue_sha256": sha256_file(QUEUE_OUT),
            "report": str(REPORT_OUT),
            "report_sha256": sha256_file(REPORT_OUT),
            "summary": str(SUMMARY_OUT),
            "summary_sha256": sha256_file(SUMMARY_OUT),
        },
        "counts": {
            "compared_rows": len(compared),
            "queue_rows": len(queue),
            "label_disagreement_rows": label_disagreement_n,
            "exact_vs_nonexact_disagreement_rows": exact_disagreement_n,
            "systematic_boundary_rows": sys_marked_n,
            "both_low_confidence_rows": both_low_n,
            "second_blank_systematic_boundary_error_normalized_to_false": blank_second_systematic,
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest["counts"] | {
        "five_class_agreement": round(five_agree / len(compared), 6),
        "five_class_kappa": round(cohen_kappa(five_pairs, LABELS), 6),
        "exact_binary_agreement": round(binary_agree / len(compared), 6),
        "exact_binary_kappa": round(cohen_kappa(binary_pairs, ["exact", "nonexact"]), 6),
        "queue": str(QUEUE_OUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
