from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
DIST_DIR = DATASET_ROOT / "annotation" / "round_B_reviewer_distribution"
DRAFT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"

PRIMARY = DIST_DIR / "Round_B_Primary_Package" / "round_B_primary_reviewer_completed.csv"
SECOND = DIST_DIR / "Round_B_Second_Package" / "round_B_second_reviewer.csv"
SECOND_KEY = DIST_DIR / "Coordinator_Internal_Do_Not_Send" / "round_B_second_reviewer_key.csv"
ADJUDICATED = DRAFT_DIR / "round_B_disagreement_queue_adjudicated.csv"
ATOMIC_V2 = DRAFT_DIR / "atomic_events_v2_draft.csv"
EPISODES_V2 = DRAFT_DIR / "episodes_v2_draft.csv"

FINAL_LABELS = DRAFT_DIR / "round_B_final_labels.csv"
AGREEMENT_REPORT = DRAFT_DIR / "round_B_reviewer_agreement_report.md"
CONFUSION = DRAFT_DIR / "round_B_agreement_confusion_matrix.csv"
TRANSITION = DRAFT_DIR / "round_B_adjudication_transition_matrix.csv"
CANDIDATE_SUMMARY = DRAFT_DIR / "round_B_candidate_coverage_summary.csv"
RETENTION = DRAFT_DIR / "round_B_candidate_retention_decisions.csv"
FINAL_REPORT = DRAFT_DIR / "round_B_finalization_report.md"
MANIFEST = DRAFT_DIR / "round_B_finalization_manifest.json"

LABELS = [
    "exact_candidate_support",
    "parent_level_only_support",
    "background_mention",
    "out_of_scope",
    "noise",
]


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


def norm(value: str | None) -> str:
    return (value or "").strip()


def bool_norm(value: str | None) -> str:
    value = norm(value).lower()
    return value if value in {"true", "false"} else "false"


def exact_binary(label: str) -> str:
    return "exact" if label == "exact_candidate_support" else "nonexact"


def cohen_kappa(pairs: list[tuple[str, str]], categories: list[str]) -> float:
    if not pairs:
        return 0.0
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    pe = sum((a_counts[c] / n) * (b_counts[c] / n) for c in categories)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def parent_event_id(row: dict[str, str], atomic_parent: dict[str, str], episode_parent: dict[str, str]) -> str:
    if row["event_level"] == "atomic_event":
        return atomic_parent.get(row["event_id"], row.get("episode_id", ""))
    return episode_parent.get(row["event_id"], row.get("storyline_id", ""))


def retention_for(row: dict[str, Any], round_a_clear: bool = True) -> tuple[str, str]:
    event_level = row["event_level"]
    exact_n = int(row["manual_exact_support_n"])
    parent_n = int(row["manual_parent_level_n"])
    reviewed = int(row["manual_review_n"])
    precision = float(row["manual_precision_estimate"])
    sys_n = int(row["systematic_boundary_error_n"])
    if event_level == "atomic_event":
        if sys_n > 0:
            return "demote_or_remove", "systematic_boundary_error"
        if exact_n >= 5 and precision >= 0.20:
            return "keep", "atomic_keep_exact_n>=5_precision>=0.20"
        if exact_n in {3, 4} and round_a_clear:
            return "sparse_but_usable", "atomic_sparse_exact_n_3_or_4_round_A_clear"
        if exact_n <= 2:
            return "demote_or_remove", "atomic_exact_n<=2"
        if parent_n > exact_n and parent_n / reviewed >= 0.5:
            return "demote_or_remove", "atomic_mostly_parent_level"
        return "manual_review_required", "atomic_borderline"
    # Episode rules are deliberately non-atomic.
    if exact_n >= 5:
        return "provisional_keep", "episode_has_stable_exact_candidate_support"
    if exact_n >= 1 and (exact_n + parent_n) / reviewed >= 0.5:
        return "manual_review_required", "episode_linkable_but_exact_sparse"
    if parent_n / reviewed >= 0.5:
        return "provisional_revise", "episode_mostly_storyline_level"
    return "manual_review_required", "episode_insufficient_or_noisy_support"


def main() -> None:
    primary_rows = read_csv(PRIMARY)
    second_rows = read_csv(SECOND)
    key_rows = read_csv(SECOND_KEY)
    adjudicated_rows = read_csv(ADJUDICATED)
    atomic_rows = read_csv(ATOMIC_V2)
    episode_rows = read_csv(EPISODES_V2)

    if len(primary_rows) != 1484:
        raise RuntimeError(f"Expected 1484 primary rows, found {len(primary_rows)}")
    if len(second_rows) != 1011:
        raise RuntimeError(f"Expected 1011 second rows, found {len(second_rows)}")
    if len(adjudicated_rows) != 512:
        raise RuntimeError(f"Expected 512 adjudicated rows, found {len(adjudicated_rows)}")

    second_by_key = {(r["event_id"], r["tweet_id"]): r for r in second_rows}
    second_key_set = {(r["event_id"], r["tweet_id"]) for r in key_rows}
    if set(second_by_key) != second_key_set:
        raise RuntimeError("Second review rows do not match second reviewer key.")
    adjudicated_by_key = {(r["event_id"], r["tweet_id"]): r for r in adjudicated_rows}

    atomic_parent = {r["atomic_event_id"]: r["episode_id"] for r in atomic_rows}
    episode_parent = {r["episode_id"]: r["storyline_id"] for r in episode_rows}
    atomic_ids = set(atomic_parent)

    final_rows = []
    source_counts = Counter()
    for primary in primary_rows:
        key = (primary["event_id"], primary["tweet_id"])
        second = second_by_key.get(key)
        adjudicated = adjudicated_by_key.get(key)
        a_label = norm(primary["reviewer_label"])
        a_conf = norm(primary["review_confidence"])
        b_label = norm(second["reviewer_label"]) if second else ""
        b_conf = norm(second["review_confidence"]) if second else ""
        adj_label = norm(adjudicated["adjudicated_label"]) if adjudicated else ""
        adj_conf = norm(adjudicated["adjudication_confidence"]) if adjudicated else ""

        if second is None:
            final_label = a_label
            final_conf = a_conf
            final_source = "primary_only"
            final_reason = "Only primary reviewer covered this row."
            sys_final = bool_norm(primary.get("systematic_boundary_error"))
        elif a_label == b_label:
            final_label = a_label
            final_conf = "high" if a_conf == "high" and b_conf == "high" else "medium"
            final_source = "reviewer_consensus"
            final_reason = "Primary and second reviewer agreed."
            sys_final = "true" if bool_norm(primary.get("systematic_boundary_error")) == "true" or bool_norm(second.get("systematic_boundary_error")) == "true" else "false"
        else:
            if adjudicated is None:
                raise RuntimeError(f"Missing adjudication for disagreement {key}")
            final_label = adj_label
            final_conf = adj_conf
            final_source = "adjudication"
            final_reason = adjudicated["adjudication_reason"]
            sys_final = bool_norm(adjudicated.get("systematic_boundary_error_final"))

        source_counts[final_source] += 1
        out = primary.copy()
        out["parent_event_id"] = parent_event_id(primary, atomic_parent, episode_parent)
        out["reviewer_A_label"] = a_label
        out["reviewer_B_label"] = b_label
        out["adjudicated_label"] = adj_label
        out["final_label"] = final_label
        out["final_label_source"] = final_source
        out["reviewer_A_confidence"] = a_conf
        out["reviewer_B_confidence"] = b_conf
        out["adjudication_confidence"] = adj_conf
        out["final_confidence"] = final_conf
        out["final_reason"] = final_reason
        out["systematic_boundary_error_final"] = sys_final
        final_rows.append(out)

    if source_counts["primary_only"] != 473 or source_counts["reviewer_consensus"] != 499 or source_counts["adjudication"] != 512:
        raise RuntimeError(f"Unexpected final label source counts: {source_counts}")

    write_csv(final_rows, FINAL_LABELS, fields=list(final_rows[0].keys()))

    # Pre-adjudication agreement on the 1011 double-reviewed rows.
    agreement_pairs = []
    for second in second_rows:
        primary = next(r for r in final_rows if r["event_id"] == second["event_id"] and r["tweet_id"] == second["tweet_id"])
        agreement_pairs.append((primary["reviewer_A_label"], second["reviewer_label"]))
    five_agree = sum(1 for a, b in agreement_pairs if a == b)
    binary_pairs = [(exact_binary(a), exact_binary(b)) for a, b in agreement_pairs]
    binary_agree = sum(1 for a, b in binary_pairs if a == b)

    confusion_rows = []
    confusion_counter = Counter(agreement_pairs)
    for a in LABELS:
        for b in LABELS:
            confusion_rows.append({"reviewer_A_label": a, "reviewer_B_label": b, "count": confusion_counter[(a, b)]})
    write_csv(confusion_rows, CONFUSION, fields=["reviewer_A_label", "reviewer_B_label", "count"])

    transition_counter = Counter((r["reviewer_A_label"], r["reviewer_B_label"], r["adjudicated_label"]) for r in adjudicated_rows)
    transition_rows = [
        {"reviewer_A_label": a, "reviewer_B_label": b, "adjudicated_label": c, "count": count}
        for (a, b, c), count in sorted(transition_counter.items())
    ]
    write_csv(transition_rows, TRANSITION, fields=["reviewer_A_label", "reviewer_B_label", "adjudicated_label", "count"])

    # Candidate-level final coverage.
    by_event: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in final_rows:
        by_event[row["event_id"]].append(row)

    summary_rows = []
    for event_id, rows in sorted(by_event.items()):
        counts = Counter(r["final_label"] for r in rows)
        n = len(rows)
        exact_n = counts["exact_candidate_support"]
        parent_n = counts["parent_level_only_support"]
        background_n = counts["background_mention"]
        out_scope_n = counts["out_of_scope"]
        noise_n = counts["noise"]
        sys_n = sum(1 for r in rows if r["systematic_boundary_error_final"] == "true")
        first = rows[0]
        precision = exact_n / n if n else 0.0
        linkable = (exact_n + parent_n) / n if n else 0.0
        # A conservative descriptive lower-bound count, not a population CI.
        exact_lower_bound = exact_n
        summary_rows.append({
            "event_id": event_id,
            "event_level": first["event_level"],
            "storyline_id": first["storyline_id"],
            "parent_event_id": first["parent_event_id"],
            "manual_review_n": n,
            "manual_exact_support_n": exact_n,
            "manual_parent_level_n": parent_n,
            "manual_background_n": background_n,
            "manual_out_of_scope_n": out_scope_n,
            "manual_noise_n": noise_n,
            "manual_precision_estimate": round(precision, 6),
            "linkable_support_rate": round(linkable, 6),
            "exact_support_lower_bound": exact_lower_bound,
            "primary_only_n": sum(1 for r in rows if r["final_label_source"] == "primary_only"),
            "reviewer_consensus_n": sum(1 for r in rows if r["final_label_source"] == "reviewer_consensus"),
            "adjudicated_n": sum(1 for r in rows if r["final_label_source"] == "adjudication"),
            "systematic_boundary_error_n": sys_n,
        })
    write_csv(summary_rows, CANDIDATE_SUMMARY)

    retention_rows = []
    for row in summary_rows:
        rule_result, reason = retention_for(row)
        # Map rule result to requested decision vocabulary.
        if row["event_level"] == "atomic_event":
            if rule_result == "keep":
                provisional = "provisional_keep"
            elif rule_result == "sparse_but_usable":
                provisional = "provisional_sparse_but_usable"
            elif rule_result == "demote_or_remove":
                provisional = "provisional_demote_or_remove"
            else:
                provisional = "manual_adjudication_required"
        else:
            provisional = rule_result
        retention_rows.append({
            "event_id": row["event_id"],
            "event_level": row["event_level"],
            "exact_n": row["manual_exact_support_n"],
            "precision": row["manual_precision_estimate"],
            "linkable_rate": row["linkable_support_rate"],
            "preregistered_rule_result": rule_result,
            "provisional_decision": provisional,
            "rule_reason": reason,
            "manual_override": "false",
            "override_reason": "",
        })
    write_csv(retention_rows, RETENTION)

    retention_counts = Counter(r["provisional_decision"] for r in retention_rows)
    final_label_counts = Counter(r["final_label"] for r in final_rows)
    event_level_retention = Counter((r["event_level"], r["provisional_decision"]) for r in retention_rows)

    report_lines = [
        "# Round B Finalization Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Final Label Consolidation",
        "",
        f"- Total rows: {len(final_rows)}",
        f"- Primary only: {source_counts['primary_only']}",
        f"- Reviewer consensus: {source_counts['reviewer_consensus']}",
        f"- Adjudication: {source_counts['adjudication']}",
        "",
        "## Pre-adjudication Agreement",
        "",
        f"- Double-reviewed rows: {len(agreement_pairs)}",
        f"- Five-class exact agreement: {five_agree}/{len(agreement_pairs)} = {five_agree / len(agreement_pairs):.4f}",
        f"- Five-class Cohen's kappa: {cohen_kappa(agreement_pairs, LABELS):.4f}",
        f"- Exact-vs-nonexact agreement: {binary_agree}/{len(binary_pairs)} = {binary_agree / len(binary_pairs):.4f}",
        f"- Exact-vs-nonexact Cohen's kappa: {cohen_kappa(binary_pairs, ['exact', 'nonexact']):.4f}",
        "",
        "## Final Label Distribution",
        "",
        "| Label | Rows |",
        "| --- | ---: |",
    ]
    for label, count in final_label_counts.most_common():
        report_lines.append(f"| {label} | {count} |")
    report_lines.extend(["", "## Retention Decisions", "", "| Decision | Candidates |", "| --- | ---: |"])
    for decision, count in retention_counts.most_common():
        report_lines.append(f"| {decision} | {count} |")
    report_lines.extend(["", "## Retention By Event Level", "", "| Event level | Decision | Candidates |", "| --- | --- | ---: |"])
    for (level, decision), count in sorted(event_level_retention.items()):
        report_lines.append(f"| {level} | {decision} | {count} |")
    report_lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Event Cards are not frozen by this step.",
            "- Retention decisions are provisional applications of the pre-registered rules.",
            "- Formal Round C remains blocked until v3 draft Event Cards are generated from these provisional decisions.",
        ]
    )
    FINAL_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    AGREEMENT_REPORT.write_text("\n".join(report_lines[: report_lines.index("## Final Label Distribution")]), encoding="utf-8")

    manifest = {
        "version": "round_B_finalization_v1.0",
        "status": "completed_provisional_retention_not_frozen",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "primary": str(PRIMARY),
            "primary_sha256": sha256_file(PRIMARY),
            "second": str(SECOND),
            "second_sha256": sha256_file(SECOND),
            "second_key": str(SECOND_KEY),
            "second_key_sha256": sha256_file(SECOND_KEY),
            "adjudicated": str(ADJUDICATED),
            "adjudicated_sha256": sha256_file(ADJUDICATED),
        },
        "outputs": {
            "final_labels": str(FINAL_LABELS),
            "final_labels_sha256": sha256_file(FINAL_LABELS),
            "agreement_report": str(AGREEMENT_REPORT),
            "agreement_report_sha256": sha256_file(AGREEMENT_REPORT),
            "confusion_matrix": str(CONFUSION),
            "confusion_matrix_sha256": sha256_file(CONFUSION),
            "adjudication_transition_matrix": str(TRANSITION),
            "adjudication_transition_matrix_sha256": sha256_file(TRANSITION),
            "candidate_coverage_summary": str(CANDIDATE_SUMMARY),
            "candidate_coverage_summary_sha256": sha256_file(CANDIDATE_SUMMARY),
            "candidate_retention_decisions": str(RETENTION),
            "candidate_retention_decisions_sha256": sha256_file(RETENTION),
            "finalization_report": str(FINAL_REPORT),
            "finalization_report_sha256": sha256_file(FINAL_REPORT),
        },
        "counts": {
            "final_rows": len(final_rows),
            "primary_only": source_counts["primary_only"],
            "reviewer_consensus": source_counts["reviewer_consensus"],
            "adjudication": source_counts["adjudication"],
            "candidate_count": len(summary_rows),
            "retention_counts": dict(retention_counts),
            "five_class_agreement": round(five_agree / len(agreement_pairs), 6),
            "five_class_kappa": round(cohen_kappa(agreement_pairs, LABELS), 6),
            "exact_binary_agreement": round(binary_agree / len(binary_pairs), 6),
            "exact_binary_kappa": round(cohen_kappa(binary_pairs, ["exact", "nonexact"]), 6),
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest["counts"] | {"outputs": manifest["outputs"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
