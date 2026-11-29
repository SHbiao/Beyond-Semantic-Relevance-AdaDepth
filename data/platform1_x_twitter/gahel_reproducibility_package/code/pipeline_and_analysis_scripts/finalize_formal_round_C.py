from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\07_formal_round_C_package")
AGREE_DIR = ROOT / "09_formal_round_C_agreement"
ADJ_FILE = AGREE_DIR / "adjudication_package" / "formal_round_C_disagreement_queue_adjudicated.csv"
DIST = ROOT / "reviewer_distribution"
OUT_DIR = ROOT / "10_formal_round_C_finalization"
V3_DIR = ROOT.parent / "06_event_card_v3_draft"

LABELS = [
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
]
CONFIDENCE = {"high", "medium", "low"}
SYS = {"true", "false"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def cohen_kappa(pairs: list[tuple[str, str]], labels: list[str]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else float("nan")
    return (po - pe) / (1 - pe)


def completed_path(reviewer: str) -> Path:
    return DIST / f"Formal_Round_C_Reviewer_{reviewer}" / f"reviewer_{reviewer}" / f"formal_round_C_reviewer_{reviewer}_completed.csv"


def validate_adjudication(queue_rows: list[dict[str, str]], adj_rows: list[dict[str, str]]) -> list[str]:
    errors = []
    if len(adj_rows) != len(queue_rows):
        errors.append(f"adjudicated_row_count_mismatch:{len(adj_rows)}!={len(queue_rows)}")
    queue_ids = {r["queue_id"] for r in queue_rows}
    adj_ids = {r["queue_id"] for r in adj_rows}
    if queue_ids != adj_ids:
        errors.append(f"adjudicated_queue_id_mismatch:missing={len(queue_ids-adj_ids)},extra={len(adj_ids-queue_ids)}")
    for row in adj_rows:
        qid = row["queue_id"]
        if row.get("adjudicated_label", "").strip() not in LABELS:
            errors.append(f"{qid}:illegal_adjudicated_label:{row.get('adjudicated_label','')}")
        if row.get("adjudication_confidence", "").strip() not in CONFIDENCE:
            errors.append(f"{qid}:illegal_adjudication_confidence:{row.get('adjudication_confidence','')}")
        if not row.get("adjudication_reason", "").strip():
            errors.append(f"{qid}:missing_adjudication_reason")
        if row.get("systematic_boundary_error_final", "").strip() not in SYS:
            errors.append(f"{qid}:illegal_systematic_boundary_error_final:{row.get('systematic_boundary_error_final','')}")
    return errors


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_a = read_csv(completed_path("A"))
    rows_b = read_csv(completed_path("B"))
    by_a = {r["round_c_id"]: r for r in rows_a}
    by_b = {r["round_c_id"]: r for r in rows_b}
    queue_rows = read_csv(AGREE_DIR / "formal_round_C_disagreement_queue.csv")
    adj_rows = read_csv(ADJ_FILE)
    adj_by_round_id = {r["round_c_id"]: r for r in adj_rows}
    validation_errors = validate_adjudication(queue_rows, adj_rows)

    final_rows = []
    for rid in sorted(by_a):
        a = by_a[rid]
        b = by_b[rid]
        agreed = a["reviewer_label"] == b["reviewer_label"]
        adj = adj_by_round_id.get(rid)
        if agreed:
            final_label = a["reviewer_label"]
            final_source = "reviewer_consensus"
            final_conf = a["review_confidence"] if a["review_confidence"] == b["review_confidence"] else "medium"
            final_reason = "Reviewer A and B agreed."
            sys_final = "true" if a["systematic_boundary_error"] == "true" or b["systematic_boundary_error"] == "true" else "false"
        else:
            if not adj:
                validation_errors.append(f"{rid}:missing_adjudication")
                adjudication_queue_id = ""
                final_label = ""
                final_source = "missing_adjudication"
                final_conf = ""
                final_reason = ""
                sys_final = ""
            else:
                adjudication_queue_id = adj["queue_id"]
                final_label = adj["adjudicated_label"]
                final_source = "adjudication"
                final_conf = adj["adjudication_confidence"]
                final_reason = adj["adjudication_reason"]
                sys_final = adj["systematic_boundary_error_final"]
        if agreed:
            adjudication_queue_id = ""
        final_rows.append({
            "adjudication_queue_id": adjudication_queue_id,
            "round_c_id": rid,
            "conflict_type": a["conflict_type"],
            "boundary_note": a["boundary_note"],
            "text": a["text"],
            "created_at": a["created_at"],
            "media_present": a["media_present"],
            "candidate_A_id": a["candidate_A_id"],
            "candidate_A_level": a["candidate_A_level"],
            "candidate_A_summary": a["candidate_A_summary"],
            "candidate_B_id": a["candidate_B_id"],
            "candidate_B_level": a["candidate_B_level"],
            "candidate_B_summary": a["candidate_B_summary"],
            "shared_parent_id": a["shared_parent_id"],
            "diagnostic_only": a["diagnostic_only"],
            "stable_boundary_metric": a["stable_boundary_metric"],
            "reviewer_A_label": a["reviewer_label"],
            "reviewer_A_confidence": a["review_confidence"],
            "reviewer_A_evidence_span": a["evidence_span"],
            "reviewer_A_systematic_boundary_error": a["systematic_boundary_error"],
            "reviewer_A_notes": a["review_notes"],
            "reviewer_B_label": b["reviewer_label"],
            "reviewer_B_confidence": b["review_confidence"],
            "reviewer_B_evidence_span": b["evidence_span"],
            "reviewer_B_systematic_boundary_error": b["systematic_boundary_error"],
            "reviewer_B_notes": b["review_notes"],
            "adjudicated_label": adj["adjudicated_label"] if adj else "",
            "adjudication_confidence": adj["adjudication_confidence"] if adj else "",
            "adjudication_reason": adj["adjudication_reason"] if adj else "",
            "final_label": final_label,
            "final_label_source": final_source,
            "final_confidence": final_conf,
            "final_reason": final_reason,
            "systematic_boundary_error_final": sys_final,
        })

    final_fields = list(final_rows[0].keys())
    final_path = OUT_DIR / "formal_round_C_final_labels.csv"
    write_csv(final_path, final_rows, final_fields)

    final_dist = Counter(r["final_label"] for r in final_rows)
    source_dist = Counter(r["final_label_source"] for r in final_rows)
    conflict_summary = []
    for ctype in sorted({r["conflict_type"] for r in final_rows}):
        rows = [r for r in final_rows if r["conflict_type"] == ctype]
        conflict_summary.append({
            "conflict_type": ctype,
            "row_count": len(rows),
            "reviewer_consensus_n": sum(1 for r in rows if r["final_label_source"] == "reviewer_consensus"),
            "adjudication_n": sum(1 for r in rows if r["final_label_source"] == "adjudication"),
            "systematic_boundary_error_final_n": sum(1 for r in rows if r["systematic_boundary_error_final"] == "true"),
            "supports_candidate_A": sum(1 for r in rows if r["final_label"] == "supports_candidate_A"),
            "supports_candidate_B": sum(1 for r in rows if r["final_label"] == "supports_candidate_B"),
            "supports_both": sum(1 for r in rows if r["final_label"] == "supports_both"),
            "supports_shared_parent_only": sum(1 for r in rows if r["final_label"] == "supports_shared_parent_only"),
            "supports_neither": sum(1 for r in rows if r["final_label"] == "supports_neither"),
            "insufficient_context": sum(1 for r in rows if r["final_label"] == "insufficient_context"),
        })
    write_csv(
        OUT_DIR / "formal_round_C_final_conflict_summary.csv",
        conflict_summary,
        [
            "conflict_type", "row_count", "reviewer_consensus_n", "adjudication_n", "systematic_boundary_error_final_n",
            "supports_candidate_A", "supports_candidate_B", "supports_both", "supports_shared_parent_only",
            "supports_neither", "insufficient_context",
        ],
    )

    systematic_rows = [r for r in final_rows if r["systematic_boundary_error_final"] == "true"]
    write_csv(
        OUT_DIR / "formal_round_C_systematic_boundary_errors.csv",
        systematic_rows,
        final_fields,
    )

    pair_rows = defaultdict(lambda: {"row_count": 0, "systematic_boundary_error_final_n": 0, "insufficient_context_n": 0, "supports_shared_parent_only_n": 0})
    for row in final_rows:
        pair_a, pair_b = sorted([row["candidate_A_id"], row["candidate_B_id"]])
        key = (pair_a, pair_b, row["conflict_type"], row["diagnostic_only"], row["stable_boundary_metric"])
        pair_rows[key]["row_count"] += 1
        pair_rows[key]["systematic_boundary_error_final_n"] += 1 if row["systematic_boundary_error_final"] == "true" else 0
        pair_rows[key]["insufficient_context_n"] += 1 if row["final_label"] == "insufficient_context" else 0
        pair_rows[key]["supports_shared_parent_only_n"] += 1 if row["final_label"] == "supports_shared_parent_only" else 0
    pair_summary = []
    for (a, b, ctype, diag, stable), vals in sorted(pair_rows.items()):
        n = vals["row_count"]
        action = "pass"
        reason = "boundary validated without systematic error signal"
        if vals["systematic_boundary_error_final_n"] > 0:
            action = "boundary_review_required"
            reason = "systematic_boundary_error_final present"
        elif vals["insufficient_context_n"] / n > 0.25:
            action = "boundary_review_required"
            reason = "insufficient_context rate > 25%"
        pair_summary.append({
            "candidate_A_id": a,
            "candidate_B_id": b,
            "conflict_type": ctype,
            "diagnostic_only": diag,
            "stable_boundary_metric": stable,
            "row_count": n,
            "systematic_boundary_error_final_n": vals["systematic_boundary_error_final_n"],
            "insufficient_context_n": vals["insufficient_context_n"],
            "insufficient_context_rate": vals["insufficient_context_n"] / n,
            "supports_shared_parent_only_n": vals["supports_shared_parent_only_n"],
            "round_C_pair_action": action,
            "action_reason": reason,
        })
    write_csv(
        OUT_DIR / "formal_round_C_pair_boundary_actions.csv",
        pair_summary,
        [
            "candidate_A_id", "candidate_B_id", "conflict_type", "diagnostic_only", "stable_boundary_metric",
            "row_count", "systematic_boundary_error_final_n", "insufficient_context_n", "insufficient_context_rate",
            "supports_shared_parent_only_n", "round_C_pair_action", "action_reason",
        ],
    )

    pre_metrics = json.loads((AGREE_DIR / "formal_round_C_agreement_manifest.json").read_text(encoding="utf-8"))["metrics"]
    report = f"""# Formal Round C Finalization Report

Generated at: {datetime.now(timezone.utc).isoformat()}

## Adjudication Validation

| Check | Result |
| --- | --- |
| Adjudicated rows | {len(adj_rows)} |
| Expected disagreement rows | {len(queue_rows)} |
| Validation errors | {len(validation_errors)} |

```text
{chr(10).join(validation_errors) if validation_errors else "none"}
```

## Pre-adjudication Agreement

| Metric | Value |
| --- | ---: |
| Six-class exact agreement | {pre_metrics['six_class_exact_agreement']:.4f} |
| Six-class Cohen's kappa | {pre_metrics['six_class_cohen_kappa']:.4f} |
| Candidate-specific binary agreement | {pre_metrics['candidate_specific_binary_agreement']:.4f} |
| Candidate-specific binary kappa | {pre_metrics['candidate_specific_binary_kappa']:.4f} |
| A-vs-B core direction agreement | {pre_metrics['a_vs_b_core_direction_agreement']:.4f} |
| Disagreements | {pre_metrics['disagreement_count']} |

Pre-registered agreement gates were not passed before adjudication. Round C should be treated as a boundary diagnosis and adjudicated validation stage, not as evidence that the final Gold protocol is already ready.

## Final Label Source Distribution

| Source | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(source_dist.items()))}

## Final Label Distribution

| Label | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(final_dist.items()))}

## Systematic Boundary Errors

| Count | Detail |
| ---: | --- |
| {len(systematic_rows)} | {systematic_rows[0]['candidate_A_id'] + ' vs ' + systematic_rows[0]['candidate_B_id'] if systematic_rows else 'none'} |

The flagged row indicates a terminology boundary issue around `the rocket` between Super Heavy booster and Starship upper stage. This requires boundary note clarification before Event Card freeze.

## Decision

Event Card v3 should not be frozen yet. Apply the Round C pair boundary action table, clarify the AE33_04A/AE33_04B boundary note, and then decide whether a small retest is necessary for the affected IFT2 boundary.
"""
    report_path = OUT_DIR / "formal_round_C_finalization_report.md"
    report_path.write_text(report, encoding="utf-8")

    paths = [
        completed_path("A"), completed_path("B"), ADJ_FILE,
        final_path,
        OUT_DIR / "formal_round_C_final_conflict_summary.csv",
        OUT_DIR / "formal_round_C_systematic_boundary_errors.csv",
        OUT_DIR / "formal_round_C_pair_boundary_actions.csv",
        report_path,
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "round_C_finalized_event_card_freeze_blocked",
        "adjudicated_rows": len(adj_rows),
        "final_row_count": len(final_rows),
        "validation_errors": validation_errors,
        "final_label_distribution": dict(sorted(final_dist.items())),
        "final_label_source_distribution": dict(sorted(source_dist.items())),
        "systematic_boundary_error_final_count": len(systematic_rows),
        "boundary_review_required_pairs": [r for r in pair_summary if r["round_C_pair_action"] != "pass"],
        "input_output_hashes": {str(p): sha256_file(p) for p in paths if p.exists()},
    }
    manifest_path = OUT_DIR / "formal_round_C_finalization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": manifest["status"],
        "final_rows": len(final_rows),
        "adjudicated_rows": len(adj_rows),
        "validation_error_count": len(validation_errors),
        "systematic_boundary_error_final_count": len(systematic_rows),
        "report": str(report_path),
        "final_labels": str(final_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
