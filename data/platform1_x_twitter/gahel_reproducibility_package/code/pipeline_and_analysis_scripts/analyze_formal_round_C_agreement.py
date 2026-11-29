from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\07_formal_round_C_package")
DIST = ROOT / "reviewer_distribution"
OUT_DIR = ROOT / "09_formal_round_C_agreement"
ADJ_DIR = OUT_DIR / "adjudication_package"

LABELS = [
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
]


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
    if math.isclose(1.0, pe):
        return 1.0 if math.isclose(po, 1.0) else float("nan")
    return (po - pe) / (1 - pe)


def collapse_exact(label: str) -> str:
    return "candidate_specific" if label in {"supports_candidate_A", "supports_candidate_B", "supports_both"} else "non_candidate_specific"


def collapse_direction(label: str) -> str:
    if label in {"supports_candidate_A", "supports_candidate_B"}:
        return label
    return "non_directional"


def find_completed(reviewer: str) -> Path:
    return DIST / f"Formal_Round_C_Reviewer_{reviewer}" / f"reviewer_{reviewer}" / f"formal_round_C_reviewer_{reviewer}_completed.csv"


def build() -> dict[str, object]:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADJ_DIR.mkdir(parents=True, exist_ok=True)

    path_a = find_completed("A")
    path_b = find_completed("B")
    rows_a = read_csv(path_a)
    rows_b = read_csv(path_b)
    by_a = {r["round_c_id"]: r for r in rows_a}
    by_b = {r["round_c_id"]: r for r in rows_b}
    ids = sorted(set(by_a) | set(by_b))

    alignment_errors = []
    if len(by_a) != len(rows_a):
        alignment_errors.append("duplicate_round_c_id_in_A")
    if len(by_b) != len(rows_b):
        alignment_errors.append("duplicate_round_c_id_in_B")
    missing_a = sorted(set(by_b) - set(by_a))
    missing_b = sorted(set(by_a) - set(by_b))
    if missing_a:
        alignment_errors.append(f"missing_in_A:{len(missing_a)}")
    if missing_b:
        alignment_errors.append(f"missing_in_B:{len(missing_b)}")

    pairs = []
    exact_pairs = []
    direction_pairs = []
    confusion = Counter()
    by_conflict = defaultdict(list)
    by_stable = defaultdict(list)
    disagreements = []
    sys_errors = []

    for rid in ids:
        if rid not in by_a or rid not in by_b:
            continue
        a = by_a[rid]
        b = by_b[rid]
        la = a["reviewer_label"].strip()
        lb = b["reviewer_label"].strip()
        pairs.append((la, lb))
        exact_pairs.append((collapse_exact(la), collapse_exact(lb)))
        direction_pairs.append((collapse_direction(la), collapse_direction(lb)))
        confusion[(la, lb)] += 1
        by_conflict[a["conflict_type"]].append((la, lb))
        by_stable[a["stable_boundary_metric"]].append((la, lb))
        if a.get("systematic_boundary_error", "").strip() == "true" or b.get("systematic_boundary_error", "").strip() == "true":
            sys_errors.append(rid)
        if la != lb:
            disagreements.append((rid, a, b))

    metrics = {
        "row_count": len(pairs),
        "six_class_exact_agreement": sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else 0,
        "six_class_cohen_kappa": cohen_kappa(pairs, LABELS),
        "candidate_specific_binary_agreement": sum(1 for a, b in exact_pairs if a == b) / len(exact_pairs) if exact_pairs else 0,
        "candidate_specific_binary_kappa": cohen_kappa(exact_pairs, ["candidate_specific", "non_candidate_specific"]),
        "a_vs_b_core_direction_agreement": sum(1 for a, b in direction_pairs if a == b) / len(direction_pairs) if direction_pairs else 0,
        "a_vs_b_core_direction_kappa": cohen_kappa(direction_pairs, ["supports_candidate_A", "supports_candidate_B", "non_directional"]),
        "disagreement_count": len(disagreements),
        "systematic_boundary_error_row_count": len(sys_errors),
        "alignment_errors": alignment_errors,
    }

    conflict_rows = []
    for ctype, ps in sorted(by_conflict.items()):
        conflict_rows.append(
            {
                "conflict_type": ctype,
                "row_count": len(ps),
                "six_class_agreement": sum(1 for a, b in ps if a == b) / len(ps),
                "six_class_kappa": cohen_kappa(ps, LABELS),
                "disagreement_count": sum(1 for a, b in ps if a != b),
            }
        )

    stable_rows = []
    for stable, ps in sorted(by_stable.items()):
        stable_rows.append(
            {
                "stable_boundary_metric": stable,
                "row_count": len(ps),
                "six_class_agreement": sum(1 for a, b in ps if a == b) / len(ps),
                "six_class_kappa": cohen_kappa(ps, LABELS),
                "disagreement_count": sum(1 for a, b in ps if a != b),
            }
        )

    confusion_rows = [
        {"reviewer_A_label": a, "reviewer_B_label": b, "count": n}
        for (a, b), n in sorted(confusion.items())
    ]
    write_csv(OUT_DIR / "formal_round_C_confusion_matrix.csv", confusion_rows, ["reviewer_A_label", "reviewer_B_label", "count"])
    write_csv(OUT_DIR / "formal_round_C_conflict_type_agreement.csv", conflict_rows, ["conflict_type", "row_count", "six_class_agreement", "six_class_kappa", "disagreement_count"])
    write_csv(OUT_DIR / "formal_round_C_stable_metric_agreement.csv", stable_rows, ["stable_boundary_metric", "row_count", "six_class_agreement", "six_class_kappa", "disagreement_count"])

    queue_rows = []
    for idx, (rid, a, b) in enumerate(disagreements, 1):
        queue_rows.append(
            {
                "queue_id": f"FRCQ_{idx:03d}",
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
                "adjudicated_label": "",
                "adjudication_confidence": "",
                "adjudication_reason": "",
                "systematic_boundary_error_final": "",
            }
        )
    queue_fields = [
        "queue_id", "round_c_id", "conflict_type", "boundary_note", "text", "created_at", "media_present",
        "candidate_A_id", "candidate_A_level", "candidate_A_summary", "candidate_B_id", "candidate_B_level",
        "candidate_B_summary", "shared_parent_id", "diagnostic_only", "stable_boundary_metric",
        "reviewer_A_label", "reviewer_A_confidence", "reviewer_A_evidence_span", "reviewer_A_systematic_boundary_error", "reviewer_A_notes",
        "reviewer_B_label", "reviewer_B_confidence", "reviewer_B_evidence_span", "reviewer_B_systematic_boundary_error", "reviewer_B_notes",
        "adjudicated_label", "adjudication_confidence", "adjudication_reason", "systematic_boundary_error_final",
    ]
    queue_path = OUT_DIR / "formal_round_C_disagreement_queue.csv"
    write_csv(queue_path, queue_rows, queue_fields)

    protocol = f"""# Formal Round C Adjudication Protocol

You only need to adjudicate the listed disagreement rows. Do not review rows where Reviewer A and B already agreed.

Use exactly one final label:

```text
{chr(10).join(LABELS)}
```

Fill only:

```text
adjudicated_label
adjudication_confidence
adjudication_reason
systematic_boundary_error_final
```

Do not use hidden keys, expected diagnostic labels, external search, images/videos, links, AI tools, or either reviewer's identity.

Set `systematic_boundary_error_final=true` only if the candidate pair itself has a persistent structural boundary problem. A hard single post is not a systematic boundary error.
"""
    (ADJ_DIR / "formal_round_C_adjudication_protocol.md").write_text(protocol, encoding="utf-8")
    shutil.copy2(queue_path, ADJ_DIR / "formal_round_C_disagreement_queue.csv")
    shared_src = DIST / "Formal_Round_C_Reviewer_A" / "shared"
    shared_dst = ADJ_DIR / "shared"
    shutil.copytree(shared_src, shared_dst)

    zip_path = OUT_DIR / "formal_round_C_adjudication_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in ADJ_DIR.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(ADJ_DIR.parent))

    report = f"""# Formal Round C Agreement Report

Generated at: {datetime.now(timezone.utc).isoformat()}

## Completion

| Item | Value |
| --- | ---: |
| Rows compared | {metrics['row_count']} |
| Disagreements | {metrics['disagreement_count']} |
| Systematic boundary error rows flagged by A/B | {metrics['systematic_boundary_error_row_count']} |

## Agreement Metrics

| Metric | Value |
| --- | ---: |
| Six-class exact agreement | {metrics['six_class_exact_agreement']:.4f} |
| Six-class Cohen's kappa | {metrics['six_class_cohen_kappa']:.4f} |
| Candidate-specific vs non-specific agreement | {metrics['candidate_specific_binary_agreement']:.4f} |
| Candidate-specific vs non-specific kappa | {metrics['candidate_specific_binary_kappa']:.4f} |
| A-vs-B core direction agreement | {metrics['a_vs_b_core_direction_agreement']:.4f} |
| A-vs-B core direction kappa | {metrics['a_vs_b_core_direction_kappa']:.4f} |

## Pre-registered Gate Check

| Gate | Threshold | Observed | Pass |
| --- | ---: | ---: | --- |
| Six-class exact agreement | >= 0.80 | {metrics['six_class_exact_agreement']:.4f} | {str(metrics['six_class_exact_agreement'] >= 0.80).lower()} |
| Cohen's kappa | >= 0.60 | {metrics['six_class_cohen_kappa']:.4f} | {str(metrics['six_class_cohen_kappa'] >= 0.60).lower()} |
| A-vs-B core direction agreement | >= 0.85 | {metrics['a_vs_b_core_direction_agreement']:.4f} | {str(metrics['a_vs_b_core_direction_agreement'] >= 0.85).lower()} |
| Systematic boundary error rows | = 0 | {metrics['systematic_boundary_error_row_count']} | {str(metrics['systematic_boundary_error_row_count'] == 0).lower()} |

## Conflict-Type Agreement

| Conflict type | Rows | Agreement | Kappa | Disagreements |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{r['conflict_type']}` | {r['row_count']} | {float(r['six_class_agreement']):.4f} | {float(r['six_class_kappa']):.4f} | {r['disagreement_count']} |" for r in conflict_rows)}

## Next Step

Send `formal_round_C_adjudication_package.zip` to Adjudicator C. Do not send hidden key or diagnostic expected labels.
"""
    report_path = OUT_DIR / "formal_round_C_agreement_report.md"
    report_path.write_text(report, encoding="utf-8")

    manifest_paths = [
        path_a, path_b, report_path, queue_path,
        OUT_DIR / "formal_round_C_confusion_matrix.csv",
        OUT_DIR / "formal_round_C_conflict_type_agreement.csv",
        OUT_DIR / "formal_round_C_stable_metric_agreement.csv",
        zip_path,
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "agreement_analyzed_adjudication_pending" if disagreements else "agreement_complete_no_adjudication_needed",
        "metrics": metrics,
        "reviewer_A_completed": str(path_a),
        "reviewer_B_completed": str(path_b),
        "output_hashes": {str(p.relative_to(OUT_DIR) if OUT_DIR in p.parents else p): sha256_file(p) for p in manifest_paths if p.exists()},
        "withheld_from_adjudicator": [
            "private/formal_round_C_hidden_key.csv",
            "diagnostic expected labels",
            "reviewer identities",
            "Round B labels",
        ],
    }
    manifest_path = OUT_DIR / "formal_round_C_agreement_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "metrics": metrics,
        "report": str(report_path),
        "queue": str(queue_path),
        "adjudication_zip": str(zip_path),
    }


def main() -> None:
    result = build()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
