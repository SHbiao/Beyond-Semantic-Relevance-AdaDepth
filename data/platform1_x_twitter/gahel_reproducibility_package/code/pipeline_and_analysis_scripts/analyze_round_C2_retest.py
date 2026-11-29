from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\09_round_C2_IFT2_boundary_retest_package")
DIST = ROOT / "reviewer_distribution"
OUT = ROOT / "round_C2_evaluation"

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
MANUAL_FIELDS = {"reviewer_label", "review_confidence", "evidence_span", "systematic_boundary_error", "review_notes"}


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
    if not n:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else float("nan")
    return (po - pe) / (1 - pe)


def direction(label: str) -> str:
    if label in {"supports_candidate_A", "supports_candidate_B"}:
        return label
    return "non_directional"


def completed_path(reviewer: str) -> Path:
    return DIST / f"Formal_Round_C2_Reviewer_{reviewer}" / f"reviewer_{reviewer}" / f"formal_round_C2_reviewer_{reviewer}_completed.csv"


def baseline_path(reviewer: str) -> Path:
    return ROOT / f"reviewer_{reviewer}" / f"formal_round_C2_reviewer_{reviewer}.csv"


def validate(reviewer: str) -> dict[str, object]:
    path = completed_path(reviewer)
    base_path = baseline_path(reviewer)
    result: dict[str, object] = {
        "reviewer": reviewer,
        "path": str(path),
        "exists": path.exists(),
        "rows": 0,
        "filled": 0,
        "blank": 0,
        "illegal_labels": [],
        "illegal_confidence": [],
        "illegal_systematic_boundary_error": [],
        "non_manual_field_changes": [],
        "duplicate_ids": [],
        "label_distribution": {},
        "complete": False,
        "sha256": "",
    }
    if not path.exists():
        return result
    rows = read_csv(path)
    result["rows"] = len(rows)
    result["sha256"] = sha256_file(path)
    ids = [r["round_c2_id"] for r in rows]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    result["duplicate_ids"] = sorted(dup)
    label_counts = Counter()
    for r in rows:
        rid = r["round_c2_id"]
        label = r.get("reviewer_label", "").strip()
        conf = r.get("review_confidence", "").strip()
        sys = r.get("systematic_boundary_error", "").strip()
        if not label:
            result["blank"] += 1
        elif label not in LABELS:
            result["illegal_labels"].append(f"{rid}:{label}")
        else:
            label_counts[label] += 1
        if conf and conf not in CONFIDENCE:
            result["illegal_confidence"].append(f"{rid}:{conf}")
        if sys and sys not in SYS:
            result["illegal_systematic_boundary_error"].append(f"{rid}:{sys}")
    result["filled"] = sum(label_counts.values()) + len(result["illegal_labels"])
    result["label_distribution"] = dict(sorted(label_counts.items()))

    changes = []
    if base_path.exists():
        base = {r["round_c2_id"]: r for r in read_csv(base_path)}
        for r in rows:
            rid = r["round_c2_id"]
            b = base.get(rid)
            if not b:
                changes.append(f"{rid}:missing_in_baseline")
                continue
            for key, value in r.items():
                if key in MANUAL_FIELDS:
                    continue
                if b.get(key, "") != value:
                    changes.append(f"{rid}:{key}")
                    if len(changes) >= 50:
                        break
            if len(changes) >= 50:
                break
    else:
        changes.append("baseline_missing")
    result["non_manual_field_changes"] = changes
    result["complete"] = (
        result["rows"] == 18
        and result["filled"] == 18
        and result["blank"] == 0
        and not result["illegal_labels"]
        and not result["illegal_confidence"]
        and not result["illegal_systematic_boundary_error"]
        and not result["duplicate_ids"]
        and not changes
    )
    return result


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    va, vb = validate("A"), validate("B")
    rows_a = read_csv(completed_path("A")) if va["exists"] else []
    rows_b = read_csv(completed_path("B")) if vb["exists"] else []
    hidden = {r["round_c2_id"]: r for r in read_csv(ROOT / "private" / "formal_round_C2_hidden_key.csv")}
    by_a = {r["round_c2_id"]: r for r in rows_a}
    by_b = {r["round_c2_id"]: r for r in rows_b}
    ids = sorted(set(by_a) | set(by_b))
    align_errors = []
    if set(by_a) != set(by_b):
        align_errors.append(f"id_mismatch:A_only={len(set(by_a)-set(by_b))},B_only={len(set(by_b)-set(by_a))}")

    pairs = []
    direction_pairs = []
    category_pairs = defaultdict(list)
    category_expected = defaultdict(list)
    confusion = Counter()
    disagreements = []
    sys_rows = []
    full_rows = []
    for rid in ids:
        if rid not in by_a or rid not in by_b:
            continue
        a, b = by_a[rid], by_b[rid]
        la, lb = a["reviewer_label"].strip(), b["reviewer_label"].strip()
        cat = hidden.get(rid, {}).get("sample_category", "")
        expected = hidden.get(rid, {}).get("expected_label_from_heuristic", "")
        pairs.append((la, lb))
        direction_pairs.append((direction(la), direction(lb)))
        category_pairs[cat].append((la, lb))
        category_expected[cat].append((expected, la, lb))
        confusion[(la, lb)] += 1
        if la != lb:
            disagreements.append((rid, a, b, hidden.get(rid, {})))
        if a.get("systematic_boundary_error", "").strip() == "true" or b.get("systematic_boundary_error", "").strip() == "true":
            sys_rows.append(rid)
        full_rows.append({
            "round_c2_id": rid,
            "sample_category": cat,
            "expected_label_from_heuristic": expected,
            "reviewer_A_label": la,
            "reviewer_A_confidence": a.get("review_confidence", ""),
            "reviewer_A_evidence_span": a.get("evidence_span", ""),
            "reviewer_A_systematic_boundary_error": a.get("systematic_boundary_error", ""),
            "reviewer_A_notes": a.get("review_notes", ""),
            "reviewer_B_label": lb,
            "reviewer_B_confidence": b.get("review_confidence", ""),
            "reviewer_B_evidence_span": b.get("evidence_span", ""),
            "reviewer_B_systematic_boundary_error": b.get("systematic_boundary_error", ""),
            "reviewer_B_notes": b.get("review_notes", ""),
            "agreement": "true" if la == lb else "false",
        })

    six_agree = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else 0
    dir_agree = sum(1 for a, b in direction_pairs if a == b) / len(direction_pairs) if direction_pairs else 0
    ambiguous_pairs = category_pairs.get("ambiguous", [])
    ambiguous_agree = sum(1 for a, b in ambiguous_pairs if a == b) / len(ambiguous_pairs) if ambiguous_pairs else 0
    sys_count = len(sys_rows)
    kappa = cohen_kappa(pairs, LABELS)
    dir_kappa = cohen_kappa(direction_pairs, ["supports_candidate_A", "supports_candidate_B", "non_directional"])

    gate = {
        "six_class_agreement_pass": six_agree >= 0.80,
        "direction_agreement_pass": dir_agree >= 0.85,
        "ambiguous_stage_agreement_pass": ambiguous_agree >= 0.80,
        "systematic_boundary_error_pass": sys_count == 0,
    }
    overall_pass = all(gate.values()) and va["complete"] and vb["complete"] and not align_errors

    category_rows = []
    for cat, ps in sorted(category_pairs.items()):
        category_rows.append({
            "sample_category": cat,
            "row_count": len(ps),
            "agreement": sum(1 for a, b in ps if a == b) / len(ps) if ps else 0,
            "kappa": cohen_kappa(ps, LABELS) if len(ps) > 1 else "",
            "disagreement_count": sum(1 for a, b in ps if a != b),
            "reviewer_A_matches_heuristic": sum(1 for exp, la, lb in category_expected[cat] if exp == la),
            "reviewer_B_matches_heuristic": sum(1 for exp, la, lb in category_expected[cat] if exp == lb),
        })
    write_csv(OUT / "round_C2_category_agreement.csv", category_rows, ["sample_category", "row_count", "agreement", "kappa", "disagreement_count", "reviewer_A_matches_heuristic", "reviewer_B_matches_heuristic"])
    write_csv(OUT / "round_C2_confusion_matrix.csv", [{"reviewer_A_label": a, "reviewer_B_label": b, "count": n} for (a, b), n in sorted(confusion.items())], ["reviewer_A_label", "reviewer_B_label", "count"])
    write_csv(OUT / "round_C2_full_comparison.csv", full_rows, list(full_rows[0].keys()) if full_rows else [])

    queue_rows = []
    for i, (rid, a, b, h) in enumerate(disagreements, 1):
        queue_rows.append({
            "queue_id": f"C2Q_{i:03d}",
            "round_c2_id": rid,
            "sample_category": h.get("sample_category", ""),
            "text": a["text"],
            "candidate_A_id": a["candidate_A_id"],
            "candidate_A_summary": a["candidate_A_summary"],
            "candidate_B_id": a["candidate_B_id"],
            "candidate_B_summary": a["candidate_B_summary"],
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
            "adjudication_reason": "",
            "systematic_boundary_error_final": "",
        })
    queue_fields = list(queue_rows[0].keys()) if queue_rows else ["queue_id"]
    write_csv(OUT / "round_C2_disagreement_queue.csv", queue_rows, queue_fields)

    report = f"""# Round C2 IFT2 Boundary Retest Evaluation

Generated at: {datetime.now(timezone.utc).isoformat()}

## Completion

| Reviewer | Rows | Filled | Complete |
| --- | ---: | ---: | --- |
| A | {va['rows']} | {va['filled']} | {str(va['complete']).lower()} |
| B | {vb['rows']} | {vb['filled']} | {str(vb['complete']).lower()} |

Alignment errors:

```text
{chr(10).join(align_errors) if align_errors else "none"}
```

## Agreement Metrics

| Metric | Value |
| --- | ---: |
| Six-class agreement | {six_agree:.4f} |
| Six-class Cohen's kappa | {kappa:.4f} |
| A/B direction agreement | {dir_agree:.4f} |
| A/B direction kappa | {dir_kappa:.4f} |
| Ambiguous-stage agreement | {ambiguous_agree:.4f} |
| Disagreements | {len(disagreements)} |
| Systematic boundary error rows | {sys_count} |

## Pre-registered Local Gate

| Gate | Threshold | Observed | Pass |
| --- | ---: | ---: | --- |
| Six-class agreement | >= 0.80 | {six_agree:.4f} | {str(gate['six_class_agreement_pass']).lower()} |
| A/B direction agreement | >= 0.85 | {dir_agree:.4f} | {str(gate['direction_agreement_pass']).lower()} |
| Ambiguous-stage agreement | >= 0.80 | {ambiguous_agree:.4f} | {str(gate['ambiguous_stage_agreement_pass']).lower()} |
| Systematic boundary error | = 0 | {sys_count} | {str(gate['systematic_boundary_error_pass']).lower()} |

Overall local pass: `{str(overall_pass).lower()}`

## Category Agreement

| Category | Rows | Agreement | Disagreements |
| --- | ---: | ---: | ---: |
{chr(10).join(f"| `{r['sample_category']}` | {r['row_count']} | {float(r['agreement']):.4f} | {r['disagreement_count']} |" for r in category_rows)}

## Interpretation

{"The local IFT2 boundary clarification passed the pre-registered C2 gate. AE33_04A and AE33_04B can remain separate Atomic targets under the v3.1 boundary notes, pending ordinary Event Card freeze checks." if overall_pass else "The local IFT2 boundary clarification did not pass the pre-registered C2 gate. Review the disagreement queue before freezing Event Cards."}

Note: Ship-only non-reused evidence was naturally sparse (3 rows), so kappa is reported as diagnostic rather than the sole hard gate.
"""
    report_path = OUT / "round_C2_evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "round_C2_passed_boundary_unblocked" if overall_pass else "round_C2_failed_adjudication_or_revision_needed",
        "metrics": {
            "six_class_agreement": six_agree,
            "six_class_kappa": kappa,
            "direction_agreement": dir_agree,
            "direction_kappa": dir_kappa,
            "ambiguous_stage_agreement": ambiguous_agree,
            "disagreement_count": len(disagreements),
            "systematic_boundary_error_rows": sys_count,
        },
        "gate": gate,
        "overall_pass": overall_pass,
        "reviewer_A_validation": va,
        "reviewer_B_validation": vb,
        "output_hashes": {
            "round_C2_evaluation_report.md": sha256_file(report_path),
            "round_C2_category_agreement.csv": sha256_file(OUT / "round_C2_category_agreement.csv"),
            "round_C2_confusion_matrix.csv": sha256_file(OUT / "round_C2_confusion_matrix.csv"),
            "round_C2_full_comparison.csv": sha256_file(OUT / "round_C2_full_comparison.csv"),
            "round_C2_disagreement_queue.csv": sha256_file(OUT / "round_C2_disagreement_queue.csv"),
        },
    }
    (OUT / "round_C2_evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": manifest["status"],
        "overall_pass": overall_pass,
        "six_class_agreement": six_agree,
        "direction_agreement": dir_agree,
        "ambiguous_stage_agreement": ambiguous_agree,
        "disagreement_count": len(disagreements),
        "systematic_boundary_error_rows": sys_count,
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
