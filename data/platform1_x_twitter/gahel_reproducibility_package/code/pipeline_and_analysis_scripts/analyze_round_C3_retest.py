from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\11_round_C3_IFT2_ambiguous_fallback_retest_package")
DIST = ROOT / "reviewer_distribution"
OUT = ROOT / "round_C3_evaluation"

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


def completed_path(reviewer: str) -> Path:
    return DIST / f"Formal_Round_C3_Reviewer_{reviewer}" / f"reviewer_{reviewer}" / f"formal_round_C3_reviewer_{reviewer}_completed.csv"


def baseline_path(reviewer: str) -> Path:
    return ROOT / f"reviewer_{reviewer}" / f"formal_round_C3_reviewer_{reviewer}.csv"


def validate(reviewer: str) -> dict[str, object]:
    path = completed_path(reviewer)
    base = baseline_path(reviewer)
    res: dict[str, object] = {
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
        return res
    rows = read_csv(path)
    res["rows"] = len(rows)
    res["sha256"] = sha256_file(path)
    ids = [r["round_c3_id"] for r in rows]
    res["duplicate_ids"] = sorted([k for k, v in Counter(ids).items() if v > 1])
    counts = Counter()
    for r in rows:
        rid = r["round_c3_id"]
        label = r.get("reviewer_label", "").strip()
        conf = r.get("review_confidence", "").strip()
        sys = r.get("systematic_boundary_error", "").strip()
        if not label:
            res["blank"] += 1
        elif label not in LABELS:
            res["illegal_labels"].append(f"{rid}:{label}")
        else:
            counts[label] += 1
        if conf and conf not in CONFIDENCE:
            res["illegal_confidence"].append(f"{rid}:{conf}")
        if sys and sys not in SYS:
            res["illegal_systematic_boundary_error"].append(f"{rid}:{sys}")
    res["filled"] = sum(counts.values()) + len(res["illegal_labels"])
    res["label_distribution"] = dict(sorted(counts.items()))

    changes = []
    if base.exists():
        base_by = {r["round_c3_id"]: r for r in read_csv(base)}
        for r in rows:
            rid = r["round_c3_id"]
            b = base_by.get(rid)
            if not b:
                changes.append(f"{rid}:missing_in_baseline")
                continue
            for k, v in r.items():
                if k in MANUAL_FIELDS:
                    continue
                if b.get(k, "") != v:
                    changes.append(f"{rid}:{k}")
                    if len(changes) >= 50:
                        break
            if len(changes) >= 50:
                break
    else:
        changes.append("baseline_missing")
    res["non_manual_field_changes"] = changes
    res["complete"] = (
        res["rows"] == 10
        and res["filled"] == 10
        and res["blank"] == 0
        and not res["illegal_labels"]
        and not res["illegal_confidence"]
        and not res["illegal_systematic_boundary_error"]
        and not res["duplicate_ids"]
        and not changes
    )
    return res


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    va, vb = validate("A"), validate("B")
    rows_a = read_csv(completed_path("A")) if va["exists"] else []
    rows_b = read_csv(completed_path("B")) if vb["exists"] else []
    hidden = {r["round_c3_id"]: r for r in read_csv(ROOT / "private" / "formal_round_C3_hidden_key.csv")}
    by_a = {r["round_c3_id"]: r for r in rows_a}
    by_b = {r["round_c3_id"]: r for r in rows_b}
    align_errors = []
    if set(by_a) != set(by_b):
        align_errors.append(f"id_mismatch:A_only={len(set(by_a)-set(by_b))},B_only={len(set(by_b)-set(by_a))}")

    pairs = []
    full = []
    disagreements = []
    sys_rows = []
    confusion = Counter()
    category = defaultdict(list)
    expected_label = "supports_shared_parent_only"
    for rid in sorted(set(by_a) & set(by_b)):
        a, b = by_a[rid], by_b[rid]
        la, lb = a["reviewer_label"].strip(), b["reviewer_label"].strip()
        cat = hidden.get(rid, {}).get("sample_category", "")
        pairs.append((la, lb))
        confusion[(la, lb)] += 1
        category[cat].append((la, lb))
        if la != lb:
            disagreements.append((rid, a, b))
        if a.get("systematic_boundary_error", "").strip() == "true" or b.get("systematic_boundary_error", "").strip() == "true":
            sys_rows.append(rid)
        full.append({
            "round_c3_id": rid,
            "sample_category": cat,
            "expected_label_after_v3_2": hidden.get(rid, {}).get("expected_label_after_v3_2", ""),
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
            "A_matches_v3_2_expected": "true" if la == expected_label else "false",
            "B_matches_v3_2_expected": "true" if lb == expected_label else "false",
        })
    n = len(pairs)
    agreement = sum(1 for a, b in pairs if a == b) / n if n else 0
    kappa = cohen_kappa(pairs, LABELS)
    sys_count = len(sys_rows)
    a_expected = sum(1 for r in full if r["A_matches_v3_2_expected"] == "true") / n if n else 0
    b_expected = sum(1 for r in full if r["B_matches_v3_2_expected"] == "true") / n if n else 0
    both_expected = sum(1 for r in full if r["A_matches_v3_2_expected"] == "true" and r["B_matches_v3_2_expected"] == "true") / n if n else 0

    pass_gate = agreement >= 0.80 and sys_count == 0 and va["complete"] and vb["complete"] and not align_errors

    write_csv(OUT / "round_C3_full_comparison.csv", full, list(full[0].keys()) if full else [])
    write_csv(
        OUT / "round_C3_confusion_matrix.csv",
        [{"reviewer_A_label": a, "reviewer_B_label": b, "count": c} for (a, b), c in sorted(confusion.items())],
        ["reviewer_A_label", "reviewer_B_label", "count"],
    )
    cat_rows = []
    for cat, ps in sorted(category.items()):
        cat_rows.append({
            "sample_category": cat,
            "row_count": len(ps),
            "agreement": sum(1 for a, b in ps if a == b) / len(ps) if ps else 0,
            "disagreement_count": sum(1 for a, b in ps if a != b),
        })
    write_csv(OUT / "round_C3_category_agreement.csv", cat_rows, ["sample_category", "row_count", "agreement", "disagreement_count"])
    queue_rows = []
    for i, (rid, a, b) in enumerate(disagreements, 1):
        queue_rows.append({
            "queue_id": f"C3Q_{i:03d}",
            "round_c3_id": rid,
            "sample_category": hidden.get(rid, {}).get("sample_category", ""),
            "text": a["text"],
            "candidate_A_id": a["candidate_A_id"],
            "candidate_B_id": a["candidate_B_id"],
            "reviewer_A_label": a["reviewer_label"],
            "reviewer_A_evidence_span": a["evidence_span"],
            "reviewer_A_systematic_boundary_error": a["systematic_boundary_error"],
            "reviewer_B_label": b["reviewer_label"],
            "reviewer_B_evidence_span": b["evidence_span"],
            "reviewer_B_systematic_boundary_error": b["systematic_boundary_error"],
            "adjudicated_label": "",
            "adjudication_reason": "",
            "systematic_boundary_error_final": "",
        })
    write_csv(
        OUT / "round_C3_disagreement_queue.csv",
        queue_rows,
        list(queue_rows[0].keys()) if queue_rows else ["queue_id", "round_c3_id"],
    )

    report = f"""# Round C3 IFT2 Ambiguous Fallback Retest Evaluation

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

## Metrics

| Metric | Value |
| --- | ---: |
| Generic fallback agreement | {agreement:.4f} |
| Cohen's kappa | {kappa:.4f} |
| Disagreements | {len(disagreements)} |
| Systematic boundary error rows | {sys_count} |
| Reviewer A matches v3.2 expected fallback | {a_expected:.4f} |
| Reviewer B matches v3.2 expected fallback | {b_expected:.4f} |
| Both reviewers match v3.2 expected fallback | {both_expected:.4f} |

## Gate

| Gate | Threshold | Observed | Pass |
| --- | ---: | ---: | --- |
| Generic fallback agreement | >= 0.80 | {agreement:.4f} | {str(agreement >= 0.80).lower()} |
| Systematic boundary error | = 0 | {sys_count} | {str(sys_count == 0).lower()} |

Overall C3 pass: `{str(pass_gate).lower()}`

## Interpretation

{"C3 passed. The v3.2 generic fallback rule is stable enough to unblock Event Card freeze candidate review." if pass_gate else "C3 did not pass. Review the disagreement queue before Event Card freeze."}
"""
    report_path = OUT / "round_C3_evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "round_C3_passed_event_card_freeze_candidate" if pass_gate else "round_C3_failed_review_required",
        "metrics": {
            "agreement": agreement,
            "kappa": kappa,
            "disagreement_count": len(disagreements),
            "systematic_boundary_error_rows": sys_count,
            "reviewer_A_expected_match": a_expected,
            "reviewer_B_expected_match": b_expected,
            "both_expected_match": both_expected,
        },
        "overall_pass": pass_gate,
        "reviewer_A_validation": va,
        "reviewer_B_validation": vb,
        "output_hashes": {
            "round_C3_evaluation_report.md": sha256_file(report_path),
            "round_C3_full_comparison.csv": sha256_file(OUT / "round_C3_full_comparison.csv"),
            "round_C3_confusion_matrix.csv": sha256_file(OUT / "round_C3_confusion_matrix.csv"),
            "round_C3_category_agreement.csv": sha256_file(OUT / "round_C3_category_agreement.csv"),
            "round_C3_disagreement_queue.csv": sha256_file(OUT / "round_C3_disagreement_queue.csv"),
        },
    }
    (OUT / "round_C3_evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": manifest["status"],
        "overall_pass": pass_gate,
        "agreement": agreement,
        "kappa": kappa,
        "disagreement_count": len(disagreements),
        "systematic_boundary_error_rows": sys_count,
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
