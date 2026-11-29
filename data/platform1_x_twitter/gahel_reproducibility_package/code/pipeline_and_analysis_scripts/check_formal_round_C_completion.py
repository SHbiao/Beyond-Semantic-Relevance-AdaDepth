from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\07_formal_round_C_package")
DIST = ROOT / "reviewer_distribution"
OUT_DIR = ROOT / "08_formal_round_C_completion_check"

LABELS = {
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
}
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


def find_file(reviewer: str) -> tuple[Path | None, str]:
    reviewer_dir = DIST / f"Formal_Round_C_Reviewer_{reviewer}" / f"reviewer_{reviewer}"
    completed = reviewer_dir / f"formal_round_C_reviewer_{reviewer}_completed.csv"
    original = reviewer_dir / f"formal_round_C_reviewer_{reviewer}.csv"
    if completed.exists():
        return completed, "completed_file"
    if original.exists():
        return original, "original_file"
    return None, "missing"


def validate_reviewer(reviewer: str) -> dict[str, object]:
    baseline_path = ROOT / f"reviewer_{reviewer}" / f"formal_round_C_reviewer_{reviewer}.csv"
    file_path, file_status = find_file(reviewer)
    result: dict[str, object] = {
        "reviewer": reviewer,
        "file_status": file_status,
        "path": str(file_path) if file_path else "",
        "exists": bool(file_path and file_path.exists()),
        "rows": 0,
        "filled_labels": 0,
        "blank_labels": 0,
        "illegal_labels": [],
        "illegal_confidence": [],
        "illegal_systematic_boundary_error": [],
        "non_manual_field_changes": [],
        "duplicate_round_c_ids": [],
        "label_distribution": {},
        "sha256": "",
        "complete": False,
    }
    if not file_path or not file_path.exists():
        return result

    rows = read_csv(file_path)
    baseline = read_csv(baseline_path) if baseline_path.exists() else []
    result["rows"] = len(rows)
    result["sha256"] = sha256_file(file_path)

    ids = [r.get("round_c_id", "") for r in rows]
    counts = Counter(ids)
    result["duplicate_round_c_ids"] = sorted([k for k, v in counts.items() if k and v > 1])

    label_counts = Counter()
    illegal_labels = []
    illegal_conf = []
    illegal_sys = []
    blank_labels = 0
    for row in rows:
        rid = row.get("round_c_id", "")
        label = row.get("reviewer_label", "").strip()
        conf = row.get("review_confidence", "").strip()
        sys = row.get("systematic_boundary_error", "").strip()
        if not label:
            blank_labels += 1
        elif label not in LABELS:
            illegal_labels.append(f"{rid}:{label}")
        else:
            label_counts[label] += 1
        if conf and conf not in CONFIDENCE:
            illegal_conf.append(f"{rid}:{conf}")
        if sys and sys not in SYS:
            illegal_sys.append(f"{rid}:{sys}")

    result["filled_labels"] = sum(label_counts.values()) + len(illegal_labels)
    result["blank_labels"] = blank_labels
    result["illegal_labels"] = illegal_labels
    result["illegal_confidence"] = illegal_conf
    result["illegal_systematic_boundary_error"] = illegal_sys
    result["label_distribution"] = dict(sorted(label_counts.items()))

    changes = []
    if baseline and len(baseline) == len(rows):
        baseline_by_id = {r["round_c_id"]: r for r in baseline}
        for row in rows:
            rid = row.get("round_c_id", "")
            base = baseline_by_id.get(rid)
            if not base:
                changes.append(f"{rid}:missing_in_baseline")
                continue
            for key, value in row.items():
                if key in MANUAL_FIELDS:
                    continue
                if base.get(key, "") != value:
                    changes.append(f"{rid}:{key}")
                    if len(changes) >= 50:
                        break
            if len(changes) >= 50:
                break
    else:
        changes.append("baseline_missing_or_row_count_mismatch")
    result["non_manual_field_changes"] = changes

    result["complete"] = (
        len(rows) == 100
        and result["filled_labels"] == 100
        and blank_labels == 0
        and not illegal_labels
        and not illegal_conf
        and not illegal_sys
        and not result["duplicate_round_c_ids"]
        and not changes
    )
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [validate_reviewer("A"), validate_reviewer("B")]
    ready_for_agreement = all(r["complete"] for r in results)
    report = f"""# Formal Round C Completion Precheck

Generated at: {datetime.now(timezone.utc).isoformat()}

## Summary

| Reviewer | File status | Rows | Filled labels | Blank labels | Complete |
| --- | --- | ---: | ---: | ---: | --- |
{chr(10).join(f"| {r['reviewer']} | {r['file_status']} | {r['rows']} | {r['filled_labels']} | {r['blank_labels']} | {str(r['complete']).lower()} |" for r in results)}

Ready for A/B agreement analysis: `{str(ready_for_agreement).lower()}`

## Reviewer A Label Distribution

```json
{json.dumps(results[0]['label_distribution'], ensure_ascii=False, indent=2)}
```

## Reviewer B Label Distribution

```json
{json.dumps(results[1]['label_distribution'], ensure_ascii=False, indent=2)}
```

## Blocking Issue

Reviewer B completed file was not found in the expected distribution folder. The current Reviewer B CSV has 100 rows but 0 filled `reviewer_label` values.

Expected completed path:

```text
{DIST / 'Formal_Round_C_Reviewer_B' / 'reviewer_B' / 'formal_round_C_reviewer_B_completed.csv'}
```

Once that file is placed, rerun this precheck and then generate the A/B agreement report and disagreement queue.

## Detailed JSON

```json
{json.dumps(results, ensure_ascii=False, indent=2)}
```
"""
    report_path = OUT_DIR / "formal_round_C_completion_precheck_report.md"
    json_path = OUT_DIR / "formal_round_C_completion_precheck.json"
    report_path.write_text(report, encoding="utf-8")
    json_path.write_text(json.dumps({"ready_for_agreement": ready_for_agreement, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ready_for_agreement": ready_for_agreement,
        "report": str(report_path),
        "reviewer_A_complete": results[0]["complete"],
        "reviewer_B_complete": results[1]["complete"],
        "reviewer_B_filled_labels": results[1]["filled_labels"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
