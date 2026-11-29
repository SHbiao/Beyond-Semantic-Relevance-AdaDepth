from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
ANN = BASE / "28_expansion_clean_gold_annotation_v1_0"
CHK = ANN / "checkpoint_500_analysis"
PRIMARY = ANN / "reviewer_distribution" / "Primary_Reviewer" / "primary_reviewer" / "primary_reviewer_650_completed.csv"
SECONDARY = ANN / "reviewer_distribution" / "Secondary_Reviewer" / "secondary_reviewer" / "secondary_reviewer_200_completed.csv"
ERRORS = CHK / "checkpoint_validation_errors.csv"


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def queue_rows(df: pd.DataFrame, bad: pd.DataFrame, reviewer: str) -> list[dict]:
    grouped = bad.groupby("clean_gold_id")["error"].apply(lambda x: " | ".join(x)).to_dict()
    rows = []
    for _, r in df[df["clean_gold_id"].isin(grouped)].iterrows():
        rows.append(
            {
                "clean_gold_id": r["clean_gold_id"],
                "text": r["text"],
                "created_at": r["created_at"],
                "media_present": r["media_present"],
                "current_gold_eligibility": clean(r.get("gold_eligibility")),
                "current_exclusion_reason": clean(r.get("exclusion_reason")),
                "current_reviewer_label": clean(r.get("reviewer_label")),
                "current_storyline_ids": clean(r.get("selected_storyline_ids")),
                "current_episode_ids": clean(r.get("selected_episode_ids")),
                "current_atomic_ids": clean(r.get("selected_atomic_ids")),
                "validation_error": grouped[r["clean_gold_id"]],
                "correction_instruction": "Revise this row using only the shared Expansion Event Card v3.2 annotator view. Do not use Pilot/Sports IDs or demoted draft Atomic IDs. If no Expansion registry event is supported, use include + none; use exclude only when reliable Gold cannot be formed.",
                "corrected_gold_eligibility": "",
                "corrected_exclusion_reason": "",
                "corrected_reviewer_label": "",
                "corrected_storyline_ids": "",
                "corrected_episode_ids": "",
                "corrected_atomic_ids": "",
                "corrected_evidence_span": "",
                "corrected_review_confidence": "",
                "corrected_primary_reason_code": "",
                "corrected_systematic_rule_defect": "",
                "correction_notes": "",
                "reviewer": reviewer,
            }
        )
    return rows


def main() -> None:
    errors = pd.read_csv(ERRORS)
    primary = pd.read_csv(PRIMARY)
    secondary = pd.read_csv(SECONDARY)

    id_errors = errors[~errors["error"].str.contains("systematic_rule_defect", na=False)].copy()
    primary_bad = id_errors[id_errors["source"] == "primary_first500"].copy()
    secondary_bad = id_errors[id_errors["source"] == "secondary_200"].copy()

    cols = [
        "clean_gold_id",
        "text",
        "created_at",
        "media_present",
        "current_gold_eligibility",
        "current_exclusion_reason",
        "current_reviewer_label",
        "current_storyline_ids",
        "current_episode_ids",
        "current_atomic_ids",
        "validation_error",
        "correction_instruction",
        "corrected_gold_eligibility",
        "corrected_exclusion_reason",
        "corrected_reviewer_label",
        "corrected_storyline_ids",
        "corrected_episode_ids",
        "corrected_atomic_ids",
        "corrected_evidence_span",
        "corrected_review_confidence",
        "corrected_primary_reason_code",
        "corrected_systematic_rule_defect",
        "correction_notes",
        "reviewer",
    ]
    primary_rows = queue_rows(primary, primary_bad, "primary")
    secondary_rows = queue_rows(secondary, secondary_bad, "secondary")
    write_csv(CHK / "primary_first500_id_correction_queue.csv", primary_rows, cols)
    write_csv(CHK / "secondary_200_id_correction_queue.csv", secondary_rows, cols)

    missing_sys = secondary[secondary["systematic_rule_defect"].isna() | (secondary["systematic_rule_defect"].astype(str).str.strip() == "")].copy()
    sys_rows = [
        {
            "clean_gold_id": r["clean_gold_id"],
            "current_systematic_rule_defect": clean(r.get("systematic_rule_defect")),
            "instruction": "Fill systematic_rule_defect as true or false for every row. Use false unless the protocol/Event Card structure itself fails for a repeated case type.",
            "corrected_systematic_rule_defect": "",
        }
        for _, r in missing_sys.iterrows()
    ]
    write_csv(CHK / "secondary_200_systematic_rule_defect_missing.csv", sys_rows, ["clean_gold_id", "current_systematic_rule_defect", "instruction", "corrected_systematic_rule_defect"])

    notice = f"""# Checkpoint 500 Decision Notice

## Primary Stop Point

Primary first-500 constructive coverage is sufficient to stop at row 500:

- Included Clean Gold: 496 / 500
- Excluded: 4 / 500
- Linkable: 465
- NONE: 31
- All Expansion source groups and HARD_POOL have included coverage.

The primary reviewer does **not** need to annotate rows 501-650 at this point.

## Required Corrections Before Gold Consolidation

Stopping at 500 does not mean the current labels are ready for Gold consolidation.

Two correction queues must be resolved:

- `primary_first500_id_correction_queue.csv`: {len(primary_rows)} rows with invalid or parent-inconsistent Event IDs.
- `secondary_200_id_correction_queue.csv`: {len(secondary_rows)} rows with invalid Event IDs.

Secondary also left `systematic_rule_defect` blank for all 200 rows:

- `secondary_200_systematic_rule_defect_missing.csv`: {len(sys_rows)} rows.

Corrections must use only the shared Expansion Event Card v3.2 annotator view. Pilot/Sports IDs and demoted draft Atomic IDs are not valid in this Expansion Clean Gold round.

## Important Rule

If a post is stable but only supports a Pilot/Sports event or another event outside the Expansion frozen registry, it should be `include + none`, not `exclude`.
"""
    (CHK / "checkpoint_500_decision_notice.md").write_text(notice, encoding="utf-8")
    print(notice)


if __name__ == "__main__":
    main()
