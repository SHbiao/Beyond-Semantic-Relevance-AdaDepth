from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
ANN = BASE / "28_expansion_clean_gold_annotation_v1_0"
CHK = ANN / "checkpoint_500_analysis" / "corrected_checkpoint_v1_0"
GOLD_DIR = ANN / "29_expansion_clean_gold_v1_0"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"
BLIND_DIR = BASE / "27_blind_predictions_v1_0"

PRIMARY = CHK / "primary_reviewer_650_checkpoint_corrected.csv"
SECONDARY = CHK / "secondary_reviewer_200_checkpoint_corrected.csv"
ADJ = GOLD_DIR / "expert_adjudication_150_completed.csv"
ORDER_MAP = ANN / "private" / "reviewer_order_map.csv"
DUAL_MAP = ANN / "dual_subset" / "dual_annotation_subset_200_private_map.csv"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def registry() -> dict:
    story = pd.read_csv(EVENT_DIR / "storylines_v3_2_frozen.csv")
    episodes = pd.read_csv(EVENT_DIR / "episodes_v3_2_frozen.csv")
    atomics = pd.read_csv(EVENT_DIR / "atomic_events_v3_2_frozen.csv")
    atomics = atomics[atomics["retained_as_target"].astype(str).str.lower() == "true"].copy()
    return {
        "storylines": set(story["storyline_id"].astype(str)),
        "episodes": dict(zip(episodes["episode_id"].astype(str), episodes["storyline_id"].astype(str))),
        "atomics": dict(zip(atomics["atomic_event_id"].astype(str), atomics["episode_id"].astype(str))),
    }


def validate_gold_row(row: dict, reg: dict) -> list[str]:
    errs = []
    elig = row["gold_eligibility"]
    label = row["gold_label"]
    sid = row["gold_storyline_id"]
    eid = row["gold_episode_id"]
    aid = row["gold_atomic_id"]
    if elig == "exclude":
        if label or sid or eid or aid:
            errs.append("excluded row has label/path")
        if not row["exclusion_reason"]:
            errs.append("excluded row missing reason")
        return errs
    if elig != "include":
        errs.append("invalid eligibility")
    if label == "atomic_exact":
        if sid not in reg["storylines"] or eid not in reg["episodes"] or aid not in reg["atomics"]:
            errs.append("unknown event id")
        elif reg["episodes"].get(eid) != sid or reg["atomics"].get(aid) != eid:
            errs.append("atomic path inconsistent")
    elif label == "episode_only":
        if sid not in reg["storylines"] or eid not in reg["episodes"] or aid:
            errs.append("episode path invalid")
        elif reg["episodes"].get(eid) != sid:
            errs.append("episode path inconsistent")
    elif label == "storyline_only":
        if sid not in reg["storylines"] or eid or aid:
            errs.append("storyline path invalid")
    elif label == "none":
        if sid or eid or aid:
            errs.append("none path not empty")
    else:
        errs.append("invalid label")
    return errs


def decision_from_row(row: pd.Series, suffix: str = "") -> dict:
    return {
        "gold_eligibility": clean(row.get(f"gold_eligibility{suffix}")),
        "exclusion_reason": clean(row.get(f"exclusion_reason{suffix}")),
        "gold_label": clean(row.get(f"reviewer_label{suffix}")),
        "gold_storyline_id": clean(row.get(f"selected_storyline_ids{suffix}")),
        "gold_episode_id": clean(row.get(f"selected_episode_ids{suffix}")),
        "gold_atomic_id": clean(row.get(f"selected_atomic_ids{suffix}")),
        "evidence_span": clean(row.get(f"evidence_span{suffix}")),
        "review_confidence": clean(row.get(f"review_confidence{suffix}")),
        "primary_reason_code": clean(row.get(f"primary_reason_code{suffix}")),
        "systematic_rule_defect": clean(row.get(f"systematic_rule_defect{suffix}")).lower(),
        "review_notes": clean(row.get(f"review_notes{suffix}")),
    }


def same_decision(a: dict, b: dict) -> bool:
    keys = ["gold_eligibility", "exclusion_reason", "gold_label", "gold_storyline_id", "gold_episode_id", "gold_atomic_id"]
    return all(a.get(k, "") == b.get(k, "") for k in keys)


def main() -> None:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    reg = registry()
    primary = pd.read_csv(PRIMARY)
    secondary = pd.read_csv(SECONDARY)
    order = pd.read_csv(ORDER_MAP)
    dual_map = pd.read_csv(DUAL_MAP)
    adj = pd.read_csv(ADJ)

    primary = primary.merge(order, left_on="clean_gold_id", right_on="public_clean_gold_id", how="left")
    first500 = primary[primary["primary_review_order"] <= 500].copy()
    secondary = secondary.merge(dual_map[["public_clean_gold_id", "clean_gold_candidate_id", "secondary_review_order"]], left_on="clean_gold_id", right_on="public_clean_gold_id", how="left")
    secondary_by_cid = {r["clean_gold_candidate_id"]: r for _, r in secondary.iterrows()}
    dual_ids = set(dual_map["clean_gold_candidate_id"].astype(str))
    adj_by_cid = {r["clean_gold_candidate_id"]: r for _, r in adj.iterrows()}

    all_rows = []
    for _, row in first500.sort_values("primary_review_order").iterrows():
        cid = row["clean_gold_candidate_id"]
        base = {
            "clean_gold_candidate_id": cid,
            "public_clean_gold_id": row["clean_gold_id"],
            "tweet_id": row["tweet_id"],
            "primary_review_order": int(row["primary_review_order"]),
            "text": row["text"],
            "created_at": row["created_at"],
            "media_present": row["media_present"],
            "pool_storyline_id": row["pool_storyline_id"],
            "is_hard_pool_source": row["is_hard_pool_source"],
            "annotation_provenance": "",
            "gold_source_detail": "",
            "gold_eligibility": "",
            "exclusion_reason": "",
            "gold_label": "",
            "gold_storyline_id": "",
            "gold_episode_id": "",
            "gold_atomic_id": "",
            "evidence_span": "",
            "review_confidence": "",
            "primary_reason_code": "",
            "expert_reason": "",
            "systematic_rule_defect": "",
        }
        if cid in adj_by_cid:
            a = adj_by_cid[cid]
            base.update(
                {
                    "annotation_provenance": "expert_adjudicated",
                    "gold_source_detail": clean(a["expert_action"]),
                    "gold_eligibility": clean(a["adjudicated_gold_eligibility"]),
                    "exclusion_reason": clean(a["adjudicated_exclusion_reason"]),
                    "gold_label": clean(a["adjudicated_label"]),
                    "gold_storyline_id": clean(a["adjudicated_storyline_ids"]),
                    "gold_episode_id": clean(a["adjudicated_episode_ids"]),
                    "gold_atomic_id": clean(a["adjudicated_atomic_ids"]),
                    "evidence_span": clean(a.get("A_evidence_span")) or clean(a.get("B_evidence_span")),
                    "review_confidence": "expert",
                    "primary_reason_code": "expert_adjudication",
                    "expert_reason": clean(a["adjudication_reason"]),
                    "systematic_rule_defect": clean(a["systematic_rule_defect_final"]).lower(),
                }
            )
        elif str(cid) in dual_ids and cid in secondary_by_cid:
            a_dec = decision_from_row(row)
            b_dec = decision_from_row(secondary_by_cid[cid])
            if same_decision(a_dec, b_dec):
                base.update(a_dec)
                base["annotation_provenance"] = "dual_consensus"
                base["gold_source_detail"] = "primary_secondary_exact_consensus"
                base["systematic_rule_defect"] = "false" if clean(base["systematic_rule_defect"]) in {"", "nan"} else base["systematic_rule_defect"]
            else:
                raise RuntimeError(f"Dual disagreement not adjudicated: {cid}")
        else:
            p_dec = decision_from_row(row)
            base.update(p_dec)
            base["annotation_provenance"] = "single_reviewed"
            base["gold_source_detail"] = "primary_only_first500"
            base["systematic_rule_defect"] = "false" if clean(base["systematic_rule_defect"]) in {"", "nan"} else base["systematic_rule_defect"]

        if base["gold_eligibility"] == "exclude":
            base["annotation_provenance"] = "excluded"
        all_rows.append(base)

    columns = [
        "clean_gold_candidate_id",
        "public_clean_gold_id",
        "tweet_id",
        "primary_review_order",
        "text",
        "created_at",
        "media_present",
        "pool_storyline_id",
        "is_hard_pool_source",
        "annotation_provenance",
        "gold_source_detail",
        "gold_eligibility",
        "exclusion_reason",
        "gold_label",
        "gold_storyline_id",
        "gold_episode_id",
        "gold_atomic_id",
        "evidence_span",
        "review_confidence",
        "primary_reason_code",
        "expert_reason",
        "systematic_rule_defect",
    ]
    errors = []
    for row in all_rows:
        for err in validate_gold_row(row, reg):
            errors.append({"clean_gold_candidate_id": row["clean_gold_candidate_id"], "public_clean_gold_id": row["public_clean_gold_id"], "error": err})
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_all_reviewed_500.csv", all_rows, columns)
    included = [r for r in all_rows if r["gold_eligibility"] == "include"]
    excluded = [r for r in all_rows if r["gold_eligibility"] == "exclude"]
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0.csv", included, columns)
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_exclusion_log.csv", excluded, columns)
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_validation_errors.csv", errors, ["clean_gold_candidate_id", "public_clean_gold_id", "error"])

    provenance_rows = [{"annotation_provenance": k, "count": v} for k, v in Counter(r["annotation_provenance"] for r in all_rows).items()]
    label_rows = [{"gold_label": k, "count": v} for k, v in Counter(r["gold_label"] for r in included).items()]
    source_rows = []
    for (pool, label), n in Counter((r["pool_storyline_id"], r["gold_label"]) for r in included).items():
        source_rows.append({"pool_storyline_id": pool, "gold_label": label, "count": n})
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_provenance_counts.csv", provenance_rows, ["annotation_provenance", "count"])
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_label_counts.csv", label_rows, ["gold_label", "count"])
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_pool_label_counts.csv", source_rows, ["pool_storyline_id", "gold_label", "count"])

    audited_ids = set(dual_ids)
    audited = [r for r in included if str(r["clean_gold_candidate_id"]) in audited_ids]
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_audited_subset.csv", audited, columns)

    summary = {
        "version": "expansion_clean_gold_v1.0",
        "status": "frozen",
        "frozen_at": now_iso(),
        "input_reviewed_records": len(all_rows),
        "included_clean_gold_records": len(included),
        "excluded_records": len(excluded),
        "audited_subset_included_records": len(audited),
        "validation_errors": len(errors),
        "label_counts": Counter(r["gold_label"] for r in included),
        "provenance_counts": Counter(r["annotation_provenance"] for r in all_rows),
        "event_card_version": "event_card_v3.2",
        "annotation_protocol_version": "v1.1_core_clean_gold_operating_view",
        "blind_prediction_snapshot": str(BLIND_DIR / "private" / "blind_predictions_manifest.json").replace("\\", "/"),
        "policy": "No rows 501-650 used; no protocol/Event Card changes after adjudication.",
    }
    serializable = json.loads(json.dumps(summary, default=lambda x: dict(x), ensure_ascii=False))
    (GOLD_DIR / "expansion_clean_gold_v1_0_summary.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Expansion Clean Gold v1.0 Freeze Report

## Status

`frozen`

## Counts

- Reviewed first-500 records: {len(all_rows)}
- Included Clean Gold: {len(included)}
- Excluded: {len(excluded)}
- Audited subset included: {len(audited)}
- Validation errors: {len(errors)}

## Label Counts

""" + "\n".join(f"- `{r['gold_label']}`: {r['count']}" for r in label_rows) + """

## Provenance Counts

""" + "\n".join(f"- `{r['annotation_provenance']}`: {r['count']}" for r in provenance_rows) + """

## Policy

Rows 501-650 were not annotated or used. The final set is built from primary rows 1-500, the fixed 200-row dual subset, and one expert adjudication pass over the 150 dual disagreements.

No model predictions were used during annotation, correction, adjudication, or Gold freeze.
"""
    (GOLD_DIR / "expansion_clean_gold_v1_0_freeze_report.md").write_text(report, encoding="utf-8")

    hash_rows = []
    for p in sorted(GOLD_DIR.rglob("*")):
        if p.is_file() and p.name not in {"expansion_clean_gold_v1_0_file_hashes.csv", "expansion_clean_gold_v1_0_manifest.json"}:
            hash_rows.append({"relative_path": str(p.relative_to(GOLD_DIR)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_csv(GOLD_DIR / "expansion_clean_gold_v1_0_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    manifest = {
        "version": "expansion_clean_gold_v1.0",
        "status": "frozen",
        "frozen_at": now_iso(),
        "included_clean_gold_records": len(included),
        "excluded_records": len(excluded),
        "audited_subset_included_records": len(audited),
        "validation_errors": len(errors),
        "file_hashes": "expansion_clean_gold_v1_0_file_hashes.csv",
        "file_hashes_sha256": sha256_file(GOLD_DIR / "expansion_clean_gold_v1_0_file_hashes.csv"),
    }
    (GOLD_DIR / "expansion_clean_gold_v1_0_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
