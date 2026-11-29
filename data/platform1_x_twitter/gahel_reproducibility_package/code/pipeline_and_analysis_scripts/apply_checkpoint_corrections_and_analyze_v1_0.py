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
CHK = ANN / "checkpoint_500_analysis"
OUT = CHK / "corrected_checkpoint_v1_0"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"

PRIMARY_ORIG = ANN / "reviewer_distribution" / "Primary_Reviewer" / "primary_reviewer" / "primary_reviewer_650_completed.csv"
SECONDARY_ORIG = ANN / "reviewer_distribution" / "Secondary_Reviewer" / "secondary_reviewer" / "secondary_reviewer_200_completed.csv"
PRIMARY_CORR = CHK / "primary_first500_id_correction_queue_completed.csv"
SECONDARY_CORR = CHK / "secondary_200_id_correction_queue.csv"
SECONDARY_SYS = CHK / "secondary_200_systematic_rule_defect_missing.csv"
ORDER_MAP = ANN / "private" / "reviewer_order_map.csv"
DUAL_MAP = ANN / "dual_subset" / "dual_annotation_subset_200_private_map.csv"

LABELS = {"atomic_exact", "episode_only", "storyline_only", "none"}
ELIGIBILITY = {"include", "exclude"}
EXCLUSION_REASONS = {
    "insufficient_event_evidence",
    "multiple_equally_supported_paths",
    "unresolvable_context_dependency",
    "duplicate_or_near_duplicate",
    "spam_or_corruption",
    "out_of_registry_structure",
    "missing_required_content",
    "other",
}
CONFIDENCE = {"high", "medium", "low"}
SYSTEMATIC = {"true", "false"}
ANNOTATION_FIELDS = [
    "gold_eligibility",
    "exclusion_reason",
    "reviewer_label",
    "selected_storyline_ids",
    "selected_episode_ids",
    "selected_atomic_ids",
    "evidence_span",
    "review_confidence",
    "primary_reason_code",
    "systematic_rule_defect",
    "review_notes",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def split_ids(v: object) -> list[str]:
    s = clean(v)
    if not s:
        return []
    return [x.strip() for x in s.replace(";", "|").replace(",", "|").split("|") if x.strip()]


def normalize_bool(v: object) -> str:
    s = clean(v).lower()
    if s in {"true", "1", "yes"}:
        return "true"
    if s in {"false", "0", "no"}:
        return "false"
    return s


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if len(a) != len(b) or not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca = Counter(a)
    cb = Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if pe == 1:
        return 1.0 if po == 1 else None
    return (po - pe) / (1 - pe)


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


def validate_row(row: pd.Series, prefix: str, reg: dict) -> list[str]:
    errs: list[str] = []
    elig = clean(row.get("gold_eligibility"))
    reason = clean(row.get("exclusion_reason"))
    label = clean(row.get("reviewer_label"))
    sid = split_ids(row.get("selected_storyline_ids"))
    eid = split_ids(row.get("selected_episode_ids"))
    aid = split_ids(row.get("selected_atomic_ids"))
    conf = clean(row.get("review_confidence"))
    sysdef = normalize_bool(row.get("systematic_rule_defect"))

    if elig not in ELIGIBILITY:
        errs.append(f"{prefix}: invalid gold_eligibility={elig!r}")
        return errs
    if conf not in CONFIDENCE:
        errs.append(f"{prefix}: invalid review_confidence={conf!r}")
    if sysdef not in SYSTEMATIC:
        errs.append(f"{prefix}: invalid systematic_rule_defect={sysdef!r}")

    if elig == "exclude":
        if reason not in EXCLUSION_REASONS:
            errs.append(f"{prefix}: exclude requires valid exclusion_reason, got {reason!r}")
        if label:
            errs.append(f"{prefix}: exclude must have empty reviewer_label")
        if sid or eid or aid:
            errs.append(f"{prefix}: exclude must have empty event ids")
        return errs

    if reason:
        errs.append(f"{prefix}: include must have empty exclusion_reason")
    if label not in LABELS:
        errs.append(f"{prefix}: include requires valid reviewer_label, got {label!r}")
    elif label == "atomic_exact":
        if len(sid) != 1 or len(eid) != 1 or len(aid) != 1:
            errs.append(f"{prefix}: atomic_exact requires exactly one storyline, episode, and atomic id")
        elif sid[0] not in reg["storylines"] or eid[0] not in reg["episodes"] or aid[0] not in reg["atomics"]:
            errs.append(f"{prefix}: atomic_exact uses unknown event id")
        elif reg["episodes"].get(eid[0]) != sid[0] or reg["atomics"].get(aid[0]) != eid[0]:
            errs.append(f"{prefix}: atomic_exact path is not parent-child consistent")
    elif label == "episode_only":
        if len(sid) != 1 or len(eid) != 1 or aid:
            errs.append(f"{prefix}: episode_only requires storyline+episode and no atomic id")
        elif sid[0] not in reg["storylines"] or eid[0] not in reg["episodes"]:
            errs.append(f"{prefix}: episode_only uses unknown event id")
        elif reg["episodes"].get(eid[0]) != sid[0]:
            errs.append(f"{prefix}: episode_only path is not parent-child consistent")
    elif label == "storyline_only":
        if len(sid) != 1 or eid or aid:
            errs.append(f"{prefix}: storyline_only requires storyline only")
        elif sid[0] not in reg["storylines"]:
            errs.append(f"{prefix}: storyline_only uses unknown storyline id")
    elif label == "none":
        if sid or eid or aid:
            errs.append(f"{prefix}: none requires empty event ids")
    return errs


def apply_queue(df: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    corr = corr.set_index("clean_gold_id")
    for idx, row in result.iterrows():
        cid = row["clean_gold_id"]
        if cid not in corr.index:
            continue
        c = corr.loc[cid]
        result.at[idx, "gold_eligibility"] = clean(c.get("corrected_gold_eligibility"))
        result.at[idx, "exclusion_reason"] = clean(c.get("corrected_exclusion_reason"))
        result.at[idx, "reviewer_label"] = clean(c.get("corrected_reviewer_label"))
        result.at[idx, "selected_storyline_ids"] = clean(c.get("corrected_storyline_ids"))
        result.at[idx, "selected_episode_ids"] = clean(c.get("corrected_episode_ids"))
        result.at[idx, "selected_atomic_ids"] = clean(c.get("corrected_atomic_ids"))
        result.at[idx, "evidence_span"] = clean(c.get("corrected_evidence_span"))
        result.at[idx, "review_confidence"] = clean(c.get("corrected_review_confidence"))
        result.at[idx, "primary_reason_code"] = clean(c.get("corrected_primary_reason_code"))
        result.at[idx, "systematic_rule_defect"] = normalize_bool(c.get("corrected_systematic_rule_defect"))
        notes = clean(c.get("correction_notes"))
        if notes:
            prior = clean(result.at[idx, "review_notes"])
            result.at[idx, "review_notes"] = f"{prior} | CHECKPOINT_CORRECTION: {notes}" if prior else f"CHECKPOINT_CORRECTION: {notes}"
    return result


def apply_secondary_systematic(df: pd.DataFrame, sys: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    sys = sys.set_index("clean_gold_id")
    for idx, row in result.iterrows():
        cid = row["clean_gold_id"]
        if cid in sys.index and not clean(result.at[idx, "systematic_rule_defect"]):
            result.at[idx, "systematic_rule_defect"] = normalize_bool(sys.loc[cid, "corrected_systematic_rule_defect"])
    return result


def final_path(row: pd.Series, suffix: str = "") -> str:
    return "|".join(
        [
            clean(row.get(f"selected_storyline_ids{suffix}")),
            clean(row.get(f"selected_episode_ids{suffix}")),
            clean(row.get(f"selected_atomic_ids{suffix}")),
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    primary = pd.read_csv(PRIMARY_ORIG)
    secondary = pd.read_csv(SECONDARY_ORIG)
    primary_corr = pd.read_csv(PRIMARY_CORR)
    secondary_corr = pd.read_csv(SECONDARY_CORR)
    secondary_sys = pd.read_csv(SECONDARY_SYS)
    order = pd.read_csv(ANN / "private" / "reviewer_order_map.csv")
    dual_map = pd.read_csv(DUAL_MAP)
    reg = registry()

    primary_fixed = apply_queue(primary, primary_corr)
    secondary_fixed = apply_queue(secondary, secondary_corr)
    secondary_fixed = apply_secondary_systematic(secondary_fixed, secondary_sys)

    primary_fixed.to_csv(OUT / "primary_reviewer_650_checkpoint_corrected.csv", index=False, encoding="utf-8-sig")
    secondary_fixed.to_csv(OUT / "secondary_reviewer_200_checkpoint_corrected.csv", index=False, encoding="utf-8-sig")

    merged = primary_fixed.merge(order, left_on="clean_gold_id", right_on="public_clean_gold_id", how="left")
    first500 = merged[merged["primary_review_order"] <= 500].copy()
    tail150 = merged[merged["primary_review_order"] > 500].copy()

    validation_rows = []
    for _, r in first500.iterrows():
        for err in validate_row(r, f"primary:{r['clean_gold_id']}", reg):
            validation_rows.append({"source": "primary_first500_corrected", "clean_gold_id": r["clean_gold_id"], "error": err})
    for _, r in secondary_fixed.iterrows():
        for err in validate_row(r, f"secondary:{r['clean_gold_id']}", reg):
            validation_rows.append({"source": "secondary_200_corrected", "clean_gold_id": r["clean_gold_id"], "error": err})
    write_csv(OUT / "corrected_validation_errors.csv", validation_rows, ["source", "clean_gold_id", "error"])

    included = first500[first500["gold_eligibility"].map(clean) == "include"].copy()
    excluded = first500[first500["gold_eligibility"].map(clean) == "exclude"].copy()
    linkable = included[included["reviewer_label"].map(clean).isin(["atomic_exact", "episode_only", "storyline_only"])]
    none = included[included["reviewer_label"].map(clean) == "none"]

    storyline_rows = []
    for sid, g in first500.groupby("pool_storyline_id", dropna=False):
        inc = g[g["gold_eligibility"].map(clean) == "include"]
        exc = g[g["gold_eligibility"].map(clean) == "exclude"]
        storyline_rows.append(
            {
                "pool_storyline_id": sid,
                "reviewed_n": len(g),
                "included_n": len(inc),
                "excluded_n": len(exc),
                "none_n": int((inc["reviewer_label"].map(clean) == "none").sum()),
                "linkable_n": int(inc["reviewer_label"].map(clean).isin(["atomic_exact", "episode_only", "storyline_only"]).sum()),
                "inclusion_rate": round(len(inc) / len(g), 4) if len(g) else "",
            }
        )
    write_csv(OUT / "corrected_checkpoint_500_storyline_coverage.csv", storyline_rows, list(storyline_rows[0].keys()))

    label_rows = [{"reviewer_label": k, "count": int(v)} for k, v in included["reviewer_label"].map(clean).value_counts().items()]
    write_csv(OUT / "corrected_checkpoint_500_label_distribution_constructive.csv", label_rows, ["reviewer_label", "count"])

    # Dual agreement after corrections.
    dual_primary = primary_fixed.merge(order[["public_clean_gold_id", "clean_gold_candidate_id", "primary_review_order"]], left_on="clean_gold_id", right_on="public_clean_gold_id", how="inner")
    dual_ids = set(dual_map["clean_gold_candidate_id"].astype(str))
    dual_primary = dual_primary[dual_primary["clean_gold_candidate_id"].astype(str).isin(dual_ids)].copy()
    dual_secondary = secondary_fixed.merge(dual_map[["public_clean_gold_id", "clean_gold_candidate_id", "secondary_review_order"]], left_on="clean_gold_id", right_on="public_clean_gold_id", how="inner")
    dual = dual_primary.merge(dual_secondary, on="clean_gold_candidate_id", suffixes=("_A", "_B"))
    dual["elig_A"] = dual["gold_eligibility_A"].map(clean)
    dual["elig_B"] = dual["gold_eligibility_B"].map(clean)
    dual["label_A"] = dual["reviewer_label_A"].map(clean)
    dual["label_B"] = dual["reviewer_label_B"].map(clean)
    dual["linkable_A"] = dual["label_A"].isin(["atomic_exact", "episode_only", "storyline_only"]).map(lambda x: "linkable" if x else "none_or_exclude")
    dual["linkable_B"] = dual["label_B"].isin(["atomic_exact", "episode_only", "storyline_only"]).map(lambda x: "linkable" if x else "none_or_exclude")
    mutually_included = dual[(dual["elig_A"] == "include") & (dual["elig_B"] == "include")].copy()
    mutually_included["path_A"] = mutually_included.apply(lambda r: final_path(r, "_A"), axis=1)
    mutually_included["path_B"] = mutually_included.apply(lambda r: final_path(r, "_B"), axis=1)
    agreement = {
        "dual_rows": int(len(dual)),
        "eligibility_agreement": round(float((dual["elig_A"] == dual["elig_B"]).mean()), 4) if len(dual) else "",
        "eligibility_kappa": cohen_kappa(dual["elig_A"].tolist(), dual["elig_B"].tolist()),
        "A_include_B_exclude": int(((dual["elig_A"] == "include") & (dual["elig_B"] == "exclude")).sum()),
        "A_exclude_B_include": int(((dual["elig_A"] == "exclude") & (dual["elig_B"] == "include")).sum()),
        "mutually_included_rows": int(len(mutually_included)),
        "four_class_agreement_mutually_included": round(float((mutually_included["label_A"] == mutually_included["label_B"]).mean()), 4) if len(mutually_included) else "",
        "four_class_kappa_mutually_included": cohen_kappa(mutually_included["label_A"].tolist(), mutually_included["label_B"].tolist()) if len(mutually_included) else None,
        "linkable_agreement_all_dual": round(float((dual["linkable_A"] == dual["linkable_B"]).mean()), 4) if len(dual) else "",
        "linkable_kappa_all_dual": cohen_kappa(dual["linkable_A"].tolist(), dual["linkable_B"].tolist()) if len(dual) else None,
        "path_agreement_mutually_included": round(float((mutually_included["path_A"] == mutually_included["path_B"]).mean()), 4) if len(mutually_included) else "",
    }
    write_csv(OUT / "corrected_dual_subset_raw_agreement_summary.csv", [agreement], list(agreement.keys()))

    disagreement_rows = []
    for _, r in dual.iterrows():
        same_elig = r["elig_A"] == r["elig_B"]
        same_label = r["label_A"] == r["label_B"]
        same_path = final_path(r, "_A") == final_path(r, "_B")
        if same_elig and (r["elig_A"] == "exclude" or (same_label and same_path)):
            continue
        disagreement_rows.append(
            {
                "clean_gold_id": r["clean_gold_id_A"],
                "clean_gold_candidate_id": r["clean_gold_candidate_id"],
                "primary_review_order": r["primary_review_order"],
                "secondary_review_order": r.get("secondary_review_order", ""),
                "text": r["text_A"],
                "created_at": r["created_at_A"],
                "media_present": r["media_present_A"],
                "A_gold_eligibility": r["elig_A"],
                "B_gold_eligibility": r["elig_B"],
                "A_exclusion_reason": clean(r.get("exclusion_reason_A")),
                "B_exclusion_reason": clean(r.get("exclusion_reason_B")),
                "A_label": r["label_A"],
                "B_label": r["label_B"],
                "A_storyline": clean(r.get("selected_storyline_ids_A")),
                "B_storyline": clean(r.get("selected_storyline_ids_B")),
                "A_episode": clean(r.get("selected_episode_ids_A")),
                "B_episode": clean(r.get("selected_episode_ids_B")),
                "A_atomic": clean(r.get("selected_atomic_ids_A")),
                "B_atomic": clean(r.get("selected_atomic_ids_B")),
                "A_evidence_span": clean(r.get("evidence_span_A")),
                "B_evidence_span": clean(r.get("evidence_span_B")),
                "A_confidence": clean(r.get("review_confidence_A")),
                "B_confidence": clean(r.get("review_confidence_B")),
                "A_reason_code": clean(r.get("primary_reason_code_A")),
                "B_reason_code": clean(r.get("primary_reason_code_B")),
                "adjudicated_gold_eligibility": "",
                "adjudicated_exclusion_reason": "",
                "adjudicated_label": "",
                "adjudicated_storyline_ids": "",
                "adjudicated_episode_ids": "",
                "adjudicated_atomic_ids": "",
                "adjudication_reason": "",
                "systematic_rule_defect_final": "",
            }
        )
    if disagreement_rows:
        write_csv(OUT / "corrected_dual_subset_disagreement_queue.csv", disagreement_rows, list(disagreement_rows[0].keys()))
    else:
        write_csv(OUT / "corrected_dual_subset_disagreement_queue.csv", [], ["clean_gold_id"])

    tail_filled = int(tail150["gold_eligibility"].fillna("").astype(str).str.strip().ne("").sum())
    summary = {
        "status": "corrected_checkpoint_analyzed",
        "created_at": now_iso(),
        "primary_first500_reviewed": int(len(first500)),
        "primary_tail_501_650_filled_rows": tail_filled,
        "primary_first500_included": int(len(included)),
        "primary_first500_excluded": int(len(excluded)),
        "inclusion_rate": round(len(included) / len(first500), 4),
        "linkable_n": int(len(linkable)),
        "none_n": int(len(none)),
        "atomic_exact_n": int((included["reviewer_label"].map(clean) == "atomic_exact").sum()),
        "episode_only_n": int((included["reviewer_label"].map(clean) == "episode_only").sum()),
        "storyline_only_n": int((included["reviewer_label"].map(clean) == "storyline_only").sum()),
        "systematic_rule_defect_true_n": int((first500["systematic_rule_defect"].map(normalize_bool) == "true").sum()),
        "validation_error_n": len(validation_rows),
        "stop_recommendation": "stop_after_500" if len(validation_rows) == 0 and len(included) >= 450 else "review_before_stop",
        "dual_agreement_summary": agreement,
        "dual_disagreement_queue_n": len(disagreement_rows),
    }
    (OUT / "corrected_checkpoint_500_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Corrected Checkpoint 500 Analysis

## Stop Decision

`{summary['stop_recommendation']}`

Primary rows 501-650 remain unannotated and are not needed for the current Clean Gold target after checkpoint corrections.

## Corrected Primary First-500

| Metric | Value |
|---|---:|
| Reviewed rows | {len(first500)} |
| Included Clean Gold | {len(included)} |
| Excluded | {len(excluded)} |
| Inclusion rate | {summary['inclusion_rate']} |
| Linkable | {len(linkable)} |
| NONE | {len(none)} |
| atomic_exact | {summary['atomic_exact_n']} |
| episode_only | {summary['episode_only_n']} |
| storyline_only | {summary['storyline_only_n']} |
| systematic_rule_defect=true | {summary['systematic_rule_defect_true_n']} |
| validation errors | {len(validation_rows)} |

## Corrected Dual Subset Raw Agreement

| Metric | Value |
|---|---:|
| Dual rows aligned | {agreement['dual_rows']} |
| Eligibility agreement | {agreement['eligibility_agreement']} |
| Eligibility kappa | {agreement['eligibility_kappa']} |
| A include / B exclude | {agreement['A_include_B_exclude']} |
| A exclude / B include | {agreement['A_exclude_B_include']} |
| Mutually included rows | {agreement['mutually_included_rows']} |
| Four-class agreement among mutually included | {agreement['four_class_agreement_mutually_included']} |
| Four-class kappa among mutually included | {agreement['four_class_kappa_mutually_included']} |
| Linkable agreement all dual | {agreement['linkable_agreement_all_dual']} |
| Linkable kappa all dual | {agreement['linkable_kappa_all_dual']} |
| Path agreement among mutually included | {agreement['path_agreement_mutually_included']} |
| Disagreement queue rows | {len(disagreement_rows)} |
"""
    (OUT / "corrected_checkpoint_500_report.md").write_text(report, encoding="utf-8")

    hash_rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            hash_rows.append({"relative_path": str(p.relative_to(OUT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_csv(OUT / "corrected_checkpoint_500_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
