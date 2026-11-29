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
OUT = ANN / "checkpoint_500_analysis"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"

PRIMARY = ANN / "reviewer_distribution" / "Primary_Reviewer" / "primary_reviewer" / "primary_reviewer_650_completed.csv"
SECONDARY = ANN / "reviewer_distribution" / "Secondary_Reviewer" / "secondary_reviewer" / "secondary_reviewer_200_completed.csv"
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


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pstr(path: Path) -> str:
    return str(path).replace("\\", "/")


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def split_ids(v: object) -> list[str]:
    s = clean(v)
    if not s:
        return []
    return [x.strip() for x in s.replace(";", "|").replace(",", "|").split("|") if x.strip()]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def normalize_bool(v: object) -> str:
    s = clean(v).lower()
    if s in {"true", "1", "yes"}:
        return "true"
    if s in {"false", "0", "no"}:
        return "false"
    return s


def validate_row(row: pd.Series, prefix: str, registry: dict) -> list[str]:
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

    if sysdef not in SYSTEMATIC:
        errs.append(f"{prefix}: invalid systematic_rule_defect={sysdef!r}")
    if conf not in CONFIDENCE:
        errs.append(f"{prefix}: invalid review_confidence={conf!r}")

    if elig == "exclude":
        if reason not in EXCLUSION_REASONS:
            errs.append(f"{prefix}: exclude requires valid exclusion_reason, got {reason!r}")
        if label:
            errs.append(f"{prefix}: exclude must have empty reviewer_label")
        if sid or eid or aid:
            errs.append(f"{prefix}: exclude must have empty event ids")
    else:
        if reason:
            errs.append(f"{prefix}: include must have empty exclusion_reason")
        if label not in LABELS:
            errs.append(f"{prefix}: include requires valid reviewer_label, got {label!r}")
        if label == "atomic_exact":
            if len(sid) != 1 or len(eid) != 1 or len(aid) != 1:
                errs.append(f"{prefix}: atomic_exact requires exactly one storyline, episode, and atomic id")
            elif sid[0] not in registry["storylines"] or eid[0] not in registry["episodes"] or aid[0] not in registry["atomics"]:
                errs.append(f"{prefix}: atomic_exact uses unknown event id")
            elif registry["episodes"].get(eid[0]) != sid[0] or registry["atomics"].get(aid[0]) != eid[0]:
                errs.append(f"{prefix}: atomic_exact path is not parent-child consistent")
        elif label == "episode_only":
            if len(sid) != 1 or len(eid) != 1 or aid:
                errs.append(f"{prefix}: episode_only requires storyline+episode and no atomic id")
            elif sid[0] not in registry["storylines"] or eid[0] not in registry["episodes"]:
                errs.append(f"{prefix}: episode_only uses unknown event id")
            elif registry["episodes"].get(eid[0]) != sid[0]:
                errs.append(f"{prefix}: episode_only path is not parent-child consistent")
        elif label == "storyline_only":
            if len(sid) != 1 or eid or aid:
                errs.append(f"{prefix}: storyline_only requires storyline only")
            elif sid[0] not in registry["storylines"]:
                errs.append(f"{prefix}: storyline_only uses unknown storyline id")
        elif label == "none":
            if sid or eid or aid:
                errs.append(f"{prefix}: none requires empty event ids")
    return errs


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    primary = pd.read_csv(PRIMARY)
    secondary = pd.read_csv(SECONDARY)
    order = pd.read_csv(ORDER_MAP)
    dual_map = pd.read_csv(DUAL_MAP)
    story = pd.read_csv(EVENT_DIR / "storylines_v3_2_frozen.csv")
    episodes = pd.read_csv(EVENT_DIR / "episodes_v3_2_frozen.csv")
    atomics = pd.read_csv(EVENT_DIR / "atomic_events_v3_2_frozen.csv")
    atomics = atomics[atomics["retained_as_target"].astype(str).str.lower() == "true"].copy()
    registry = {
        "storylines": set(story["storyline_id"].astype(str)),
        "episodes": dict(zip(episodes["episode_id"].astype(str), episodes["storyline_id"].astype(str))),
        "atomics": dict(zip(atomics["atomic_event_id"].astype(str), atomics["episode_id"].astype(str))),
    }

    # Normalize booleans in-memory only.
    for df in [primary, secondary]:
        df["systematic_rule_defect_norm"] = df["systematic_rule_defect"].map(normalize_bool)

    merged_p = primary.merge(order, left_on="clean_gold_id", right_on="public_clean_gold_id", how="left", suffixes=("", "_private"))
    first500 = merged_p[merged_p["primary_review_order"] <= 500].copy()
    tail150 = merged_p[merged_p["primary_review_order"] > 500].copy()

    validation_rows: list[dict] = []
    errors: list[str] = []
    for _, r in first500.iterrows():
        row_errors = validate_row(r, f"primary:{r['clean_gold_id']}", registry)
        errors.extend(row_errors)
        for e in row_errors:
            validation_rows.append({"source": "primary_first500", "clean_gold_id": r["clean_gold_id"], "error": e})
    for _, r in secondary.iterrows():
        row_errors = validate_row(r, f"secondary:{r['clean_gold_id']}", registry)
        errors.extend(row_errors)
        for e in row_errors:
            validation_rows.append({"source": "secondary_200", "clean_gold_id": r["clean_gold_id"], "error": e})

    tail_filled = int(tail150["gold_eligibility"].fillna("").astype(str).str.strip().ne("").sum())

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
    write_csv(OUT / "checkpoint_500_storyline_coverage.csv", storyline_rows, list(storyline_rows[0].keys()))

    label_rows = []
    for label, n in included["reviewer_label"].map(clean).value_counts(dropna=False).items():
        label_rows.append({"reviewer_label": label, "count": int(n)})
    write_csv(OUT / "checkpoint_500_label_distribution_constructive.csv", label_rows, ["reviewer_label", "count"])

    exclusion_rows = []
    if len(excluded):
        for reason, n in excluded["exclusion_reason"].map(clean).value_counts(dropna=False).items():
            exclusion_rows.append({"exclusion_reason": reason, "count": int(n)})
    write_csv(OUT / "checkpoint_500_exclusion_reasons.csv", exclusion_rows, ["exclusion_reason", "count"])

    # Dual raw agreement, available because all 200 dual rows are within primary order <= 500.
    dual_primary = primary.merge(order[["public_clean_gold_id", "clean_gold_candidate_id", "primary_review_order"]], left_on="clean_gold_id", right_on="public_clean_gold_id", how="inner")
    dual_ids = set(dual_map["clean_gold_candidate_id"].astype(str))
    dual_primary = dual_primary[dual_primary["clean_gold_candidate_id"].astype(str).isin(dual_ids)].copy()
    dual_secondary = secondary.merge(dual_map[["public_clean_gold_id", "clean_gold_candidate_id", "secondary_review_order"]], left_on="clean_gold_id", right_on="public_clean_gold_id", how="inner")
    dual = dual_primary.merge(dual_secondary, on="clean_gold_candidate_id", suffixes=("_A", "_B"))

    def final_path(row: pd.Series, suf: str) -> str:
        return "|".join(
            [
                clean(row.get(f"selected_storyline_ids{suf}")),
                clean(row.get(f"selected_episode_ids{suf}")),
                clean(row.get(f"selected_atomic_ids{suf}")),
            ]
        )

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

    disagreement_rows = []
    for _, r in dual.iterrows():
        same_elig = r["elig_A"] == r["elig_B"]
        same_label = r["label_A"] == r["label_B"]
        if same_elig and (r["elig_A"] == "exclude" or same_label):
            if r["elig_A"] == "include":
                pa = final_path(r, "_A")
                pb = final_path(r, "_B")
                if pa == pb:
                    continue
            else:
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
        write_csv(OUT / "dual_subset_raw_disagreement_queue.csv", disagreement_rows, list(disagreement_rows[0].keys()))

    write_csv(OUT / "dual_subset_raw_agreement_summary.csv", [agreement], list(agreement.keys()))

    if validation_rows:
        write_csv(OUT / "checkpoint_validation_errors.csv", validation_rows, ["source", "clean_gold_id", "error"])
    else:
        write_csv(OUT / "checkpoint_validation_errors.csv", [], ["source", "clean_gold_id", "error"])

    stop_recommendation = "continue_501_650"
    stop_reason = []
    if len(errors):
        stop_reason.append("validation_errors_present")
    if tail_filled:
        stop_reason.append("primary_tail_already_has_annotations")
    if len(included) >= 450 and all(r["included_n"] > 0 for r in storyline_rows):
        hard_row = next((r for r in storyline_rows if r["pool_storyline_id"] == "HARD_POOL"), None)
        if hard_row and hard_row["none_n"] > 0 and hard_row["linkable_n"] > 0:
            stop_recommendation = "may_stop_after_500"
            stop_reason.append("included_clean_gold>=450_and_coverage_sufficient")
        else:
            stop_reason.append("hard_pool_none_or_linkable_coverage_insufficient")
    else:
        stop_reason.append("included_clean_gold_below_450_or_storyline_coverage_insufficient")

    summary = {
        "status": "checkpoint_500_analyzed",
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
        "systematic_rule_defect_true_n": int((first500["systematic_rule_defect_norm"] == "true").sum()),
        "validation_error_n": len(errors),
        "stop_recommendation": stop_recommendation,
        "stop_reason": "; ".join(stop_reason),
        "dual_agreement_summary": agreement,
    }

    (OUT / "checkpoint_500_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Expansion Clean Gold Checkpoint 500 Analysis

## Stop Recommendation

`{stop_recommendation}`

Reason: {summary['stop_reason']}

## Primary First-500 Constructive Statistics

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
| validation errors | {len(errors)} |
| rows 501-650 already filled | {tail_filled} |

## Dual Subset Raw Reliability Snapshot

This snapshot is reported separately and is not used for the checkpoint stop decision.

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

## Files

- `checkpoint_500_summary.json`
- `checkpoint_500_storyline_coverage.csv`
- `checkpoint_500_label_distribution_constructive.csv`
- `checkpoint_500_exclusion_reasons.csv`
- `dual_subset_raw_agreement_summary.csv`
- `dual_subset_raw_disagreement_queue.csv`
- `checkpoint_validation_errors.csv`
"""
    (OUT / "checkpoint_500_report.md").write_text(report, encoding="utf-8")

    hash_rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            hash_rows.append({"relative_path": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_csv(OUT / "checkpoint_500_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
