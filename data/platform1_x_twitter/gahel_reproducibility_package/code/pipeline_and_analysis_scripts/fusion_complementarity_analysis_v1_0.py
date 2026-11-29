from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
EVAL_DIR = BASE / "30_expansion_model_evaluation_v1_0"
OUT = BASE / "32_fusion_complementarity_analysis_v1_0"

METHODS = ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]
LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]
GAHEL_G = "gahel_g"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "n/a", "na", "none", "null"} else text


def norm_label(value: object) -> str:
    text = clean(value)
    if text in LABELS:
        return text
    if text == "multi_event":
        return "multi_event"
    if text == "ambiguous":
        return "ambiguous"
    return text or "none"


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
            writer.writerow({col: row.get(col, "") for col in columns})


def exact_match(row: pd.Series, method: str) -> bool:
    gold_label = norm_label(row["gold_label"])
    pred_label = norm_label(row[f"{method}_label"])
    if gold_label != pred_label:
        return False
    if gold_label == "none":
        return True
    if clean(row["gold_storyline_id"]) != clean(row[f"{method}_storyline"]):
        return False
    if gold_label in {"episode_only", "atomic_exact"} and clean(row["gold_episode_id"]) != clean(row[f"{method}_episode"]):
        return False
    if gold_label == "atomic_exact" and clean(row["gold_atomic_id"]) != clean(row[f"{method}_atomic"]):
        return False
    return True


def output_signature(row: pd.Series, method: str) -> str:
    label = norm_label(row[f"{method}_label"])
    if label == "none":
        return "none|||"
    return "|".join(
        [
            label,
            clean(row[f"{method}_storyline"]),
            clean(row[f"{method}_episode"]),
            clean(row[f"{method}_atomic"]),
        ]
    )


def load_combined() -> pd.DataFrame:
    base_cols = [
        "clean_gold_candidate_id",
        "tweet_id",
        "primary_review_order",
        "pool_storyline_id",
        "is_hard_pool_source",
        "annotation_provenance",
        "gold_label",
        "gold_storyline_id",
        "gold_episode_id",
        "gold_atomic_id",
    ]
    combined: pd.DataFrame | None = None
    for method in METHODS:
        path = EVAL_DIR / f"{method}_joined_full_expansion.csv"
        df = pd.read_csv(path)
        method_cols = df[
            [
                "clean_gold_candidate_id",
                "tweet_id",
                "predicted_label",
                "predicted_storyline_ids",
                "predicted_episode_ids",
                "predicted_atomic_ids",
            ]
        ].rename(
            columns={
                "predicted_label": f"{method}_label",
                "predicted_storyline_ids": f"{method}_storyline",
                "predicted_episode_ids": f"{method}_episode",
                "predicted_atomic_ids": f"{method}_atomic",
            }
        )
        if combined is None:
            combined = df[base_cols].copy()
        combined = combined.merge(method_cols, on=["clean_gold_candidate_id", "tweet_id"], how="left", validate="one_to_one")

    assert combined is not None
    for method in METHODS:
        combined[f"{method}_correct"] = combined.apply(lambda row, m=method: exact_match(row, m), axis=1)
        combined[f"{method}_signature"] = combined.apply(lambda row, m=method: output_signature(row, m), axis=1)
        combined[f"{method}_label_norm"] = combined[f"{method}_label"].map(norm_label)
    combined["gold_label_norm"] = combined["gold_label"].map(norm_label)
    combined["is_hard_bool"] = combined["is_hard_pool_source"].astype(str).str.lower().isin(["true", "1"])
    return combined


def oracle_rows(df: pd.DataFrame) -> list[dict]:
    combos = [
        ("gahel_g+full_cards_llm", ["gahel_g", "full_cards_llm"]),
        ("gahel_g+cross_encoder", ["gahel_g", "cross_encoder"]),
        ("gahel_g+bge", ["gahel_g", "bge"]),
        ("gahel_g+bm25", ["gahel_g", "bm25"]),
        ("gahel_g+gahel_s", ["gahel_g", "gahel_s"]),
        ("llm_trio", ["full_cards_llm", "gahel_s", "gahel_g"]),
        ("retrieval_trio", ["bm25", "bge", "cross_encoder"]),
        ("gahel_g+full+cross+bge", ["gahel_g", "full_cards_llm", "cross_encoder", "bge"]),
        ("all_six", METHODS),
    ]
    base = df[f"{GAHEL_G}_correct"]
    rows = []
    for name, methods in combos:
        oracle = df[[f"{m}_correct" for m in methods]].any(axis=1)
        rows.append(
            {
                "oracle_set": name,
                "methods": "|".join(methods),
                "n": len(df),
                "oracle_correct_n": int(oracle.sum()),
                "oracle_HEM": round(float(oracle.mean()), 6),
                "gahel_g_correct_n": int(base.sum()),
                "gain_vs_gahel_g_n": int((oracle & ~base).sum()),
                "loss_vs_gahel_g_n": 0,
                "oracle_HEM_gain_vs_gahel_g": round(float(oracle.mean() - base.mean()), 6),
            }
        )
    return rows


def unique_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    correct_cols = [f"{m}_correct" for m in METHODS]
    for method in METHODS:
        unique = df[f"{method}_correct"] & ~df[[c for c in correct_cols if c != f"{method}_correct"]].any(axis=1)
        g_wrong_m_correct = (~df[f"{GAHEL_G}_correct"]) & df[f"{method}_correct"]
        m_wrong_g_correct = df[f"{GAHEL_G}_correct"] & (~df[f"{method}_correct"])
        rows.append(
            {
                "method": method,
                "correct_n": int(df[f"{method}_correct"].sum()),
                "HEM": round(float(df[f"{method}_correct"].mean()), 6),
                "unique_correct_n": int(unique.sum()),
                "gahel_g_wrong_method_correct_n": int(g_wrong_m_correct.sum()),
                "method_wrong_gahel_g_correct_n": int(m_wrong_g_correct.sum()),
            }
        )
    return rows


def unique_by_group_rows(df: pd.DataFrame, group_col: str) -> list[dict]:
    rows = []
    correct_cols = [f"{m}_correct" for m in METHODS]
    for group_value, group in df.groupby(group_col, dropna=False):
        for method in METHODS:
            unique = group[f"{method}_correct"] & ~group[[c for c in correct_cols if c != f"{method}_correct"]].any(axis=1)
            g_wrong_m_correct = (~group[f"{GAHEL_G}_correct"]) & group[f"{method}_correct"]
            rows.append(
                {
                    group_col: str(group_value),
                    "method": method,
                    "n": len(group),
                    "correct_n": int(group[f"{method}_correct"].sum()),
                    "unique_correct_n": int(unique.sum()),
                    "gahel_g_wrong_method_correct_n": int(g_wrong_m_correct.sum()),
                }
            )
    return rows


def agreement_pattern_rows(df: pd.DataFrame) -> list[dict]:
    rows = []

    def add_pattern(name: str, mask: pd.Series) -> None:
        group = df[mask].copy()
        if len(group) == 0:
            rows.append({"pattern": name, "n": 0})
            return
        row = {"pattern": name, "n": len(group)}
        for method in METHODS:
            row[f"{method}_HEM"] = round(float(group[f"{method}_correct"].mean()), 6)
        row["any_model_oracle_HEM"] = round(float(group[[f"{m}_correct" for m in METHODS]].any(axis=1).mean()), 6)
        row["gahel_g_full_oracle_HEM"] = round(float(group[["gahel_g_correct", "full_cards_llm_correct"]].any(axis=1).mean()), 6)
        rows.append(row)

    add_pattern("full_and_gahel_g_same_signature", df["full_cards_llm_signature"] == df["gahel_g_signature"])
    add_pattern("full_and_gahel_g_different_signature", df["full_cards_llm_signature"] != df["gahel_g_signature"])
    add_pattern("gahel_g_and_gahel_s_same_signature", df["gahel_g_signature"] == df["gahel_s_signature"])
    add_pattern("cross_and_bge_same_signature", df["cross_encoder_signature"] == df["bge_signature"])
    add_pattern("gahel_g_predicts_none", df["gahel_g_label_norm"] == "none")
    add_pattern("gahel_g_predicts_linkable", df["gahel_g_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"]))
    add_pattern("all_llm_same_signature", (df["full_cards_llm_signature"] == df["gahel_g_signature"]) & (df["gahel_g_signature"] == df["gahel_s_signature"]))

    max_vote_counts = []
    for _, row in df.iterrows():
        counts = Counter(row[f"{m}_signature"] for m in METHODS)
        max_vote_counts.append(max(counts.values()))
    df_vote = df.copy()
    df_vote["max_signature_vote_count"] = max_vote_counts
    for k, group in df_vote.groupby("max_signature_vote_count"):
        add_pattern(f"max_signature_vote_count={k}", df_vote["max_signature_vote_count"] == k)
    return rows


def possible_selector_signal_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    rules = [
        ("accept_gahel_g_when_full_same", df["full_cards_llm_signature"] == df["gahel_g_signature"], "gahel_g"),
        ("accept_full_when_full_gahel_g_same", df["full_cards_llm_signature"] == df["gahel_g_signature"], "full_cards_llm"),
        ("accept_gahel_g_when_gahel_s_same", df["gahel_g_signature"] == df["gahel_s_signature"], "gahel_g"),
        ("accept_full_when_cross_bge_same_and_full_diff_g", (df["cross_encoder_signature"] == df["bge_signature"]) & (df["full_cards_llm_signature"] != df["gahel_g_signature"]), "full_cards_llm"),
        ("accept_cross_when_cross_bge_same_and_llm_disagree", (df["cross_encoder_signature"] == df["bge_signature"]) & (df["full_cards_llm_signature"] != df["gahel_g_signature"]), "cross_encoder"),
    ]
    for name, mask, selected in rules:
        group = df[mask]
        rows.append(
            {
                "signal": name,
                "selected_method": selected,
                "n": len(group),
                "selected_method_HEM": round(float(group[f"{selected}_correct"].mean()), 6) if len(group) else "",
                "gahel_g_HEM_on_same_subset": round(float(group["gahel_g_correct"].mean()), 6) if len(group) else "",
                "full_cards_HEM_on_same_subset": round(float(group["full_cards_llm_correct"].mean()), 6) if len(group) else "",
                "oracle_all_six_HEM_on_same_subset": round(float(group[[f"{m}_correct" for m in METHODS]].any(axis=1).mean()), 6) if len(group) else "",
            }
        )
    return rows


def make_report(oracle: list[dict], unique: list[dict], patterns: list[dict], selector: list[dict]) -> str:
    oracle_df = pd.DataFrame(oracle)
    unique_df = pd.DataFrame(unique)
    patterns_df = pd.DataFrame(patterns)
    selector_df = pd.DataFrame(selector)

    all_oracle = oracle_df[oracle_df["oracle_set"] == "all_six"].iloc[0]
    g_full = oracle_df[oracle_df["oracle_set"] == "gahel_g+full_cards_llm"].iloc[0]
    g_cross = oracle_df[oracle_df["oracle_set"] == "gahel_g+cross_encoder"].iloc[0]
    g_bge = oracle_df[oracle_df["oracle_set"] == "gahel_g+bge"].iloc[0]

    report = "# Fusion Complementarity Analysis v1.0\n\n"
    report += "Frozen Expansion Gold v1.0 and frozen pre-Gold predictions are used only for diagnostic complementarity analysis. No fusion rule is selected here.\n\n"
    report += "## Oracle Upper Bounds\n\n"
    report += oracle_df.to_markdown(index=False)
    report += "\n\n## Unique Correct Counts\n\n"
    report += unique_df.to_markdown(index=False)
    report += "\n\n## Agreement Patterns\n\n"
    report += patterns_df.to_markdown(index=False)
    report += "\n\n## Candidate Selector Signals\n\n"
    report += selector_df.to_markdown(index=False)
    report += "\n\n## Practical Reading\n\n"
    report += f"- all-six Oracle HEM = {all_oracle['oracle_HEM']}, gain over GA-HEL-G = {all_oracle['oracle_HEM_gain_vs_gahel_g']} ({all_oracle['gain_vs_gahel_g_n']} additional correct samples).\n"
    report += f"- GA-HEL-G + Full Cards Oracle HEM = {g_full['oracle_HEM']}; GA-HEL-G + Cross Oracle HEM = {g_cross['oracle_HEM']}; GA-HEL-G + BGE Oracle HEM = {g_bge['oracle_HEM']}.\n"
    report += "- If all-six Oracle is below 0.55, a +0.10 HEM gain is not realistic. If it is above 0.60, a fusion model is worth testing, but only on a separately labeled confirmation set.\n"
    return report


def write_hashes_and_manifest() -> None:
    hash_rows = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"fusion_file_hashes.csv", "fusion_manifest.json"}:
            hash_rows.append(
                {
                    "relative_path": str(path.relative_to(OUT)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    write_csv(OUT / "fusion_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    manifest = {
        "version": "fusion_complementarity_analysis_v1.0",
        "status": "diagnostic_only_no_fusion_rule_selected",
        "created_at": now_iso(),
        "input_evaluation_dir": "30_expansion_model_evaluation_v1_0",
        "methods": METHODS,
        "file_hashes_sha256": sha256_file(OUT / "fusion_file_hashes.csv"),
    }
    (OUT / "fusion_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_combined()
    oracle = oracle_rows(df)
    unique = unique_rows(df)
    unique_label = unique_by_group_rows(df, "gold_label_norm")
    unique_storyline = unique_by_group_rows(df, "pool_storyline_id")
    patterns = agreement_pattern_rows(df)
    selector = possible_selector_signal_rows(df)

    write_csv(OUT / "oracle_upper_bounds_v1_0.csv", oracle, list(oracle[0].keys()))
    write_csv(OUT / "unique_correct_counts_v1_0.csv", unique, list(unique[0].keys()))
    write_csv(OUT / "unique_correct_by_gold_label_v1_0.csv", unique_label, list(unique_label[0].keys()))
    write_csv(OUT / "unique_correct_by_storyline_v1_0.csv", unique_storyline, list(unique_storyline[0].keys()))
    write_csv(OUT / "agreement_pattern_conditional_accuracy_v1_0.csv", patterns, list(patterns[0].keys()))
    write_csv(OUT / "candidate_selector_signal_diagnostics_v1_0.csv", selector, list(selector[0].keys()))

    report = make_report(oracle, unique, patterns, selector)
    (OUT / "fusion_complementarity_report_v1_0.md").write_text(report, encoding="utf-8")
    write_hashes_and_manifest()
    print(report)


if __name__ == "__main__":
    main()
