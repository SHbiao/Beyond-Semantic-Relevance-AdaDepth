from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs" / "paper_level_analysis"

PREDICTION_RUNS = {
    "bm25": CODE_ROOT / "bm25" / "outputs" / "predictions.csv",
    "bge_small": CODE_ROOT / "biencoder" / "outputs" / "predictions.csv",
    "cross_encoder": CODE_ROOT / "cross_encoder" / "outputs" / "predictions.csv",
    "llm_full_cards": CODE_ROOT / "LLM" / "direct_full_cards" / "outputs" / "predictions.csv",
    "llm_two_stage": CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "predictions.csv",
    "llm_scope_gated_full_cards": CODE_ROOT / "LLM" / "scope_gated_full_cards" / "outputs" / "predictions.csv",
}

MAIN_MODELS_FOR_FAILURES = ["bm25", "bge_small", "cross_encoder", "llm_full_cards"]
FAILURE_CATEGORIES = [
    "text_evidence_insufficient",
    "scope_boundary",
    "whole_match_vs_atomic_confusion",
    "multi_event_expression",
    "needs_media_or_parent",
    "event_card_coverage_or_boundary_gap",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def exact_series(df: pd.DataFrame) -> pd.Series:
    return (
        df["storyline_label"].eq(df["pred_storyline_label"])
        & df["episode_label"].eq(df["pred_episode_label"])
        & df["atomic_event_label"].eq(df["pred_atomic_event_label"])
        & df["assignment_level"].eq(df["pred_assignment_level"])
    )


def load_predictions(gold: pd.DataFrame) -> pd.DataFrame:
    matrix = gold[
        [
            "sample_id",
            "text",
            "created_at",
            "media_present",
            "storyline_label",
            "episode_label",
            "atomic_event_label",
            "assignment_level",
            "factuality_flag",
            "gold_source",
            "sample_stratum",
            "sample_reason",
            "adjudication_rationale",
        ]
    ].copy()
    for run, path in PREDICTION_RUNS.items():
        pred = read_csv(path)[
            [
                "sample_id",
                "pred_storyline_label",
                "pred_episode_label",
                "pred_atomic_event_label",
                "pred_assignment_level",
            ]
        ].copy()
        pred = pred.rename(
            columns={
                col: f"{run}_{col}"
                for col in pred.columns
                if col != "sample_id"
            }
        )
        matrix = matrix.merge(pred, on="sample_id", how="left")
        matrix[f"{run}_exact"] = (
            matrix["storyline_label"].eq(matrix[f"{run}_pred_storyline_label"])
            & matrix["episode_label"].eq(matrix[f"{run}_pred_episode_label"])
            & matrix["atomic_event_label"].eq(matrix[f"{run}_pred_atomic_event_label"])
            & matrix["assignment_level"].eq(matrix[f"{run}_pred_assignment_level"])
        )
        matrix[f"{run}_assignment_correct"] = matrix["assignment_level"].eq(matrix[f"{run}_pred_assignment_level"])
    return matrix


def compute_multi_event_recall(pred_path: Path) -> float:
    pred = read_csv(pred_path)
    gold_col = "assignment_level" if "assignment_level" in pred.columns else "gold_assignment_level"
    if gold_col not in pred.columns or "pred_assignment_level" not in pred.columns:
        return 0.0
    multi = pred[pred[gold_col].eq("multi_event")]
    if multi.empty:
        return 0.0
    return float(multi["pred_assignment_level"].eq("multi_event").mean())


def key_metric_table() -> pd.DataFrame:
    rows = []
    metric_paths = {
        "bm25": CODE_ROOT / "bm25" / "outputs" / "metrics.json",
        "bge_small": CODE_ROOT / "biencoder" / "outputs" / "metrics.json",
        "cross_encoder": CODE_ROOT / "cross_encoder" / "outputs" / "metrics.json",
        "llm_full_cards": CODE_ROOT / "LLM" / "direct_full_cards" / "outputs" / "metrics.json",
        "llm_two_stage": CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "metrics.json",
        "llm_scope_gated_full_cards": CODE_ROOT / "LLM" / "scope_gated_full_cards" / "outputs" / "metrics.json",
    }
    for name, path in metric_paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data["metrics"]
        rows.append(
            {
                "model": name,
                "HEM": metrics.get("hierarchical_exact_match"),
                "Assignment_Macro_F1": metrics.get("assignment_macro_f1"),
                "Episode_Macro_F1": metrics.get("episode_macro_f1"),
                "Atomic_Accuracy_or_R@1": metrics.get("atomic_final_accuracy_on_atomic_gold", metrics.get("atomic_recall_at_1")),
                "NONE_F1": metrics.get("none_detection_f1"),
                "Hard_Pool_HEM": metrics.get("hard_pool_hierarchical_exact_match"),
                "Multi_Event_Recall": metrics.get("multi_event_recall", compute_multi_event_recall(PREDICTION_RUNS[name])),
                "Matrix_Violations": metrics.get("label_matrix_violation_count", 0),
            }
        )
    return pd.DataFrame(rows)


def gold_source_performance(matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source, part in matrix.groupby("gold_source", dropna=False):
        for run in PREDICTION_RUNS:
            rows.append(
                {
                    "gold_source": source,
                    "model": run,
                    "n": len(part),
                    "HEM": float(part[f"{run}_exact"].mean()),
                    "assignment_accuracy": float(part[f"{run}_assignment_correct"].mean()),
                }
            )
    return pd.DataFrame(rows)


def anchor_count_confusion() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "stage2_anchor_diagnostics.csv"
    diag = read_csv(path)
    labels = ["0", "1", "2+"]
    matrix = pd.crosstab(diag["gold_count_class"], diag["pred_count_class"]).reindex(index=labels, columns=labels, fill_value=0)
    long = matrix.reset_index().melt(id_vars="gold_count_class", var_name="pred_count_class", value_name="count")
    return matrix, long


def suggest_failure_category(row: pd.Series) -> str:
    text = str(row["text"])
    if row["assignment_level"] == "none":
        return "scope_boundary"
    if row["assignment_level"] == "multi_event":
        return "multi_event_expression"
    if str(row["media_present"]).lower() == "true" and len(text) < 120:
        return "needs_media_or_parent"
    main_pred_levels = [row[f"{m}_pred_assignment_level"] for m in MAIN_MODELS_FOR_FAILURES]
    if row["assignment_level"] == "episode_only" and main_pred_levels.count("atomic_exact") >= 2:
        return "whole_match_vs_atomic_confusion"
    if row["assignment_level"] == "atomic_exact" and main_pred_levels.count("episode_only") >= 2:
        return "whole_match_vs_atomic_confusion"
    if row["assignment_level"] in {"storyline_only", "episode_only"}:
        return "text_evidence_insufficient"
    return "event_card_coverage_or_boundary_gap"


def all_main_wrong_queue(matrix: pd.DataFrame) -> pd.DataFrame:
    exact_cols = [f"{m}_exact" for m in MAIN_MODELS_FOR_FAILURES]
    all_wrong = matrix[~matrix[exact_cols].any(axis=1)].copy()
    all_wrong["suggested_failure_category"] = all_wrong.apply(suggest_failure_category, axis=1)
    all_wrong["final_failure_category"] = ""
    all_wrong["failure_note"] = ""
    all_wrong["event_card_gap"] = ""
    all_wrong["needs_media_or_parent_review"] = all_wrong["suggested_failure_category"].eq("needs_media_or_parent")
    base_cols = [
        "sample_id",
        "text",
        "created_at",
        "media_present",
        "assignment_level",
        "storyline_label",
        "episode_label",
        "atomic_event_label",
        "gold_source",
        "sample_stratum",
        "sample_reason",
        "adjudication_rationale",
        "suggested_failure_category",
        "final_failure_category",
        "failure_note",
        "event_card_gap",
        "needs_media_or_parent_review",
    ]
    pred_cols = []
    for model in PREDICTION_RUNS:
        pred_cols.extend(
            [
                f"{model}_exact",
                f"{model}_pred_assignment_level",
                f"{model}_pred_episode_label",
                f"{model}_pred_atomic_event_label",
            ]
        )
    return all_wrong[base_cols + pred_cols].sort_values(["suggested_failure_category", "sample_id"])


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = read_csv(DATASET_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv")
    matrix = load_predictions(gold)
    metrics = key_metric_table()
    source_perf = gold_source_performance(matrix)
    anchor_matrix, anchor_long = anchor_count_confusion()
    failure_queue = all_main_wrong_queue(matrix)

    metrics.to_csv(OUTPUT_DIR / "model_comparison_key_metrics.csv", index=False, encoding="utf-8-sig")
    source_perf.to_csv(OUTPUT_DIR / "gold_source_performance.csv", index=False, encoding="utf-8-sig")
    anchor_matrix.to_csv(OUTPUT_DIR / "anchor_count_confusion_matrix.csv", encoding="utf-8-sig")
    anchor_long.to_csv(OUTPUT_DIR / "anchor_count_confusion_long.csv", index=False, encoding="utf-8-sig")
    failure_queue.to_csv(OUTPUT_DIR / "all_main_wrong_28_classification_queue.csv", index=False, encoding="utf-8-sig")

    category_counts = failure_queue["suggested_failure_category"].value_counts().reset_index()
    category_counts.columns = ["suggested_failure_category", "count"]
    category_counts.to_csv(OUTPUT_DIR / "all_main_wrong_suggested_category_counts.csv", index=False, encoding="utf-8-sig")

    report = [
        "# Paper-level Analysis",
        "",
        "## Key Metrics",
        markdown_table(metrics),
        "",
        "## Anchor-count Confusion Matrix",
        markdown_table(anchor_matrix.reset_index()),
        "",
        "## Suggested Categories for 28 Main-model Failure Cases",
        markdown_table(category_counts),
        "",
        "## Notes",
        "- `all_main_wrong_28_classification_queue.csv` keeps `final_failure_category` blank for human review.",
        "- Suggested failure categories are heuristic triage labels, not final paper claims.",
        "- Scope-gated Full Cards is a diagnostic hybrid that reuses existing predictions; it is not a new API run.",
        "",
        "Allowed final failure categories:",
    ]
    report.extend([f"- {x}" for x in FAILURE_CATEGORIES])
    (OUTPUT_DIR / "paper_level_analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"outputs": str(OUTPUT_DIR), "failure_queue_n": len(failure_queue)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
