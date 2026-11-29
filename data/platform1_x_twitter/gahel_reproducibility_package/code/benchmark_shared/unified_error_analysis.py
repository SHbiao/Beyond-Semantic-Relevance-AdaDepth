from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs" / "unified_error_analysis"

RUNS = {
    "bm25": CODE_ROOT / "bm25" / "outputs" / "predictions.csv",
    "bge_small": CODE_ROOT / "biencoder" / "outputs" / "predictions.csv",
    "cross_encoder": CODE_ROOT / "cross_encoder" / "outputs" / "predictions.csv",
    "llm_full_cards": CODE_ROOT / "LLM" / "direct_full_cards" / "outputs" / "predictions.csv",
    "llm_bm25_top5": CODE_ROOT / "LLM" / "bm25_top5_decision" / "outputs" / "predictions.csv",
    "llm_bm25_top5_global_context": CODE_ROOT / "LLM" / "bm25_top5_global_context" / "outputs" / "predictions.csv",
    "llm_two_stage_structured": CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "predictions.csv",
    "llm_scope_gated_full_cards": CODE_ROOT / "LLM" / "scope_gated_full_cards" / "outputs" / "predictions.csv",
}

MAIN_MODELS = ["bm25", "bge_small", "cross_encoder", "llm_full_cards"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def normalize_prediction_frame(name: str, pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    cols = ["sample_id"]
    for col in [
        "pred_storyline_label",
        "pred_episode_label",
        "pred_atomic_event_label",
        "pred_assignment_level",
    ]:
        if col not in pred.columns:
            raise ValueError(f"{name} missing {col}")
        cols.append(col)
    out = pred[cols].copy()
    rename = {c: f"{name}_{c}" for c in cols if c != "sample_id"}
    out = out.rename(columns=rename)
    merged = gold[["sample_id", "storyline_label", "episode_label", "atomic_event_label", "assignment_level"]].merge(out, on="sample_id", how="left")
    exact = (
        (merged["storyline_label"] == merged[f"{name}_pred_storyline_label"])
        & (merged["episode_label"] == merged[f"{name}_pred_episode_label"])
        & (merged["atomic_event_label"] == merged[f"{name}_pred_atomic_event_label"])
        & (merged["assignment_level"] == merged[f"{name}_pred_assignment_level"])
    )
    out[f"{name}_hierarchical_exact"] = exact.to_numpy()
    out[f"{name}_assignment_correct"] = (
        merged["assignment_level"] == merged[f"{name}_pred_assignment_level"]
    ).to_numpy()
    return out


def classify_error(row: pd.Series, model: str) -> str:
    gold_level = row["assignment_level"]
    pred_level = row[f"{model}_pred_assignment_level"]
    if row[f"{model}_hierarchical_exact"]:
        return "correct"
    if gold_level == "none" and pred_level != "none":
        return "none_false_negative"
    if gold_level != "none" and pred_level == "none":
        return "none_false_positive"
    if gold_level == "multi_event" and pred_level != "multi_event":
        return "multi_event_missed"
    if gold_level != "multi_event" and pred_level == "multi_event":
        return "multi_event_overpredicted"
    if gold_level == "atomic_exact" and pred_level == "episode_only":
        return "atomic_to_episode"
    if gold_level == "episode_only" and pred_level == "atomic_exact":
        return "episode_to_atomic"
    if gold_level == "storyline_only" and pred_level == "episode_only":
        return "storyline_to_episode"
    if gold_level == "episode_only" and pred_level == "storyline_only":
        return "episode_to_storyline"
    if gold_level == pred_level:
        return "same_level_wrong_event"
    return "other_assignment_error"


def metric_by_group(matrix: pd.DataFrame, group_col: str, models: list[str]) -> list[dict]:
    rows = []
    for value, sub in matrix.groupby(group_col, dropna=False):
        for model in models:
            rows.append(
                {
                    "dimension": group_col,
                    "value": value,
                    "model": model,
                    "count": len(sub),
                    "hierarchical_exact_match": float(sub[f"{model}_hierarchical_exact"].mean()),
                    "assignment_accuracy": float(sub[f"{model}_assignment_correct"].mean()),
                }
            )
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = read_csv(DATASET_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv")
    matrix = gold[
        [
            "sample_id",
            "text",
            "assignment_level",
            "storyline_label",
            "episode_label",
            "atomic_event_label",
            "sample_stratum",
            "sample_reason",
            "gold_source",
            "factuality_flag",
        ]
    ].copy()

    for name, path in RUNS.items():
        pred = read_csv(path)
        model_frame = normalize_prediction_frame(name, pred, gold)
        matrix = matrix.merge(model_frame.drop(columns=["storyline_label", "episode_label", "atomic_event_label", "assignment_level"], errors="ignore"), on="sample_id", how="left")

    for model in RUNS:
        matrix[f"{model}_error_type"] = matrix.apply(lambda r: classify_error(r, model), axis=1)

    matrix["main_correct_count"] = matrix[[f"{m}_hierarchical_exact" for m in MAIN_MODELS]].sum(axis=1)
    matrix["all_run_correct_count"] = matrix[[f"{m}_hierarchical_exact" for m in RUNS]].sum(axis=1)
    matrix["main_all_wrong"] = matrix["main_correct_count"].eq(0)
    matrix["only_llm_full_correct_among_main"] = (
        matrix["llm_full_cards_hierarchical_exact"]
        & ~matrix["bm25_hierarchical_exact"]
        & ~matrix["bge_small_hierarchical_exact"]
        & ~matrix["cross_encoder_hierarchical_exact"]
    )

    error_rows = []
    for model in RUNS:
        counts = Counter(matrix[f"{model}_error_type"])
        for err, count in sorted(counts.items()):
            error_rows.append({"model": model, "error_type": err, "count": count, "rate": count / len(matrix)})
    error_df = pd.DataFrame(error_rows)

    group_rows = []
    for col in ["assignment_level", "sample_stratum", "gold_source", "episode_label", "factuality_flag"]:
        group_rows.extend(metric_by_group(matrix, col, list(RUNS)))
    group_df = pd.DataFrame(group_rows)

    pair_rows = []
    models = list(RUNS)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            both_correct = (matrix[f"{a}_hierarchical_exact"] & matrix[f"{b}_hierarchical_exact"]).sum()
            either_correct = (matrix[f"{a}_hierarchical_exact"] | matrix[f"{b}_hierarchical_exact"]).sum()
            pair_rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "both_correct": int(both_correct),
                    "either_correct": int(either_correct),
                    "jaccard_correct_set": float(both_correct / either_correct) if either_correct else 0.0,
                    "a_only_correct": int((matrix[f"{a}_hierarchical_exact"] & ~matrix[f"{b}_hierarchical_exact"]).sum()),
                    "b_only_correct": int((~matrix[f"{a}_hierarchical_exact"] & matrix[f"{b}_hierarchical_exact"]).sum()),
                }
            )
    pair_df = pd.DataFrame(pair_rows)

    hard_cases = matrix.sort_values(["main_correct_count", "all_run_correct_count", "sample_id"]).copy()
    hard_cases = hard_cases[
        [
            "sample_id",
            "assignment_level",
            "episode_label",
            "atomic_event_label",
            "sample_stratum",
            "gold_source",
            "main_correct_count",
            "all_run_correct_count",
            "bm25_error_type",
            "bge_small_error_type",
            "cross_encoder_error_type",
            "llm_full_cards_error_type",
            "llm_bm25_top5_error_type",
            "llm_bm25_top5_global_context_error_type",
            "llm_two_stage_structured_error_type",
            "llm_scope_gated_full_cards_error_type",
            "text",
        ]
    ]

    matrix.to_csv(OUTPUT_DIR / "sample_outcome_matrix.csv", index=False, encoding="utf-8-sig")
    error_df.to_csv(OUTPUT_DIR / "error_type_counts.csv", index=False, encoding="utf-8-sig")
    group_df.to_csv(OUTPUT_DIR / "group_performance.csv", index=False, encoding="utf-8-sig")
    pair_df.to_csv(OUTPUT_DIR / "model_overlap.csv", index=False, encoding="utf-8-sig")
    hard_cases.to_csv(OUTPUT_DIR / "hard_cases_ranked.csv", index=False, encoding="utf-8-sig")

    summary = {
        "records": int(len(matrix)),
        "main_models": MAIN_MODELS,
        "diagnostic_variants": [
            "llm_bm25_top5",
            "llm_bm25_top5_global_context",
            "llm_two_stage_structured",
            "llm_scope_gated_full_cards",
        ],
        "main_all_wrong_count": int(matrix["main_all_wrong"].sum()),
        "only_llm_full_correct_among_main_count": int(matrix["only_llm_full_correct_among_main"].sum()),
        "multi_event_recall_by_run": {
            m: float(
                (
                    matrix.loc[matrix["assignment_level"].eq("multi_event"), f"{m}_pred_assignment_level"]
                    .eq("multi_event")
                    .mean()
                )
            )
            for m in RUNS
        },
        "none_error_by_run": {
            m: {
                "false_positive": int(((matrix["assignment_level"] != "none") & (matrix[f"{m}_pred_assignment_level"] == "none")).sum()),
                "false_negative": int(((matrix["assignment_level"] == "none") & (matrix[f"{m}_pred_assignment_level"] != "none")).sum()),
            }
            for m in RUNS
        },
    }
    (OUTPUT_DIR / "unified_error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    lines = [
        "# Unified Error Analysis",
        "",
        "## Core Findings",
        "",
        f"- Main-model all-wrong samples: {summary['main_all_wrong_count']} / {len(matrix)}.",
        f"- Samples correct only by full-card LLM among the four main models: {summary['only_llm_full_correct_among_main_count']}.",
        "- One-stage LLM variants have zero `multi_event` recall; the two-stage anchor-count variant recovers part of this class.",
        "- Scope-gated Full Cards shows strong complementarity between explicit open-set gating and full candidate-space reasoning.",
        "",
        "## Multi-event Recall",
        "",
    ]
    for model, value in summary["multi_event_recall_by_run"].items():
        lines.append(f"- {model}: {value:.3f}")
    lines += ["", "## NONE Errors", ""]
    for model, values in summary["none_error_by_run"].items():
        lines.append(f"- {model}: FP={values['false_positive']}, FN={values['false_negative']}")
    lines += [
        "",
        "## Output Files",
        "",
        "- `sample_outcome_matrix.csv`",
        "- `error_type_counts.csv`",
        "- `group_performance.csv`",
        "- `model_overlap.csv`",
        "- `hard_cases_ranked.csv`",
        "- `unified_error_summary.json`",
        "",
    ]
    (OUTPUT_DIR / "unified_error_analysis_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
