from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs"
MODELS = {
    "bm25": CODE_ROOT / "bm25" / "outputs",
    "bge_small_en_v1.5": CODE_ROOT / "biencoder" / "outputs",
    "cross_encoder_msmarco_minilm_l6": CODE_ROOT / "cross_encoder" / "outputs",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                vals.append(f"{value:.3f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def add_match_cols(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    out["hierarchical_exact"] = (
        (out["gold_storyline_label"] == out["pred_storyline_label"])
        & (out["gold_episode_label"] == out["pred_episode_label"])
        & (out["gold_atomic_event_label"] == out["pred_atomic_event_label"])
        & (out["gold_assignment_level"] == out["pred_assignment_level"])
    )
    out["assignment_correct"] = out["gold_assignment_level"] == out["pred_assignment_level"]
    out["episode_correct"] = out["gold_episode_label"] == out["pred_episode_label"]
    out["atomic_correct"] = out["gold_atomic_event_label"] == out["pred_atomic_event_label"]
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(DATASET_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv", encoding="utf-8-sig")
    metric_rows = []
    group_rows = []
    error_frames = []

    for model_name, model_dir in MODELS.items():
        metrics = read_json(model_dir / "metrics.json")
        row = {"baseline": model_name, **metrics["metrics"]}
        metric_rows.append(row)
        pred = pd.read_csv(model_dir / "predictions.csv", encoding="utf-8-sig")
        pred = add_match_cols(pred)
        pred = pred.merge(
            gold[["sample_id", "sample_stratum", "sample_reason", "gold_source", "factuality_flag"]],
            on="sample_id",
            how="left",
        )
        pred.insert(0, "baseline", model_name)

        for dim in ["sample_stratum", "gold_source", "gold_assignment_level"]:
            for value, sub in pred.groupby(dim, dropna=False):
                group_rows.append(
                    {
                        "baseline": model_name,
                        "dimension": dim,
                        "value": value,
                        "count": len(sub),
                        "hierarchical_exact_match": float(sub["hierarchical_exact"].mean()),
                        "assignment_accuracy": float(sub["assignment_correct"].mean()),
                    }
                )

        errors = pred.loc[~pred["hierarchical_exact"]].copy()
        errors["error_type"] = errors.apply(
            lambda r: "assignment"
            if r["gold_assignment_level"] != r["pred_assignment_level"]
            else "event_id",
            axis=1,
        )
        keep_cols = [
            "baseline", "sample_id", "sample_stratum", "sample_reason", "gold_source",
            "gold_assignment_level", "pred_assignment_level", "gold_storyline_label",
            "pred_storyline_label", "gold_episode_label", "pred_episode_label",
            "gold_atomic_event_label", "pred_atomic_event_label", "top_atomic_event_id",
            "top_score", "atomic_margin", "episode_margin", "error_type", "text",
        ]
        error_frames.append(errors[keep_cols])

    metrics_df = pd.DataFrame(metric_rows)
    group_df = pd.DataFrame(group_rows)
    errors_df = pd.concat(error_frames, ignore_index=True)
    metrics_df.to_csv(OUTPUT_DIR / "baseline_summary_metrics.csv", index=False, encoding="utf-8-sig")
    group_df.to_csv(OUTPUT_DIR / "baseline_group_metrics.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(OUTPUT_DIR / "baseline_error_cases.csv", index=False, encoding="utf-8-sig")

    lines = ["# Baseline Summary", ""]
    lines.append("## Main Metrics")
    lines.append("")
    lines.append(dataframe_to_markdown(metrics_df))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- All three non-LLM baselines use the same 36 Atomic Event candidates and the same fold-local threshold decoding.")
    lines.append("- LLM few-shot baseline is intentionally deferred because API access is unavailable.")
    lines.append("- Atomic metrics are Recall@1/3 on the 32 `atomic_exact` samples only; 36-class Atomic Macro-F1 is not reported.")
    lines.append("")
    lines.append("## Output Files")
    lines.append("")
    lines.append("- `baseline_summary_metrics.csv`")
    lines.append("- `baseline_group_metrics.csv`")
    lines.append("- `baseline_error_cases.csv`")
    (OUTPUT_DIR / "baseline_summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
