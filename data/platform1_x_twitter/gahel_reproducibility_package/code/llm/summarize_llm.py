from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


CODE_ROOT = Path("E:/blue_bird/download_data/code")
LLM_ROOT = CODE_ROOT / "LLM"
OUTPUT_DIR = LLM_ROOT / "outputs"
MODES = {
    "llm_direct_full_cards_zero_shot": LLM_ROOT / "direct_full_cards" / "outputs",
    "llm_bm25_top5_decision_zero_shot": LLM_ROOT / "bm25_top5_decision" / "outputs",
    "llm_bm25_top5_global_context_zero_shot": LLM_ROOT / "bm25_top5_global_context" / "outputs",
    "llm_two_stage_structured_zero_shot": LLM_ROOT / "two_stage_structured" / "outputs",
    "llm_scope_gated_full_cards_zero_shot": LLM_ROOT / "scope_gated_full_cards" / "outputs",
}
PREVIOUS = CODE_ROOT / "benchmark_shared" / "outputs" / "baseline_summary_metrics.csv"
DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in MODES.items():
        with (path / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)["metrics"]
        rows.append(metrics)
    llm_df = pd.DataFrame(rows)
    llm_df.to_csv(OUTPUT_DIR / "llm_summary_metrics.csv", index=False, encoding="utf-8-sig")
    if PREVIOUS.exists():
        prev = pd.read_csv(PREVIOUS, encoding="utf-8-sig")
        rename = {
            "model_name": "baseline",
            "atomic_final_accuracy_on_atomic_gold": "atomic_recall_at_1",
        }
        comparable = llm_df.rename(columns=rename)
        for col in prev.columns:
            if col not in comparable.columns:
                comparable[col] = None
        combined = pd.concat([prev, comparable[prev.columns]], ignore_index=True)
        combined.to_csv(OUTPUT_DIR / "four_model_summary_metrics.csv", index=False, encoding="utf-8-sig")

    gold = pd.read_csv(DATASET_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv", encoding="utf-8-sig")
    atomics = pd.read_csv(DATASET_ROOT / "event_cards" / "atomic_events.csv", encoding="utf-8-sig")
    candidates = atomics[["atomic_event_id"]].copy()
    bm25_scores = np.load(CODE_ROOT / "bm25" / "outputs" / "scores.npy")
    top3_ids = []
    top5_ids = []
    for i in range(len(gold)):
        order = np.argsort(-bm25_scores[i])
        top3_ids.append("|".join(candidates.iloc[order[:3]]["atomic_event_id"].tolist()))
        top5_ids.append("|".join(candidates.iloc[order[:5]]["atomic_event_id"].tolist()))
    diag = gold[["sample_id", "text", "assignment_level", "atomic_event_label", "episode_label", "sample_stratum"]].copy()
    diag["bm25_top3_ids"] = top3_ids
    diag["bm25_top5_ids"] = top5_ids
    diag["bm25_top3_contains_gold_atomic"] = diag.apply(
        lambda r: r["assignment_level"] == "atomic_exact" and r["atomic_event_label"] in str(r["bm25_top3_ids"]).split("|"),
        axis=1,
    )
    diag["bm25_top5_contains_gold_atomic"] = diag.apply(
        lambda r: r["assignment_level"] == "atomic_exact" and r["atomic_event_label"] in str(r["bm25_top5_ids"]).split("|"),
        axis=1,
    )
    for name, path in MODES.items():
        pred = pd.read_csv(path / "predictions.csv", encoding="utf-8-sig")
        if name == "llm_bm25_top5_global_context_zero_shot":
            continue
        diag[f"{name}_pred_assignment"] = pred["pred_assignment_level"]
        diag[f"{name}_pred_atomic"] = pred["pred_atomic_event_label"]
        diag[f"{name}_atomic_correct"] = (
            (diag["assignment_level"] == "atomic_exact")
            & (diag["atomic_event_label"] == pred["pred_atomic_event_label"])
            & (pred["pred_assignment_level"] == "atomic_exact")
        )
    diag.to_csv(OUTPUT_DIR / "bm25_topk_llm_atomic_diagnostic.csv", index=False, encoding="utf-8-sig")

    lines = ["# LLM Baseline Summary", ""]
    lines.append(llm_df.to_string(index=False))
    (OUTPUT_DIR / "llm_summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(llm_df.to_string(index=False))


if __name__ == "__main__":
    main()
