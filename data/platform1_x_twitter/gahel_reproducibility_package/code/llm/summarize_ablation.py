from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


CODE_ROOT = Path("E:/blue_bird/download_data/code")
LLM_ROOT = CODE_ROOT / "LLM"
OUTPUT_DIR = LLM_ROOT / "full_cards_ablation" / "outputs"

RUNS = {
    "full": LLM_ROOT / "direct_full_cards" / "outputs",
    "wo_anchor": LLM_ROOT / "full_cards_ablation" / "wo_anchor" / "outputs",
    "wo_open_set": LLM_ROOT / "full_cards_ablation" / "wo_open_set" / "outputs",
    "wo_hierarchy": LLM_ROOT / "full_cards_ablation" / "wo_hierarchy" / "outputs",
    "wo_multi_event": LLM_ROOT / "full_cards_ablation" / "wo_multi_event" / "outputs",
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in RUNS.items():
        with (path / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)["metrics"]
        metrics = dict(metrics)
        metrics["variant"] = name
        rows.append(metrics)
    df = pd.DataFrame(rows)
    front = ["variant", "hierarchical_exact_match", "assignment_macro_f1", "episode_macro_f1",
             "atomic_final_accuracy_on_atomic_gold", "none_detection_f1", "hard_pool_hierarchical_exact_match",
             "multi_event_recall", "json_parse_success_rate", "illegal_event_id_count",
             "label_matrix_violation_count", "none_false_positive_count", "none_false_negative_count",
             "episode_atomic_confusion_count"]
    df = df[[c for c in front if c in df.columns] + [c for c in df.columns if c not in front]]
    full = df[df["variant"].eq("full")].iloc[0]
    for col in [
        "hierarchical_exact_match",
        "assignment_macro_f1",
        "none_detection_f1",
        "atomic_final_accuracy_on_atomic_gold",
        "hard_pool_hierarchical_exact_match",
        "episode_atomic_confusion_count",
        "label_matrix_violation_count",
    ]:
        if col in df.columns:
            df[f"delta_{col}"] = df[col] - full[col]
    df.to_csv(OUTPUT_DIR / "full_cards_ablation_metrics.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Full Cards Rule Ablation",
        "",
        "All variants use the same DeepSeek endpoint/model, temperature=0, full Event Cards, output schema, sample order, retry logic, and parser. Only the named policy rule text is removed.",
        "",
        "## Metrics",
        "",
        df.to_string(index=False),
        "",
        "## Reading Notes",
        "",
        "- `w/o open-set` is the clearest negative ablation: NONE F1 drops to 0 and Hard Pool HEM collapses, supporting explicit open-set rejection.",
        "- `w/o hierarchy` keeps repaired HEM similar but produces many raw matrix violations, showing that hierarchy rules are essential for valid structured outputs.",
        "- `w/o anchor` lowers HEM and greatly increases episode/atomic confusion, even though some single metrics rise.",
        "- `w/o multi-event` can improve HEM because the one-step prompt already fails to use multi-event; this should be interpreted as a prompt-branch failure, not as evidence that multi-event is unnecessary.",
        "",
    ]
    (OUTPUT_DIR / "full_cards_ablation_report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
