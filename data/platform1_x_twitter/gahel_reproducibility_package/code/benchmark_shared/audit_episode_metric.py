from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs" / "metric_audit"

RUNS = {
    "bm25": CODE_ROOT / "bm25" / "outputs" / "predictions.csv",
    "bge_small": CODE_ROOT / "biencoder" / "outputs" / "predictions.csv",
    "cross_encoder": CODE_ROOT / "cross_encoder" / "outputs" / "predictions.csv",
    "llm_full_cards": CODE_ROOT / "LLM" / "direct_full_cards" / "outputs" / "predictions.csv",
    "llm_bm25_top5": CODE_ROOT / "LLM" / "bm25_top5_decision" / "outputs" / "predictions.csv",
    "llm_bm25_top5_global_context": CODE_ROOT / "LLM" / "bm25_top5_global_context" / "outputs" / "predictions.csv",
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(DATASET_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv", encoding="utf-8-sig", keep_default_na=False)
    episode_ids = sorted(
        pd.read_csv(DATASET_ROOT / "event_cards" / "episodes.csv", encoding="utf-8-sig", keep_default_na=False)["episode_id"].tolist()
    )
    masks = {
        "current_concrete_episode": gold["episode_label"].astype(str).str.startswith("EP"),
        "strict_single_episode_only": gold["episode_label"].astype(str).str.startswith("EP")
        & ~gold["assignment_level"].eq("multi_event"),
        "episode_only_gold": gold["assignment_level"].eq("episode_only"),
        "non_atomic_concrete_episode": gold["episode_label"].astype(str).str.startswith("EP")
        & gold["assignment_level"].isin(["episode_only", "multi_event"]),
    }
    rows = []
    for run, path in RUNS.items():
        pred = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        merged = gold[["sample_id", "episode_label", "assignment_level"]].merge(
            pred[["sample_id", "pred_episode_label"]], on="sample_id", how="left"
        )
        for name, mask in masks.items():
            sub = merged[mask]
            rows.append(
                {
                    "run": run,
                    "metric_scope": name,
                    "n": int(len(sub)),
                    "episode_macro_f1": float(
                        f1_score(
                            sub["episode_label"],
                            sub["pred_episode_label"],
                            labels=episode_ids,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "episode_accuracy": float((sub["episode_label"] == sub["pred_episode_label"]).mean()),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "episode_metric_audit.csv", index=False, encoding="utf-8-sig")
    counts = {
        name: int(mask.sum())
        for name, mask in masks.items()
    }
    lines = [
        "# Episode Metric Audit",
        "",
        "Current benchmark scope is `current_concrete_episode`: Gold `episode_label` starts with `EP`.",
        "This excludes `none` and `storyline_only`, but includes same-Episode `multi_event` samples.",
        "",
        "## Scope Counts",
        "",
    ]
    for k, v in counts.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Results", "", df.to_string(index=False), ""]
    (OUTPUT_DIR / "episode_metric_audit_report.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
