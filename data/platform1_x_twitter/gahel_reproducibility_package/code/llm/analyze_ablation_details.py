from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import ASSIGNMENT_LABELS, load_benchmark_data

from llm_baseline_core import DATASET_ROOT, LLM_ROOT, read_raw_jsonl, validate_label


RUNS = {
    "full": LLM_ROOT / "direct_full_cards" / "outputs",
    "wo_anchor": LLM_ROOT / "full_cards_ablation" / "wo_anchor" / "outputs",
    "wo_open_set": LLM_ROOT / "full_cards_ablation" / "wo_open_set" / "outputs",
    "wo_hierarchy": LLM_ROOT / "full_cards_ablation" / "wo_hierarchy" / "outputs",
    "wo_multi_event": LLM_ROOT / "full_cards_ablation" / "wo_multi_event" / "outputs",
}


def exact_match(gold_row: pd.Series, pred: dict[str, Any]) -> bool:
    return (
        str(gold_row["storyline_label"]) == str(pred.get("storyline_label", ""))
        and str(gold_row["episode_label"]) == str(pred.get("episode_label", ""))
        and str(gold_row["atomic_event_label"]) == str(pred.get("atomic_event_label", ""))
        and str(gold_row["assignment_level"]) == str(pred.get("assignment_level", ""))
    )


def repaired_exact_match(row: pd.Series) -> bool:
    return (
        str(row["storyline_label"]) == str(row["pred_storyline_label"])
        and str(row["episode_label"]) == str(row["pred_episode_label"])
        and str(row["atomic_event_label"]) == str(row["pred_atomic_event_label"])
        and str(row["assignment_level"]) == str(row["pred_assignment_level"])
    )


def raw_vs_repaired(data) -> pd.DataFrame:
    story_ids = set(data.storylines["storyline_id"])
    episodes = data.episodes.set_index("episode_id").to_dict("index")
    atomics = data.atomics.set_index("atomic_event_id").to_dict("index")
    gold_by_id = data.gold.set_index("sample_id")
    rows = []
    for run_name, output_dir in RUNS.items():
        raw_path = output_dir / "raw_responses.jsonl"
        pred_path = output_dir / "predictions.csv"
        if not raw_path.exists() or not pred_path.exists():
            continue
        raw_rows = read_raw_jsonl(raw_path)
        raw_exact = []
        raw_matrix_bad = 0
        raw_invalid_ids = 0
        for raw in raw_rows:
            sid = raw["sample_id"]
            pred = raw.get("prediction", {})
            label = {
                "storyline_label": str(pred.get("storyline_label", "")),
                "episode_label": str(pred.get("episode_label", "")),
                "atomic_event_label": str(pred.get("atomic_event_label", "")),
                "assignment_level": str(pred.get("assignment_level", "")),
            }
            errs = validate_label(label, story_ids, episodes, atomics)
            if errs:
                raw_matrix_bad += 1
                if any(e.startswith("invalid_") or e.endswith("_invalid") for e in errs):
                    raw_invalid_ids += 1
            raw_exact.append(exact_match(gold_by_id.loc[sid], label))
        repaired = pd.read_csv(pred_path, encoding="utf-8-sig", keep_default_na=False)
        repaired_exact = repaired.apply(repaired_exact_match, axis=1)
        rows.append(
            {
                "run": run_name,
                "n": len(raw_rows),
                "raw_matrix_violation_count": raw_matrix_bad,
                "raw_matrix_violation_rate": raw_matrix_bad / len(raw_rows),
                "raw_invalid_event_id_count": raw_invalid_ids,
                "raw_hem_before_repair": sum(raw_exact) / len(raw_exact),
                "repaired_hem_after_decoding": repaired_exact.mean(),
                "repaired_matrix_violation_count": int(
                    repaired["validation_errors"].astype(str).ne("").sum()
                    if "validation_errors" in repaired.columns
                    else 0
                ),
            }
        )
    return pd.DataFrame(rows)


def anchor_class_rates(data) -> pd.DataFrame:
    rows = []
    for run_name in ["full", "wo_anchor"]:
        pred = pd.read_csv(RUNS[run_name] / "predictions.csv", encoding="utf-8-sig", keep_default_na=False)
        for label in ASSIGNMENT_LABELS:
            part = pred[pred["assignment_level"].eq(label)].copy()
            rows.append(
                {
                    "gold_assignment_level": label,
                    "run": run_name,
                    "n": len(part),
                    "hierarchical_exact_rate": float(part.apply(repaired_exact_match, axis=1).mean()) if len(part) else 0.0,
                    "assignment_f1_one_vs_rest": float(
                        f1_score(
                            pred["assignment_level"].eq(label),
                            pred["pred_assignment_level"].eq(label),
                            zero_division=0,
                        )
                    ),
                }
            )
    wide = pd.DataFrame(rows)
    return wide


def anchor_transitions() -> pd.DataFrame:
    out = []
    for run_name in ["full", "wo_anchor"]:
        pred = pd.read_csv(RUNS[run_name] / "predictions.csv", encoding="utf-8-sig", keep_default_na=False)
        counts = (
            pred.groupby(["assignment_level", "pred_assignment_level"], dropna=False)
            .size()
            .reset_index(name="count")
            .rename(columns={"assignment_level": "gold_assignment_level"})
        )
        counts.insert(0, "run", run_name)
        out.append(counts)
    return pd.concat(out, ignore_index=True)


def focused_anchor_transitions(transitions: pd.DataFrame) -> pd.DataFrame:
    wanted = {
        ("episode_only", "atomic_exact"),
        ("atomic_exact", "episode_only"),
        ("none", "episode_only"),
        ("none", "atomic_exact"),
    }
    return transitions[
        transitions.apply(
            lambda r: (r["gold_assignment_level"], r["pred_assignment_level"]) in wanted,
            axis=1,
        )
    ].copy()


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]) for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    data = load_benchmark_data(DATASET_ROOT)
    output_dir = LLM_ROOT / "full_cards_ablation" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    hierarchy = raw_vs_repaired(data)
    class_rates = anchor_class_rates(data)
    transitions = anchor_transitions()
    focused = focused_anchor_transitions(transitions)

    hierarchy.to_csv(output_dir / "hierarchy_raw_vs_repaired.csv", index=False, encoding="utf-8-sig")
    class_rates.to_csv(output_dir / "anchor_gold_class_correct_rates.csv", index=False, encoding="utf-8-sig")
    transitions.to_csv(output_dir / "anchor_transition_counts.csv", index=False, encoding="utf-8-sig")
    focused.to_csv(output_dir / "anchor_focused_transition_counts.csv", index=False, encoding="utf-8-sig")

    report = [
        "# Ablation Detail Analysis",
        "",
        "## Raw vs Repaired Hierarchy",
        markdown_table(hierarchy),
        "",
        "## Full vs w/o Anchor by Gold Assignment",
        markdown_table(class_rates),
        "",
        "## Focused Anchor Transitions",
        markdown_table(focused),
        "",
        "Interpretation notes:",
        "- Open-set ablation should be interpreted as evidence that NONE/scope gating is a prerequisite.",
        "- Hierarchy constraints should be framed as structural validity and deterministic decoding, not a direct semantic accuracy gain.",
        "- Main-event anchoring regulates the precision-granularity trade-off.",
        "- w/o multi-event improving HEM indicates single-stage prompt interference; multi-event needs anchor-count decoding.",
    ]
    (output_dir / "ablation_detail_report.md").write_text("\n".join(report), encoding="utf-8")
    summary = {
        "hierarchy_raw_vs_repaired": hierarchy.to_dict(orient="records"),
        "anchor_focused_transitions": focused.to_dict(orient="records"),
    }
    (output_dir / "ablation_detail_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report[0])
    print(hierarchy.to_string(index=False))
    print(class_rates.to_string(index=False))
    print(focused.to_string(index=False))


if __name__ == "__main__":
    main()
