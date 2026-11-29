from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import load_benchmark_data

from llm_baseline_core import DATASET_ROOT, LLM_ROOT, append_jsonl, read_raw_jsonl, validate_and_convert


OUTPUT_DIR = LLM_ROOT / "scope_gated_full_cards" / "outputs"
RAW_PATH = OUTPUT_DIR / "raw_responses.jsonl"
STAGE1_RAW_PATH = LLM_ROOT / "two_stage_structured" / "outputs" / "stage1_raw.jsonl"
FULL_PRED_PATH = LLM_ROOT / "direct_full_cards" / "outputs" / "predictions.csv"


def load_stage1() -> dict[str, dict[str, Any]]:
    rows = {}
    for row in read_raw_jsonl(STAGE1_RAW_PATH):
        rows[row["sample_id"]] = row["stage1"]
    return rows


def full_prediction_from_row(row: pd.Series) -> dict[str, str]:
    return {
        "storyline_label": str(row["pred_storyline_label"]),
        "episode_label": str(row["pred_episode_label"]),
        "atomic_event_label": str(row["pred_atomic_event_label"]),
        "assignment_level": str(row["pred_assignment_level"]),
        "factuality_flag": str(row.get("pred_factuality_flag", "unclear") or "unclear"),
        "confidence": str(row.get("confidence", "medium") or "medium"),
        "reason": str(row.get("reason", "Reused Full Cards prediction after Stage 1 scope gate.") or ""),
    }


def none_prediction(stage1: dict[str, Any]) -> dict[str, str]:
    confidence = str(stage1.get("scope_confidence", "medium") or "medium").lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"
    return {
        "storyline_label": "NONE",
        "episode_label": "NONE",
        "atomic_event_label": "NONE",
        "assignment_level": "none",
        "factuality_flag": "unclear",
        "confidence": confidence,
        "reason": "Stage 1 scope gate rejected the post before Full Cards decoding.",
    }


def main() -> None:
    data = load_benchmark_data(DATASET_ROOT)
    stage1 = load_stage1()
    full = pd.read_csv(FULL_PRED_PATH, encoding="utf-8-sig", keep_default_na=False)
    full_by_id = full.set_index("sample_id")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists():
        RAW_PATH.unlink()

    raw_rows = []
    for _, gold_row in data.gold.iterrows():
        sid = gold_row["sample_id"]
        stage1_pred = stage1[sid]
        if stage1_pred.get("in_scope") is False:
            pred = none_prediction(stage1_pred)
            source = "stage1_scope_rejection"
        else:
            pred = full_prediction_from_row(full_by_id.loc[sid])
            source = "full_cards_reused"
        row = {
            "sample_id": sid,
            "mode": "scope_gated_full_cards_zero_shot",
            "parse_ok": True,
            "parse_error": "",
            "prediction": pred,
            "gate_source": source,
            "stage1": stage1_pred,
            "raw_response": json.dumps({"gate_source": source, "prediction": pred, "stage1": stage1_pred}, ensure_ascii=False),
        }
        raw_rows.append(row)
        append_jsonl(RAW_PATH, row)

    predictions, metrics = validate_and_convert(raw_rows, OUTPUT_DIR, "llm_scope_gated_full_cards_zero_shot")
    predictions["gate_source"] = [row["gate_source"] for row in raw_rows]
    predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False, encoding="utf-8-sig")
    gate_counts = predictions["gate_source"].value_counts().reset_index()
    gate_counts.columns = ["gate_source", "count"]
    gate_counts.to_csv(OUTPUT_DIR / "gate_source_counts.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Scope-gated Full Cards Report",
        "",
        "Stage 1 open-set gate is applied before the existing Full Cards prediction.",
        "",
        "## Metrics",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Gate Counts"])
    for _, row in gate_counts.iterrows():
        lines.append(f"- {row['gate_source']}: {row['count']}")
    (OUTPUT_DIR / "scope_gated_full_cards_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "gate_counts": gate_counts.to_dict(orient="records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
