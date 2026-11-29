"""Create audit-ready summaries for the post-Gold ESWA comparison baselines.

This utility never calls a model and never changes predictions, Gold, or event
cards. It aggregates existing raw execution ledgers and evaluation outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


DOWNLOAD = Path("E:/blue_bird/download_data")
BASE = next(DOWNLOAD.rglob("event_cards_expansion_draft"))
OUT = BASE / "37_eswa_comparative_baselines_v1_0"
METHODS = [
    "flat_open_set_llm",
    "top_down_hierarchical_llm",
    "retrieve_then_reason_llm",
    "full_cards_hierarchy_validated",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def number(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    metrics_path = OUT / "evaluation" / "additional_baseline_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("Run the baseline suite with --evaluate before summarizing")
    metrics = read_csv(metrics_path)
    runtime_rows: list[dict[str, object]] = []
    for method in METHODS:
        raw_paths = [OUT / "raw" / f"{method}.jsonl"]
        if method == "top_down_hierarchical_llm":
            raw_paths = [
                OUT / "raw" / "top_down_stage1_scope_storyline.jsonl",
                OUT / "raw" / "top_down_stage2_episode.jsonl",
                OUT / "raw" / "top_down_stage3_atomic.jsonl",
            ]
        records = [record for path in raw_paths for record in jsonl(path)]
        attempts = len(records)
        completed = [record for record in records if record.get("execution_status") == "completed"]
        failed = [record for record in records if record.get("execution_status") != "completed"]
        latency = [number(record.get("latency_seconds")) for record in completed]
        latency = [value for value in latency if value is not None]
        input_tokens = [number(record.get("input_tokens")) for record in completed]
        input_tokens = [value for value in input_tokens if value is not None]
        output_tokens = [number(record.get("output_tokens")) for record in completed]
        output_tokens = [value for value in output_tokens if value is not None]
        runtime_rows.append({
            "method": method,
            "completed_api_responses": len(completed) if records else 0,
            "failed_attempt_records": len(failed) if records else 0,
            "raw_attempt_records": attempts if records else 0,
            "api_call_count": attempts if records else 0,
            "mean_latency_seconds": round(sum(latency) / len(latency), 4) if latency else "NA",
            "total_latency_seconds": round(sum(latency), 4) if latency else "NA",
            "total_input_tokens": int(sum(input_tokens)) if input_tokens else "NA",
            "total_output_tokens": int(sum(output_tokens)) if output_tokens else "NA",
            "token_source": "provider_usage" if input_tokens or output_tokens else "NA",
            "prediction_file": f"predictions/{method}_predictions_650.csv",
        })
    write_csv(OUT / "evaluation" / "additional_baseline_runtime_efficiency.csv", runtime_rows)

    full = {row["method"]: row for row in metrics if row["split"] == "full_expansion"}
    lines = [
        "# ESWA Comparative Baselines",
        "",
        "## Status",
        "",
        "These comparisons were specified and executed after the Expansion Gold freeze. Inference consumed the locked candidate queue and frozen Event Card v3.2, but Gold was read only by the evaluation step. They are supplementary post-Gold comparisons, not additions to the pre-Gold blind prediction snapshot.",
        "",
        "## Full Expansion Results",
        "",
        "| Method | N | HEM | Assignment Macro-F1 | NONE F1 | Linkable F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        row = full.get(method)
        if row:
            lines.append(f"| {method} | {row['n']} | {row['HEM']} | {row['assignment_macro_f1']} | {row['none_f1']} | {row['linkable_f1']} |")
    lines += [
        "",
        "## Reporting constraint",
        "",
        "Do not describe these figures as blind Expansion evaluations. The frozen BM25, BGE-small, cross-encoder, Full Cards, GA-HEL-S, and GA-HEL-G outputs remain the primary pre-Gold comparison family.",
    ]
    (OUT / "evaluation" / "additional_baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    all_files = sorted(path for path in OUT.rglob("*") if path.is_file() and path.name != "file_hashes.csv")
    hashes = [{"relative_path": str(path.relative_to(OUT)).replace("\\", "/"), "sha256": file_hash(path), "bytes": path.stat().st_size} for path in all_files]
    write_csv(OUT / "file_hashes.csv", hashes)
    manifest_path = OUT / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "complete_post_gold_supplementary"
    manifest["summary_generated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["runtime_summary"] = "evaluation/additional_baseline_runtime_efficiency.csv"
    manifest["report"] = "evaluation/additional_baseline_report.md"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUT / "evaluation" / "additional_baseline_report.md")


if __name__ == "__main__":
    main()
