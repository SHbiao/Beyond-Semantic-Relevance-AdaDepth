from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
LLM_ROOT = CODE_ROOT / "LLM"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs" / "pilot_experiment_v1.0"
FREEZE_VERSION = "pilot_experiment_v1.0"
RANDOM_SEED = 20260718

sys.path.append(str(CODE_ROOT))
sys.path.append(str(LLM_ROOT))

from LLM.llm_baseline_core import POLICY_TEXT, SYSTEM_PROMPT  # noqa: E402
from LLM.run_two_stage_structured import (  # noqa: E402
    STAGE1_POLICY,
    STAGE1_SYSTEM,
    STAGE2_POLICY,
    STAGE2_SYSTEM,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path, role: str) -> dict[str, Any]:
    stat = path.stat()
    return {
        "role": role,
        "path": str(path),
        "size_bytes": stat.st_size,
        "last_write_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "sha256": sha256_file(path),
    }


def existing(paths: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    return [(role, path) for role, path in paths if path.exists()]


def selected_files() -> list[tuple[str, Path]]:
    dataset_files = [
        ("dataset_gold", DATASET_ROOT / "annotation" / "gold" / name)
        for name in ["pilot_gold_v1.0.csv", "pilot_gold_v1.0.jsonl", "pilot_gold_v1.0.xlsx"]
    ]
    event_files = [
        ("event_cards", DATASET_ROOT / "event_cards" / name)
        for name in [
            "storylines.csv",
            "storylines.jsonl",
            "episodes.csv",
            "episodes.jsonl",
            "atomic_events.csv",
            "atomic_events.jsonl",
            "sources.csv",
            "sources.jsonl",
            "event_card_version.json",
            "event_cards_reference.xlsx",
        ]
    ]
    code_files = [
        ("code", CODE_ROOT / "benchmark_shared" / name)
        for name in [
            "benchmark_core.py",
            "summarize_baselines.py",
            "unified_error_analysis.py",
            "paper_level_analysis.py",
            "reliability_and_fusion_analysis.py",
            "freeze_pilot_experiment.py",
        ]
    ]
    code_files += [
        ("code", CODE_ROOT / "bm25" / "run_bm25.py"),
        ("code", CODE_ROOT / "biencoder" / "run_biencoder.py"),
        ("code", CODE_ROOT / "cross_encoder" / "run_cross_encoder.py"),
    ]
    code_files += [
        ("llm_code", LLM_ROOT / name)
        for name in [
            "llm_baseline_core.py",
            "run_direct_full_cards.py",
            "run_bm25_top5_llm.py",
            "run_bm25_top5_global_context.py",
            "run_full_cards_ablation.py",
            "run_two_stage_structured.py",
            "run_scope_gated_full_cards.py",
            "analyze_ablation_details.py",
            "summarize_llm.py",
            "summarize_ablation.py",
        ]
    ]
    result_files = []
    result_dirs = [
        ("bm25_result", CODE_ROOT / "bm25" / "outputs"),
        ("bge_result", CODE_ROOT / "biencoder" / "outputs"),
        ("cross_encoder_result", CODE_ROOT / "cross_encoder" / "outputs"),
        ("llm_full_cards_result", LLM_ROOT / "direct_full_cards" / "outputs"),
        ("llm_top5_result", LLM_ROOT / "bm25_top5_decision" / "outputs"),
        ("llm_top5_global_result", LLM_ROOT / "bm25_top5_global_context" / "outputs"),
        ("llm_two_stage_result", LLM_ROOT / "two_stage_structured" / "outputs"),
        ("llm_scope_gated_result", LLM_ROOT / "scope_gated_full_cards" / "outputs"),
        ("llm_offline_fusion_result", LLM_ROOT / "offline_fusion_scope_full_plus_multievent" / "outputs"),
        ("llm_ablation_summary", LLM_ROOT / "full_cards_ablation" / "outputs"),
        ("llm_summary", LLM_ROOT / "outputs"),
        ("unified_error_analysis", CODE_ROOT / "benchmark_shared" / "outputs" / "unified_error_analysis"),
        ("paper_level_analysis", CODE_ROOT / "benchmark_shared" / "outputs" / "paper_level_analysis"),
        ("reliability_and_fusion", CODE_ROOT / "benchmark_shared" / "outputs" / "reliability_and_fusion"),
    ]
    for role, directory in result_dirs:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*")):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl", ".md", ".xlsx", ".npy"}:
                result_files.append((role, path))
    ablation_variants = ["wo_anchor", "wo_open_set", "wo_hierarchy", "wo_multi_event"]
    for variant in ablation_variants:
        directory = LLM_ROOT / "full_cards_ablation" / variant / "outputs"
        if directory.exists():
            for path in sorted(directory.glob("*")):
                if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl"}:
                    result_files.append((f"llm_ablation_{variant}", path))
    return existing(dataset_files + event_files + code_files + result_files)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def make_main_results() -> pd.DataFrame:
    source = CODE_ROOT / "benchmark_shared" / "outputs" / "paper_level_analysis" / "model_comparison_key_metrics.csv"
    df = read_csv(source)
    method_map = {
        "bm25": "BM25",
        "bge_small": "BGE-small",
        "cross_encoder": "Cross-encoder",
        "llm_full_cards": "LLM Full Cards",
        "llm_two_stage": "GA-HEL-S",
        "llm_scope_gated_full_cards": "GA-HEL-G",
    }
    df = df[df["model"].isin(method_map)].copy()
    df["method_display_name"] = df["model"].map(method_map)
    df["result_role"] = df["model"].map(
        {
            "llm_two_stage": "structured_method",
            "llm_scope_gated_full_cards": "performance_method",
            "llm_full_cards": "strong_llm_baseline",
            "bm25": "lexical_baseline",
            "bge_small": "bi_encoder_baseline",
            "cross_encoder": "cross_encoder_baseline",
        }
    )
    return df[
        [
            "method_display_name",
            "model",
            "result_role",
            "HEM",
            "Assignment_Macro_F1",
            "Episode_Macro_F1",
            "Atomic_Accuracy_or_R@1",
            "NONE_F1",
            "Hard_Pool_HEM",
            "Multi_Event_Recall",
            "Matrix_Violations",
        ]
    ]


def make_exploratory_results() -> pd.DataFrame:
    metrics_path = CODE_ROOT / "benchmark_shared" / "outputs" / "reliability_and_fusion" / "offline_fusion_metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    return pd.DataFrame(
        [
            {
                "method_display_name": "Exploratory Offline Fusion",
                "model": metrics["model_name"],
                "result_role": "exploratory_post_hoc_fusion",
                "HEM": metrics["hierarchical_exact_match"],
                "Assignment_Macro_F1": metrics["assignment_macro_f1"],
                "Episode_Macro_F1": metrics["episode_macro_f1"],
                "Atomic_Accuracy_or_R@1": metrics["atomic_final_accuracy_on_atomic_gold"],
                "NONE_F1": metrics["none_detection_f1"],
                "Hard_Pool_HEM": metrics["hard_pool_hierarchical_exact_match"],
                "Multi_Event_Recall": metrics["multi_event_recall"],
                "Matrix_Violations": metrics["label_matrix_violation_count"],
                "reporting_note": "Exploratory post-hoc fusion; not an unbiased main result.",
            }
        ]
    )


def prompt_snapshot() -> str:
    return "\n\n".join(
        [
            "# Prompt Snapshot",
            "## One-shot Full Cards System Prompt",
            f"```text\n{SYSTEM_PROMPT}\n```",
            "## Policy v0.4",
            f"```text\n{POLICY_TEXT}\n```",
            "## Two-stage Stage 1 System Prompt",
            f"```text\n{STAGE1_SYSTEM}\n```",
            "## Two-stage Stage 1 Policy",
            f"```text\n{STAGE1_POLICY}\n```",
            "## Two-stage Stage 2 System Prompt",
            f"```text\n{STAGE2_SYSTEM}\n```",
            "## Two-stage Stage 2 Policy",
            f"```text\n{STAGE2_POLICY}\n```",
        ]
    )


def audit_old_bm25_mentions() -> pd.DataFrame:
    scan_roots = [
        CODE_ROOT / "benchmark_shared" / "outputs",
        LLM_ROOT / "outputs",
        LLM_ROOT / "full_cards_ablation" / "outputs",
    ]
    rows = []
    patterns = [re.compile(r"\b0\.410\b"), re.compile(r"BM25.{0,80}0\.410", flags=re.I | re.S)]
    for root in scan_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if OUTPUT_DIR in path.parents:
                continue
            if not path.is_file() or path.suffix.lower() not in {".md", ".csv", ".json", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                for match in pat.finditer(text):
                    start = max(0, match.start() - 80)
                    end = min(len(text), match.end() + 80)
                    rows.append(
                        {
                            "path": str(path),
                            "pattern": pat.pattern,
                            "context": text[start:end].replace("\n", "\\n"),
                        }
                    )
    return pd.DataFrame(rows)


def write_hashes(records: list[dict[str, Any]]) -> None:
    with (OUTPUT_DIR / "file_hashes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["role", "path", "size_bytes", "last_write_time", "sha256"])
        writer.writeheader()
        writer.writerows(records)
    (OUTPUT_DIR / "file_hashes.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def write_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = {
        "freeze_version": FREEZE_VERSION,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "dataset_root": str(DATASET_ROOT),
        "code_root": str(CODE_ROOT),
        "event_card_version": "v0.1-pilot",
        "pilot_gold_version": "pilot_gold_v1.0",
        "policy_version": "v0.4",
        "random_seed": RANDOM_SEED,
        "llm_provider": "DeepSeek",
        "requested_model_name": "deepseek-chat",
        "observed_model_name_from_smoke_test": "deepseek-v4-flash",
        "primary_methods": {
            "GA-HEL-G": "Scope gate -> Full-card global reasoning -> Hierarchy validation",
            "GA-HEL-S": "Scope gate -> Global Episode routing -> Episode-local Atomic assessment -> Anchor-count decoding",
        },
        "exploratory_variant": {
            "name": "Offline Fusion",
            "description": "Scope-gated Full Cards plus Two-stage multi_event override; post-hoc exploratory result only.",
        },
        "metric_scope": {
            "HEM": "Storyline, Episode, Atomic Event, and assignment_level all match.",
            "Episode_Macro_F1": "Fixed six-Episode label scope on Gold samples with concrete Episode labels.",
            "Atomic_Accuracy_or_R@1": "Atomic final accuracy for LLM methods; Atomic Recall@1 for retrieval baselines.",
            "Multi_Event_Recall": "Recall over Gold multi_event samples.",
        },
        "statistical_methods": {
            "CI_method": "paired bootstrap percentile over per-sample HEM differences",
            "bootstrap_repetitions": 10000,
            "p_value_method": "paired label-swap randomization over discordant exact-match outcomes",
            "permutation_repetitions": 10000,
            "exact_sign_test": "reported for small discordant counts",
            "random_seed": RANDOM_SEED,
        },
        "bm25_final_value": {
            "HEM": 0.400,
            "source": str(CODE_ROOT / "bm25" / "outputs" / "metrics.json"),
            "cross_check": str(CODE_ROOT / "bm25" / "outputs" / "predictions.csv"),
        },
        "reporting_guardrails": [
            "Offline Fusion is exploratory and should not be used as the unbiased main result.",
            "Do not continue adapting prompts or fusion rules on the 200 Pilot samples after this freeze.",
            "Cost token counts are char/4 approximations because provider-side usage metadata were unavailable.",
            "Latency is not reported as a controlled measurement.",
        ],
        "file_count": len(records),
        "file_hashes_sha256": sha256_file(OUTPUT_DIR / "file_hashes.csv") if (OUTPUT_DIR / "file_hashes.csv").exists() else None,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
        },
    }
    (OUTPUT_DIR / "pilot_experiment_v1.0_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def write_report(manifest: dict[str, Any], main: pd.DataFrame, exploratory: pd.DataFrame, audit: pd.DataFrame) -> None:
    def markdown_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows._"
        columns = list(df.columns)
        out = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        for _, row in df.iterrows():
            out.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
        return "\n".join(out)

    lines = [
        "# Pilot Experiment v1.0 Freeze Report",
        "",
        f"- Freeze version: `{FREEZE_VERSION}`",
        f"- Frozen at: `{manifest['frozen_at']}`",
        "- Event Card: `v0.1-pilot`",
        "- Pilot Gold: `pilot_gold_v1.0`",
        "- Policy: `v0.4`",
        "- Random seed: `20260718`",
        "- Requested LLM model: `deepseek-chat`",
        "- Observed returned model in smoke test: `deepseek-v4-flash`",
        "",
        "## Main Results",
        markdown_table(main),
        "",
        "## Exploratory Result",
        markdown_table(exploratory),
        "",
        "## Final Method Positioning",
        "- `GA-HEL-G`: performance method, strongest unbiased HEM in Pilot.",
        "- `GA-HEL-S`: structured method, stronger granularity balance and multi-event recognition.",
        "- Offline Fusion: exploratory complementarity evidence only.",
        "",
        "## BM25 Value Audit",
        "- Final BM25 HEM is `0.400`, sourced from `bm25/outputs/metrics.json` and cross-checked against `bm25/outputs/predictions.csv`.",
        f"- Narrow report-level `0.410` audit hits: `{len(audit)}`.",
        "",
        "## Freeze Rule",
        "This Pilot is now treated as a development set. Do not modify prompts, decoding rules, thresholds, or fusion logic based on these 200 samples without creating a new version.",
    ]
    (OUTPUT_DIR / "pilot_experiment_v1.0_freeze_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = [file_record(path, role) for role, path in selected_files()]
    write_hashes(records)
    main_results = make_main_results()
    exploratory = make_exploratory_results()
    old_bm25_audit = audit_old_bm25_mentions()

    main_results.to_csv(OUTPUT_DIR / "main_results_v1.0.csv", index=False, encoding="utf-8-sig")
    exploratory.to_csv(OUTPUT_DIR / "exploratory_results_v1.0.csv", index=False, encoding="utf-8-sig")
    old_bm25_audit.to_csv(OUTPUT_DIR / "old_bm25_0410_audit.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "prompt_snapshot_v1.0.md").write_text(prompt_snapshot(), encoding="utf-8")

    # Recompute hash file after writing generated freeze outputs, then manifest.
    generated = [
        ("freeze_output", OUTPUT_DIR / name)
        for name in [
            "main_results_v1.0.csv",
            "exploratory_results_v1.0.csv",
            "old_bm25_0410_audit.csv",
            "prompt_snapshot_v1.0.md",
        ]
    ]
    all_records = records + [file_record(path, role) for role, path in generated if path.exists()]
    write_hashes(all_records)
    manifest = write_manifest(all_records)
    write_report(manifest, main_results, exploratory, old_bm25_audit)

    final_generated = [
        ("freeze_output", OUTPUT_DIR / "pilot_experiment_v1.0_manifest.json"),
        ("freeze_output", OUTPUT_DIR / "pilot_experiment_v1.0_freeze_report.md"),
    ]
    all_records += [file_record(path, role) for role, path in final_generated if path.exists()]
    write_hashes(all_records)
    manifest = write_manifest(all_records)
    write_report(manifest, main_results, exploratory, old_bm25_audit)
    print(json.dumps({"output_dir": str(OUTPUT_DIR), "file_count": len(all_records), "old_bm25_0410_hits": len(old_bm25_audit)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
