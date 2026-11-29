from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


CODE_ROOT = Path("E:/blue_bird/download_data/code")
DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
LLM_ROOT = CODE_ROOT / "LLM"
OUTPUT_DIR = CODE_ROOT / "benchmark_shared" / "outputs" / "reliability_and_fusion"
RANDOM_SEED = 20260718
BOOTSTRAP_REPETITIONS = 10000
PERMUTATION_REPETITIONS = 10000

sys.path.append(str(CODE_ROOT))
sys.path.append(str(LLM_ROOT))

from benchmark_shared.benchmark_core import ASSIGNMENT_LABELS, load_benchmark_data  # noqa: E402
from LLM.llm_baseline_core import SYSTEM_PROMPT, build_prompt, compact_cards, read_raw_jsonl, validate_and_convert  # noqa: E402
from LLM.run_two_stage_structured import (  # noqa: E402
    STAGE1_SYSTEM,
    STAGE2_SYSTEM,
    build_stage1_prompt,
    build_stage2_prompt,
    compact_episode_atomic_cards,
    compact_storyline_episode_cards,
)


PRED_PATHS = {
    "bm25": CODE_ROOT / "bm25" / "outputs" / "predictions.csv",
    "bge_small": CODE_ROOT / "biencoder" / "outputs" / "predictions.csv",
    "cross_encoder": CODE_ROOT / "cross_encoder" / "outputs" / "predictions.csv",
    "llm_full_cards": LLM_ROOT / "direct_full_cards" / "outputs" / "predictions.csv",
    "llm_two_stage": LLM_ROOT / "two_stage_structured" / "outputs" / "predictions.csv",
    "llm_scope_gated_full_cards": LLM_ROOT / "scope_gated_full_cards" / "outputs" / "predictions.csv",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def hem_vector(df: pd.DataFrame) -> np.ndarray:
    story_col = "storyline_label" if "storyline_label" in df.columns else "gold_storyline_label"
    episode_col = "episode_label" if "episode_label" in df.columns else "gold_episode_label"
    atomic_col = "atomic_event_label" if "atomic_event_label" in df.columns else "gold_atomic_event_label"
    assignment_col = "assignment_level" if "assignment_level" in df.columns else "gold_assignment_level"
    return (
        df[story_col].eq(df["pred_storyline_label"])
        & df[episode_col].eq(df["pred_episode_label"])
        & df[atomic_col].eq(df["pred_atomic_event_label"])
        & df[assignment_col].eq(df["pred_assignment_level"])
    ).to_numpy(dtype=bool)


def evaluate_prediction_frame(df: pd.DataFrame, model_name: str) -> dict[str, Any]:
    hem = hem_vector(df)
    concrete_ep = df["episode_label"].astype(str).str.startswith("EP")
    episode_labels = sorted([x for x in df.loc[concrete_ep, "episode_label"].unique() if str(x).startswith("EP")])
    atomic_mask = df["assignment_level"].eq("atomic_exact")
    hard_mask = df["sample_stratum"].eq("B_hard_pool")
    multi_mask = df["assignment_level"].eq("multi_event")
    return {
        "model_name": model_name,
        "n_records": int(len(df)),
        "hierarchical_exact_match": float(hem.mean()),
        "assignment_macro_f1": float(
            f1_score(
                df["assignment_level"],
                df["pred_assignment_level"],
                labels=ASSIGNMENT_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "episode_macro_f1": float(
            f1_score(
                df.loc[concrete_ep, "episode_label"],
                df.loc[concrete_ep, "pred_episode_label"],
                labels=episode_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "atomic_final_accuracy_on_atomic_gold": float(
            df.loc[atomic_mask, "atomic_event_label"].eq(df.loc[atomic_mask, "pred_atomic_event_label"]).mean()
        )
        if atomic_mask.any()
        else 0.0,
        "none_detection_f1": float(
            f1_score(df["assignment_level"].eq("none"), df["pred_assignment_level"].eq("none"), zero_division=0)
        ),
        "hard_pool_hierarchical_exact_match": float(hem[hard_mask.to_numpy()].mean()) if hard_mask.any() else 0.0,
        "multi_event_recall": float(df.loc[multi_mask, "pred_assignment_level"].eq("multi_event").mean())
        if multi_mask.any()
        else 0.0,
        "label_matrix_violation_count": int(df.get("validation_errors", pd.Series([""] * len(df))).astype(str).ne("").sum()),
    }


def make_offline_multi_event_fusion(data) -> tuple[pd.DataFrame, dict[str, Any]]:
    scope = read_csv(PRED_PATHS["llm_scope_gated_full_cards"])
    two = read_csv(PRED_PATHS["llm_two_stage"]).set_index("sample_id")
    fused = scope.copy()
    override_mask = fused["sample_id"].map(two["pred_assignment_level"]).eq("multi_event")
    for col in ["pred_storyline_label", "pred_episode_label", "pred_atomic_event_label", "pred_assignment_level"]:
        fused.loc[override_mask, col] = fused.loc[override_mask, "sample_id"].map(two[col])
    fused["fusion_source"] = np.where(override_mask, "two_stage_multi_event_override", "scope_gated_full_cards")
    fused_rows = []
    for _, row in fused.iterrows():
        fused_rows.append(
            {
                "sample_id": row["sample_id"],
                "mode": "offline_scope_gated_full_cards_plus_two_stage_multi_event",
                "parse_ok": True,
                "parse_error": "",
                "prediction": {
                    "storyline_label": row["pred_storyline_label"],
                    "episode_label": row["pred_episode_label"],
                    "atomic_event_label": row["pred_atomic_event_label"],
                    "assignment_level": row["pred_assignment_level"],
                    "factuality_flag": str(row.get("pred_factuality_flag", "unclear") or "unclear"),
                    "confidence": str(row.get("confidence", "medium") or "medium"),
                    "reason": str(row["fusion_source"]),
                },
                "raw_response": json.dumps({"fusion_source": row["fusion_source"]}, ensure_ascii=False),
            }
        )
    output = LLM_ROOT / "offline_fusion_scope_full_plus_multievent" / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "raw_responses.jsonl"
    if raw_path.exists():
        raw_path.unlink()
    for row in fused_rows:
        with raw_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    validated, metrics = validate_and_convert(fused_rows, output, "llm_offline_scope_full_plus_two_stage_multievent")
    validated["fusion_source"] = fused["fusion_source"].to_numpy()
    validated.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    (output / "fusion_source_counts.csv").write_text(
        validated["fusion_source"].value_counts().to_csv(),
        encoding="utf-8",
    )
    report = ["# Offline Multi-event Fusion", "", "## Metrics"]
    report.extend([f"- {k}: {v}" for k, v in metrics.items()])
    report.extend(["", "## Override Counts"])
    for key, value in validated["fusion_source"].value_counts().items():
        report.append(f"- {key}: {value}")
    report.append("")
    report.append("This is an exploratory, post-hoc fusion using existing predictions; it should not be treated as an unbiased main result.")
    (output / "offline_fusion_report.md").write_text("\n".join(report), encoding="utf-8")
    return validated, metrics


def bootstrap_ci(values: np.ndarray, n_boot: int = BOOTSTRAP_REPETITIONS) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(values)
    samples = rng.integers(0, n, size=(n_boot, n))
    means = values[samples].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def exact_sign_p_two_sided(wins_b: int, wins_a: int) -> float:
    discordant = wins_b + wins_a
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(max(wins_b, wins_a), discordant + 1))
    return float(min(1.0, 2 * tail / (2**discordant)))


def paired_randomization_p(a: np.ndarray, b: np.ndarray, n_perm: int = PERMUTATION_REPETITIONS) -> float:
    diff = float(b.mean() - a.mean())
    unequal = np.flatnonzero(a != b)
    if len(unequal) == 0:
        return 1.0
    rng = np.random.default_rng(RANDOM_SEED)
    centered_a = a.astype(float).copy()
    centered_b = b.astype(float).copy()
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(unequal)) < 0.5
        aa = centered_a.copy()
        bb = centered_b.copy()
        idx = unequal[swap]
        aa[idx], bb[idx] = bb[idx], aa[idx].copy()
        if abs(bb.mean() - aa.mean()) >= abs(diff) - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def significance_analysis(fusion_pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = {name: read_csv(path) for name, path in PRED_PATHS.items()}
    frames["llm_offline_fusion"] = fusion_pred
    ci_rows = []
    for name, df in frames.items():
        vec = hem_vector(df).astype(float)
        lo, hi = bootstrap_ci(vec)
        ci_rows.append({"model": name, "HEM": float(vec.mean()), "HEM_CI95_low": lo, "HEM_CI95_high": hi})
    comparisons = [
        ("llm_full_cards", "llm_scope_gated_full_cards"),
        ("llm_full_cards", "llm_two_stage"),
        ("bm25", "llm_full_cards"),
        ("llm_two_stage", "llm_scope_gated_full_cards"),
        ("llm_scope_gated_full_cards", "llm_offline_fusion"),
    ]
    cmp_rows = []
    for a, b in comparisons:
        av = hem_vector(frames[a]).astype(float)
        bv = hem_vector(frames[b]).astype(float)
        diff = bv - av
        lo, hi = bootstrap_ci(diff)
        wins_b = int(((bv == 1) & (av == 0)).sum())
        wins_a = int(((av == 1) & (bv == 0)).sum())
        ties = int((av == bv).sum())
        cmp_rows.append(
            {
                "model_a": a,
                "model_b": b,
                "HEM_a": float(av.mean()),
                "HEM_b": float(bv.mean()),
                "diff_b_minus_a": float(diff.mean()),
                "diff_CI95_low": lo,
                "diff_CI95_high": hi,
                "CI_method": "paired bootstrap percentile over per-sample HEM differences",
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "wins_b_only": wins_b,
                "wins_a_only": wins_a,
                "ties": ties,
                "paired_randomization_p_two_sided": paired_randomization_p(av, bv),
                "randomization_method": "paired label-swap permutation over discordant exact-match outcomes",
                "permutation_repetitions": PERMUTATION_REPETITIONS,
                "exact_sign_p_two_sided": exact_sign_p_two_sided(wins_b, wins_a),
                "random_seed": RANDOM_SEED,
            }
        )
    return pd.DataFrame(ci_rows), pd.DataFrame(cmp_rows)


def approx_tokens(text: str) -> int:
    return int(math.ceil(len(str(text)) / 4))


def raw_output_stats(path: Path, raw_key: str = "raw_response") -> dict[str, float]:
    rows = read_raw_jsonl(path)
    lengths = [len(str(row.get(raw_key, ""))) for row in rows]
    return {
        "api_calls": len(rows),
        "avg_output_chars": float(np.mean(lengths)) if lengths else 0.0,
        "avg_output_tokens_approx": float(np.mean([math.ceil(x / 4) for x in lengths])) if lengths else 0.0,
    }


def cost_efficiency_analysis(data) -> pd.DataFrame:
    full_cards = compact_cards(data)
    stage1_cards = compact_storyline_episode_cards(data)
    stage1_rows = {row["sample_id"]: row["stage1"] for row in read_raw_jsonl(LLM_ROOT / "two_stage_structured" / "outputs" / "stage1_raw.jsonl")}

    full_inputs = []
    stage1_inputs = []
    stage2_inputs = []
    for _, row in data.gold.iterrows():
        post = row.to_dict()
        full_inputs.append("SYSTEM:\n" + SYSTEM_PROMPT + "\nUSER:\n" + build_prompt(post, full_cards, "direct_full_cards_zero_shot"))
        stage1_inputs.append("SYSTEM:\n" + STAGE1_SYSTEM + "\nUSER:\n" + build_stage1_prompt(post, stage1_cards))
        eid = stage1_rows[row["sample_id"]].get("episode_label", "")
        if str(eid).startswith("EP"):
            stage2_inputs.append("SYSTEM:\n" + STAGE2_SYSTEM + "\nUSER:\n" + build_stage2_prompt(post, compact_episode_atomic_cards(data, eid)))

    def input_stats(name: str, inputs: list[str], output_stats: dict[str, float], observed_runtime: str) -> dict[str, Any]:
        return {
            "configuration": name,
            "api_calls": output_stats["api_calls"],
            "avg_input_chars": float(np.mean([len(x) for x in inputs])) if inputs else 0.0,
            "avg_input_tokens_approx_char4": float(np.mean([approx_tokens(x) for x in inputs])) if inputs else 0.0,
            "total_input_tokens_approx_char4": float(np.sum([approx_tokens(x) for x in inputs])) if inputs else 0.0,
            "avg_output_chars": output_stats["avg_output_chars"],
            "avg_output_tokens_approx_char4": output_stats["avg_output_tokens_approx"],
            "observed_total_runtime": observed_runtime,
            "avg_latency_seconds": "not recorded",
            "token_count_note": "Approximate: char_count / 4. DeepSeek usage fields were not stored in earlier raw outputs.",
        }

    rows = []
    rows.append(
        input_stats(
            "Full Cards",
            full_inputs,
            raw_output_stats(LLM_ROOT / "direct_full_cards" / "outputs" / "raw_responses.jsonl"),
            "not recorded",
        )
    )
    stage1_out = raw_output_stats(LLM_ROOT / "two_stage_structured" / "outputs" / "stage1_raw.jsonl")
    stage2_out = raw_output_stats(LLM_ROOT / "two_stage_structured" / "outputs" / "stage2_raw.jsonl")
    rows.append(
        input_stats(
            "Two-stage Stage 1",
            stage1_inputs,
            stage1_out,
            "2026-07-18 16:00:04 to 16:05:48 approx from run logs/files",
        )
    )
    rows.append(
        input_stats(
            "Two-stage Stage 2",
            stage2_inputs,
            stage2_out,
            "2026-07-18 16:05:48 to 16:10:57 approx from output file timestamps",
        )
    )
    total_two_stage_outputs = {
        "api_calls": stage1_out["api_calls"] + stage2_out["api_calls"],
        "avg_output_chars": float(
            (
                stage1_out["avg_output_chars"] * stage1_out["api_calls"]
                + stage2_out["avg_output_chars"] * stage2_out["api_calls"]
            )
            / (stage1_out["api_calls"] + stage2_out["api_calls"])
        ),
        "avg_output_tokens_approx": float(
            (
                stage1_out["avg_output_tokens_approx"] * stage1_out["api_calls"]
                + stage2_out["avg_output_tokens_approx"] * stage2_out["api_calls"]
            )
            / (stage1_out["api_calls"] + stage2_out["api_calls"])
        ),
    }
    rows.append(
        input_stats(
            "Two-stage total",
            stage1_inputs + stage2_inputs,
            total_two_stage_outputs,
            "2026-07-18 16:00:04 to 16:10:57 approx from run logs/files",
        )
    )
    full_raw_by_id = {
        row["sample_id"]: row.get("raw_response", "")
        for row in read_raw_jsonl(LLM_ROOT / "direct_full_cards" / "outputs" / "raw_responses.jsonl")
    }
    stage1_raw_rows = read_raw_jsonl(LLM_ROOT / "two_stage_structured" / "outputs" / "stage1_raw.jsonl")
    stage1_raw_by_id = {row["sample_id"]: row.get("raw_response", "") for row in stage1_raw_rows}
    in_scope_ids = [sid for sid, row in stage1_rows.items() if row.get("in_scope") is not False]
    scope_outputs = [stage1_raw_by_id[sid] for sid in stage1_raw_by_id] + [full_raw_by_id[sid] for sid in in_scope_ids]
    scope_output_stats = {
        "api_calls": 200 + len(in_scope_ids),
        "avg_output_chars": float(np.mean([len(x) for x in scope_outputs])) if scope_outputs else 0.0,
        "avg_output_tokens_approx": float(np.mean([math.ceil(len(x) / 4) for x in scope_outputs])) if scope_outputs else 0.0,
    }
    rows.append(
        input_stats(
            "Scope-gated Full Cards online estimate",
            stage1_inputs + [full_inputs[i] for i, row in data.gold.reset_index().iterrows() if stage1_rows[row["sample_id"]].get("in_scope") is not False],
            scope_output_stats,
            "not run online; current result reuses existing Stage 1 and Full Cards predictions",
        )
    )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data(DATASET_ROOT)
    fusion_pred, fusion_metrics = make_offline_multi_event_fusion(data)
    ci_df, cmp_df = significance_analysis(fusion_pred)
    cost_df = cost_efficiency_analysis(data)

    ci_df.to_csv(OUTPUT_DIR / "hem_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    cmp_df.to_csv(OUTPUT_DIR / "paired_hem_significance.csv", index=False, encoding="utf-8-sig")
    cost_df.to_csv(OUTPUT_DIR / "cost_efficiency_audit.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "offline_fusion_metrics.json").write_text(json.dumps({"metrics": fusion_metrics}, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        "# Reliability and Fusion Analysis",
        "",
        "## Offline Fusion Metrics",
    ]
    report.extend([f"- {k}: {v}" for k, v in fusion_metrics.items()])
    report.extend(
        [
            "",
            "## Paired HEM Significance",
            cmp_df.to_string(index=False),
            "",
            "CI method: paired bootstrap percentile over per-sample HEM differences.",
            f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}.",
            "P-value method: paired label-swap randomization over discordant exact-match outcomes.",
            f"Permutation repetitions: {PERMUTATION_REPETITIONS}.",
            f"Random seed: {RANDOM_SEED}.",
            "For small discordant counts, the exact sign-test p-value is also reported.",
            "",
            "## Cost and Efficiency Note",
            "Latency and provider-side token usage were not logged for the earlier API runs. Token counts below are approximate char/4 estimates reconstructed from prompts and raw outputs.",
            cost_df.to_string(index=False),
            "",
            "The offline fusion is exploratory and post-hoc; use it as complementarity evidence, not as the primary unbiased method result.",
        ]
    )
    (OUTPUT_DIR / "reliability_and_fusion_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"fusion_metrics": fusion_metrics, "outputs": str(OUTPUT_DIR)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
