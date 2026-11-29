from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
GOLD_DIR = BASE / "28_expansion_clean_gold_annotation_v1_0" / "29_expansion_clean_gold_v1_0"
EVAL_DIR = BASE / "30_expansion_model_evaluation_v1_0"
PRED_DIR = BASE / "27_blind_predictions_v1_0" / "predictions"
EVENT_DIR = BASE / "14_event_card_v3_2_frozen"
OUT = BASE / "31_expansion_final_supplementary_analyses_v1_0"

METHODS = ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]
LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]
BOOTSTRAP_SEED = 2026072301
BOOTSTRAP_B = 10000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "n/a", "na", "null", "none"} else text


def norm_id(value: object) -> str:
    return clean(value)


def norm_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def norm_label(value: object) -> str:
    text = clean(value)
    return text if text in LABELS else text or "none"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def f1_for_label(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> float:
    tp = int(((y_true == label) & (y_pred == label)).sum())
    fp = int(((y_true != label) & (y_pred == label)).sum())
    fn = int(((y_true == label) & (y_pred != label)).sum())
    if tp == 0 and (fp > 0 or fn > 0):
        return 0.0
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean([f1_for_label(y_true, y_pred, label) for label in LABELS]))


def load_registry() -> dict:
    storylines = pd.read_csv(EVENT_DIR / "storylines_v3_2_frozen.csv")
    episodes = pd.read_csv(EVENT_DIR / "episodes_v3_2_frozen.csv")
    atomics = pd.read_csv(EVENT_DIR / "atomic_events_v3_2_frozen.csv")
    if "retained_as_target" in atomics.columns:
        atomics = atomics[atomics["retained_as_target"].map(norm_bool)].copy()
    return {
        "storylines": set(storylines["storyline_id"].astype(str)),
        "episodes": dict(zip(episodes["episode_id"].astype(str), episodes["storyline_id"].astype(str))),
        "atomics": dict(zip(atomics["atomic_event_id"].astype(str), atomics["episode_id"].astype(str))),
    }


def load_joined() -> pd.DataFrame:
    gold = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0.csv")
    gold = gold[gold["gold_eligibility"].astype(str).str.lower() == "include"].copy()
    gold["gold_label_norm"] = gold["gold_label"].map(norm_label)
    merged = gold.copy()

    for method in METHODS:
        pred_path = PRED_DIR / f"{method}_predictions_650.csv"
        pred = pd.read_csv(pred_path)
        pred_small = pred[
            [
                "clean_gold_candidate_id",
                "predicted_label",
                "predicted_storyline_ids",
                "predicted_episode_ids",
                "predicted_atomic_ids",
                "execution_status",
            ]
        ].rename(
            columns={
                "predicted_label": f"{method}_pred_label",
                "predicted_storyline_ids": f"{method}_pred_storyline",
                "predicted_episode_ids": f"{method}_pred_episode",
                "predicted_atomic_ids": f"{method}_pred_atomic",
                "execution_status": f"{method}_execution_status",
            }
        )
        pred_small[f"{method}_pred_label_norm"] = pred_small[f"{method}_pred_label"].map(norm_label)
        merged = merged.merge(pred_small, on="clean_gold_candidate_id", how="left", validate="one_to_one")

    return merged


def exact_match_series(df: pd.DataFrame, method: str) -> pd.Series:
    gold_label = df["gold_label_norm"]
    pred_label = df[f"{method}_pred_label_norm"]
    same_label = gold_label == pred_label
    same_story = df["gold_storyline_id"].map(norm_id) == df[f"{method}_pred_storyline"].map(norm_id)
    same_episode = df["gold_episode_id"].map(norm_id) == df[f"{method}_pred_episode"].map(norm_id)
    same_atomic = df["gold_atomic_id"].map(norm_id) == df[f"{method}_pred_atomic"].map(norm_id)
    return (
        ((gold_label == "none") & same_label)
        | ((gold_label == "storyline_only") & same_label & same_story)
        | ((gold_label == "episode_only") & same_label & same_story & same_episode)
        | ((gold_label == "atomic_exact") & same_label & same_story & same_episode & same_atomic)
    )


def metric_value(df: pd.DataFrame, method: str, metric: str) -> float:
    if len(df) == 0:
        return float("nan")
    if metric == "HEM":
        return float(exact_match_series(df, method).mean())
    y_true = df["gold_label_norm"].to_numpy()
    y_pred = df[f"{method}_pred_label_norm"].to_numpy()
    if metric == "assignment_macro_f1":
        return macro_f1(y_true, y_pred)
    if metric == "none_f1":
        return f1_for_label(y_true, y_pred, "none")
    raise ValueError(metric)


def paired_bootstrap(df: pd.DataFrame, method_a: str, method_b: str, metric: str, split: str) -> dict:
    work = df[df["is_hard_pool_source"].map(norm_bool)].copy() if split == "hard_pool" else df.copy()
    metric_inner = "HEM" if metric == "hard_HEM" else metric
    n = len(work)
    rng = np.random.default_rng(BOOTSTRAP_SEED + sum(ord(c) for c in f"{method_a}:{method_b}:{metric}:{split}"))

    if metric_inner == "HEM":
        a_values = exact_match_series(work, method_a).astype(float).to_numpy()
        b_values = exact_match_series(work, method_b).astype(float).to_numpy()

        def scorer(values: np.ndarray, idx: np.ndarray | None = None) -> float:
            return float(values.mean() if idx is None else values[idx].mean())

        observed_a = scorer(a_values)
        observed_b = scorer(b_values)
        diffs = np.empty(BOOTSTRAP_B, dtype=float)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            diffs[i] = scorer(a_values, idx) - scorer(b_values, idx)
    else:
        y_true = work["gold_label_norm"].to_numpy()
        y_pred_a = work[f"{method_a}_pred_label_norm"].to_numpy()
        y_pred_b = work[f"{method_b}_pred_label_norm"].to_numpy()

        if metric_inner == "assignment_macro_f1":
            metric_fn: Callable[[np.ndarray, np.ndarray], float] = macro_f1
        elif metric_inner == "none_f1":
            metric_fn = lambda t, p: f1_for_label(t, p, "none")
        else:
            raise ValueError(metric_inner)

        observed_a = metric_fn(y_true, y_pred_a)
        observed_b = metric_fn(y_true, y_pred_b)
        diffs = np.empty(BOOTSTRAP_B, dtype=float)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            diffs[i] = metric_fn(y_true[idx], y_pred_a[idx]) - metric_fn(y_true[idx], y_pred_b[idx])

    observed_diff = observed_a - observed_b

    low, high = np.percentile(diffs, [2.5, 97.5])
    if observed_diff >= 0:
        p = 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    else:
        p = 2 * min(float((diffs >= 0).mean()), float((diffs <= 0).mean()))
    p = min(1.0, p)
    return {
        "split": split,
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "n": n,
        "method_a_value": round(observed_a, 6),
        "method_b_value": round(observed_b, 6),
        "diff_a_minus_b": round(observed_diff, 6),
        "bootstrap_ci_low": round(float(low), 6),
        "bootstrap_ci_high": round(float(high), 6),
        "bootstrap_p_two_sided_approx": round(p, 6),
        "bootstrap_repetitions": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def storyline_breakdown(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for pool_id, group in df.groupby("pool_storyline_id", dropna=False):
        for method in METHODS:
            rows.append(
                {
                    "pool_storyline_id": clean(pool_id) or "UNKNOWN",
                    "method": method,
                    "n": len(group),
                    "HEM": round(metric_value(group, method, "HEM"), 6),
                    "assignment_macro_f1": round(metric_value(group, method, "assignment_macro_f1"), 6),
                    "none_f1": round(metric_value(group, method, "none_f1"), 6),
                    "gold_none_n": int((group["gold_label_norm"] == "none").sum()),
                    "gold_atomic_n": int((group["gold_label_norm"] == "atomic_exact").sum()),
                    "gold_episode_n": int((group["gold_label_norm"] == "episode_only").sum()),
                    "gold_storyline_n": int((group["gold_label_norm"] == "storyline_only").sum()),
                }
            )
    return rows


def structural_validity(df: pd.DataFrame) -> list[dict]:
    reg = load_registry()
    rows: list[dict] = []
    for method in METHODS:
        matrix_bad_n = 0
        non_core_label_n = 0
        path_bad_n = 0
        hierarchy_bad_n = 0
        examples: list[str] = []
        for _, row in df.iterrows():
            label = norm_label(row[f"{method}_pred_label"])
            sid = norm_id(row[f"{method}_pred_storyline"])
            eid = norm_id(row[f"{method}_pred_episode"])
            aid = norm_id(row[f"{method}_pred_atomic"])
            matrix_bad = False
            path_bad = False
            hierarchy_bad = False

            if label == "none":
                matrix_bad = bool(sid or eid or aid)
            elif label == "storyline_only":
                matrix_bad = not sid or bool(eid or aid)
                path_bad = bool(sid and sid not in reg["storylines"])
            elif label == "episode_only":
                matrix_bad = not sid or not eid or bool(aid)
                path_bad = bool((sid and sid not in reg["storylines"]) or (eid and eid not in reg["episodes"]))
                hierarchy_bad = bool(sid and eid and reg["episodes"].get(eid) != sid)
            elif label == "atomic_exact":
                matrix_bad = not sid or not eid or not aid
                path_bad = bool(
                    (sid and sid not in reg["storylines"])
                    or (eid and eid not in reg["episodes"])
                    or (aid and aid not in reg["atomics"])
                )
                hierarchy_bad = bool(
                    (sid and eid and reg["episodes"].get(eid) != sid)
                    or (eid and aid and reg["atomics"].get(aid) != eid)
                )
            else:
                non_core_label_n += 1
                matrix_bad = True

            matrix_bad_n += int(matrix_bad)
            path_bad_n += int(path_bad)
            hierarchy_bad_n += int(hierarchy_bad)
            if (matrix_bad or path_bad or hierarchy_bad) and len(examples) < 10:
                examples.append(str(row["clean_gold_candidate_id"]))

        rows.append(
            {
                "method": method,
                "n": len(df),
                "non_core_label_count": non_core_label_n,
                "non_core_label_rate": round(non_core_label_n / len(df), 6),
                "matrix_violation_count": matrix_bad_n,
                "matrix_violation_rate": round(matrix_bad_n / len(df), 6),
                "invalid_path_count": path_bad_n,
                "invalid_path_rate": round(path_bad_n / len(df), 6),
                "hierarchy_violation_count": hierarchy_bad_n,
                "hierarchy_violation_rate": round(hierarchy_bad_n / len(df), 6),
                "example_candidate_ids": "|".join(examples),
            }
        )
    return rows


def full_vs_audited_sensitivity() -> list[dict]:
    metrics = pd.read_csv(EVAL_DIR / "expansion_evaluation_metrics_v1_0.csv")
    full = metrics[metrics["split"] == "full_expansion"].set_index("method")
    audited = metrics[metrics["split"] == "audited_subset"].set_index("method")
    rows: list[dict] = []
    for method in METHODS:
        rows.append(
            {
                "method": method,
                "full_HEM": float(full.loc[method, "HEM"]),
                "audited_HEM": float(audited.loc[method, "HEM"]),
                "HEM_delta_audited_minus_full": round(float(audited.loc[method, "HEM"]) - float(full.loc[method, "HEM"]), 6),
                "full_assignment_macro_f1": float(full.loc[method, "assignment_macro_f1"]),
                "audited_assignment_macro_f1": float(audited.loc[method, "assignment_macro_f1"]),
                "full_none_f1": float(full.loc[method, "none_f1"]),
                "audited_none_f1": float(audited.loc[method, "none_f1"]),
            }
        )
    return rows


def make_report(boot: list[dict], story: list[dict], structure: list[dict], sensitivity: list[dict]) -> str:
    boot_df = pd.DataFrame(boot)
    story_df = pd.DataFrame(story)
    struct_df = pd.DataFrame(structure)
    sens_df = pd.DataFrame(sensitivity)

    report = "# Expansion Final Supplementary Analyses v1.0\n\n"
    report += "This analysis reads frozen Expansion Gold v1.0 and frozen blind predictions v1.0 only. No labels, prompts, thresholds, predictions, Event Cards, or methods were modified.\n\n"
    report += "## Paired Bootstrap\n\n"
    report += boot_df.to_markdown(index=False)
    report += "\n\nInterpretation note: bootstrap intervals are descriptive paired resampling intervals on the frozen Expansion set. They should not be used to tune methods or relabel samples.\n\n"
    report += "## Structural Validity\n\n"
    report += struct_df.to_markdown(index=False)
    report += "\n\n## Full vs Audited Sensitivity\n\n"
    report += sens_df.to_markdown(index=False)
    report += "\n\n## Storyline-Wise Breakdown\n\n"
    report += story_df.to_markdown(index=False)
    report += "\n\n## Claim Boundary\n\n"
    report += (
        "- GA-HEL-G should be described as matching Full Cards on Expansion exact matching while improving NONE F1 and Hard Pool HEM slightly.\n"
        "- The strong Pilot claim that scope gating substantially improves hard-case robustness should be restricted to Pilot; Expansion shows weaker transfer.\n"
        "- GA-HEL-S remains useful as a structured decoder, but it does not outperform Full Cards or GA-HEL-G on Expansion HEM.\n"
        "- Expansion annotation reliability must report the raw dual-review disagreement and expert adjudication rate; adjudicated Gold is a controlled evaluation resource, not evidence that independent fine-grained annotation is easy.\n"
    )
    return report


def write_hashes_and_manifest() -> None:
    hash_rows: list[dict] = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"supplementary_file_hashes.csv", "supplementary_manifest.json"}:
            hash_rows.append(
                {
                    "relative_path": str(path.relative_to(OUT)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    write_csv(OUT / "supplementary_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    manifest = {
        "version": "expansion_final_supplementary_analyses_v1.0",
        "status": "computed_after_gold_and_prediction_freeze",
        "created_at": now_iso(),
        "bootstrap_repetitions": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "inputs": {
            "artifact_root": "E:/blue_bird/download_data/[dataset_root]/annotation/event_cards_expansion_draft",
            "dataset_root_name": "non_ascii_dataset_root",
            "gold_dir": "28_expansion_clean_gold_annotation_v1_0/29_expansion_clean_gold_v1_0",
            "prediction_dir": "27_blind_predictions_v1_0/predictions",
            "evaluation_dir": "30_expansion_model_evaluation_v1_0",
            "event_card_dir": "14_event_card_v3_2_frozen",
        },
        "file_hashes_sha256": sha256_file(OUT / "supplementary_file_hashes.csv"),
    }
    (OUT / "supplementary_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_joined()
    audited = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0_audited_subset.csv")
    audited_ids = set(audited["clean_gold_candidate_id"].astype(str))
    audited_df = df[df["clean_gold_candidate_id"].astype(str).isin(audited_ids)].copy()

    jobs = [
        ("gahel_g", "full_cards_llm", "HEM", "full_expansion"),
        ("gahel_g", "full_cards_llm", "assignment_macro_f1", "full_expansion"),
        ("gahel_g", "full_cards_llm", "none_f1", "full_expansion"),
        ("gahel_g", "full_cards_llm", "hard_HEM", "hard_pool"),
        ("gahel_s", "full_cards_llm", "none_f1", "full_expansion"),
        ("gahel_s", "full_cards_llm", "HEM", "full_expansion"),
        ("gahel_g", "full_cards_llm", "HEM", "audited_subset"),
        ("gahel_s", "full_cards_llm", "HEM", "audited_subset"),
    ]
    boot_rows = []
    for method_a, method_b, metric, split in jobs:
        target = audited_df if split == "audited_subset" else df
        boot_rows.append(paired_bootstrap(target, method_a, method_b, metric, split))

    story_rows = storyline_breakdown(df)
    structure_rows = structural_validity(df)
    sensitivity_rows = full_vs_audited_sensitivity()

    write_csv(OUT / "paired_bootstrap_comparisons_v1_0.csv", boot_rows, list(boot_rows[0].keys()))
    write_csv(OUT / "storyline_wise_metrics_v1_0.csv", story_rows, list(story_rows[0].keys()))
    write_csv(OUT / "structural_validity_v1_0.csv", structure_rows, list(structure_rows[0].keys()))
    write_csv(OUT / "full_vs_audited_sensitivity_v1_0.csv", sensitivity_rows, list(sensitivity_rows[0].keys()))

    report = make_report(boot_rows, story_rows, structure_rows, sensitivity_rows)
    (OUT / "expansion_final_supplementary_report_v1_0.md").write_text(report, encoding="utf-8")
    write_hashes_and_manifest()
    print(report)


if __name__ == "__main__":
    main()
