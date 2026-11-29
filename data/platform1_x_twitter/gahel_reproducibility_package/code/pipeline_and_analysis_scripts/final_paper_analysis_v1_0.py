from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kendalltau, spearmanr


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
PILOT_CODE = Path(r"E:\blue_bird\download_data\code")
OUT = BASE / "35_final_paper_analysis_v1_0"

EVAL_DIR = BASE / "30_expansion_model_evaluation_v1_0"
PRED_DIR = BASE / "27_blind_predictions_v1_0" / "predictions"
GOLD_DIR = BASE / "28_expansion_clean_gold_annotation_v1_0" / "29_expansion_clean_gold_v1_0"
ANNOT_DIR = BASE / "28_expansion_clean_gold_annotation_v1_0"
CORRECTED_DIR = ANNOT_DIR / "checkpoint_500_analysis" / "corrected_checkpoint_v1_0"
FUSION_DIR = BASE / "32_fusion_complementarity_analysis_v1_0"
ERROR_MODE_DIR = BASE / "33_fusion_error_mode_decomposition_v1_0"
OOF_RULE_DIR = BASE / "34_fusion_oof_rule_search_v1_0"
STRUCT_DIR = BASE / "31_expansion_final_supplementary_analyses_v1_0"

METHODS = ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]
METHOD_LABELS = {
    "bm25": "BM25",
    "bge": "BGE-small",
    "cross_encoder": "Cross-encoder",
    "full_cards_llm": "Full Cards",
    "gahel_s": "GA-HEL-S",
    "gahel_g": "GA-HEL-G",
}
LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]
BOOTSTRAP_B = 10000
SEED = 202607227


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(v: object) -> str:
    if v is None or pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"nan", "n/a", "na", "none", "null"} else s


def norm_label(v: object) -> str:
    s = clean(v)
    if s in LABELS:
        return s
    if s in {"multi_event", "ambiguous"}:
        return s
    return s or "none"


def boolish(v: object) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


def na(v: object) -> object:
    if v is None:
        return "NA"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "NA"
    if v == "":
        return "NA"
    return v


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: na(row.get(c, "")) for c in columns})


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def f1_for_label(y_true: np.ndarray | list[str], y_pred: np.ndarray | list[str], label: str) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_true == label) & (y_pred == label)).sum())
    fp = int(((y_true != label) & (y_pred == label)).sum())
    fn = int(((y_true == label) & (y_pred != label)).sum())
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def macro_f1(y_true: np.ndarray | list[str], y_pred: np.ndarray | list[str]) -> float:
    return float(np.mean([f1_for_label(y_true, y_pred, label) for label in LABELS]))


def binary_f1(y_true: Iterable[bool], y_pred: Iterable[bool]) -> float:
    y_true = np.asarray(list(y_true), dtype=bool)
    y_pred = np.asarray(list(y_pred), dtype=bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def exact_match_row(row: pd.Series, pred_prefix: str = "predicted") -> bool:
    gl = norm_label(row["gold_label"])
    pl = norm_label(row[f"{pred_prefix}_label"])
    if gl != pl:
        return False
    if gl == "none":
        return True
    if clean(row["gold_storyline_id"]) != clean(row[f"{pred_prefix}_storyline_ids"]):
        return False
    if gl in {"episode_only", "atomic_exact"} and clean(row["gold_episode_id"]) != clean(row[f"{pred_prefix}_episode_ids"]):
        return False
    if gl == "atomic_exact" and clean(row["gold_atomic_id"]) != clean(row[f"{pred_prefix}_atomic_ids"]):
        return False
    return True


def path_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gold_label_norm"] = df["gold_label"].map(norm_label)
    df["pred_label_norm"] = df["predicted_label"].map(norm_label)
    df["hem"] = df.apply(exact_match_row, axis=1)
    df["gold_linkable"] = df["gold_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"])
    df["pred_linkable"] = df["pred_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"])
    df["storyline_match_if_gold_linkable"] = df.apply(
        lambda r: clean(r["gold_storyline_id"]) == clean(r["predicted_storyline_ids"]) if r["gold_linkable"] else False,
        axis=1,
    )
    df["episode_match_if_gold_episode_known"] = df.apply(
        lambda r: clean(r["gold_episode_id"]) == clean(r["predicted_episode_ids"]) if r["gold_label_norm"] in {"episode_only", "atomic_exact"} else False,
        axis=1,
    )
    df["atomic_match_if_gold_atomic"] = df.apply(
        lambda r: clean(r["gold_atomic_id"]) == clean(r["predicted_atomic_ids"]) if r["gold_label_norm"] == "atomic_exact" else False,
        axis=1,
    )
    return df


def metrics_for_joined(df: pd.DataFrame) -> dict:
    df = path_flags(df)
    y_true = df["gold_label_norm"].to_numpy()
    y_pred = df["pred_label_norm"].to_numpy()
    gold_linkable = df[df["gold_linkable"]]
    gold_episode = df[df["gold_label_norm"].isin(["episode_only", "atomic_exact"])]
    gold_atomic = df[df["gold_label_norm"] == "atomic_exact"]
    return {
        "n": len(df),
        "HEM": float(df["hem"].mean()) if len(df) else np.nan,
        "Assignment_Macro_F1": macro_f1(y_true, y_pred) if len(df) else np.nan,
        "NONE_F1": f1_for_label(y_true, y_pred, "none") if len(df) else np.nan,
        "Linkable_F1": binary_f1(df["gold_linkable"], df["pred_linkable"]) if len(df) else np.nan,
        "Storyline_Accuracy": float(gold_linkable["storyline_match_if_gold_linkable"].mean()) if len(gold_linkable) else np.nan,
        "Episode_Accuracy": float(gold_episode["episode_match_if_gold_episode_known"].mean()) if len(gold_episode) else np.nan,
        "Atomic_Accuracy": float(gold_atomic["atomic_match_if_gold_atomic"].mean()) if len(gold_atomic) else np.nan,
    }


def load_joined(method: str, split: str = "full_expansion") -> pd.DataFrame:
    suffix = "audited_subset" if split == "audited_subset" else "full_expansion"
    return pd.read_csv(EVAL_DIR / f"{method}_joined_{suffix}.csv")


def metric_value(df: pd.DataFrame, metric: str) -> float:
    df = path_flags(df)
    if metric == "HEM":
        return float(df["hem"].mean()) if len(df) else np.nan
    if metric == "Assignment Macro-F1":
        return macro_f1(df["gold_label_norm"].to_numpy(), df["pred_label_norm"].to_numpy()) if len(df) else np.nan
    if metric == "NONE F1":
        return f1_for_label(df["gold_label_norm"].to_numpy(), df["pred_label_norm"].to_numpy(), "none") if len(df) else np.nan
    if metric == "Hard Pool HEM":
        hard = df[df["is_hard_pool_source"].map(boolish)]
        return float(path_flags(hard)["hem"].mean()) if len(hard) else np.nan
    raise ValueError(metric)


def bootstrap_delta(a: pd.DataFrame, b: pd.DataFrame, metric: str, seed: int) -> dict:
    if metric == "Hard Pool HEM":
        a = a[a["is_hard_pool_source"].map(boolish)].copy()
        b = b[b["is_hard_pool_source"].map(boolish)].copy()
        metric_inner = "HEM"
    else:
        metric_inner = metric
    n = len(a)
    if n == 0:
        return {"delta": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    a_flags = path_flags(a)
    b_flags = path_flags(b)
    if metric_inner == "HEM":
        a_values = a_flags["hem"].astype(float).to_numpy()
        b_values = b_flags["hem"].astype(float).to_numpy()
        obs = float(a_values.mean() - b_values.mean())
        deltas = np.empty(BOOTSTRAP_B)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            deltas[i] = float(a_values[idx].mean() - b_values[idx].mean())
    elif metric_inner in {"Assignment Macro-F1", "NONE F1"}:
        y_true = a_flags["gold_label_norm"].to_numpy()
        a_pred = a_flags["pred_label_norm"].to_numpy()
        b_pred = b_flags["pred_label_norm"].to_numpy()
        fn = macro_f1 if metric_inner == "Assignment Macro-F1" else lambda t, p: f1_for_label(t, p, "none")
        obs = fn(y_true, a_pred) - fn(y_true, b_pred)
        deltas = np.empty(BOOTSTRAP_B)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            deltas[i] = fn(y_true[idx], a_pred[idx]) - fn(y_true[idx], b_pred[idx])
    else:
        raise ValueError(metric_inner)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {"delta": obs, "ci_low": float(lo), "ci_high": float(hi), "p": min(1.0, p), "n": n}


def holm_adjust(p_values: list[float | str]) -> list[float | str]:
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p != "NA" and not pd.isna(p)]
    m = len(indexed)
    adjusted = ["NA"] * len(p_values)
    prev = 0.0
    for rank, (i, p) in enumerate(sorted(indexed, key=lambda x: x[1]), start=1):
        val = min(1.0, (m - rank + 1) * p)
        val = max(prev, val)
        prev = val
        adjusted[i] = val
    return adjusted


def significance_task() -> dict:
    out_dir = OUT / "statistics"
    comparisons = [
        ("gahel_g", "full_cards_llm"),
        ("gahel_g", "cross_encoder"),
        ("gahel_s", "full_cards_llm"),
    ]
    splits = ["full_expansion", "audited_subset"]
    metrics = ["HEM", "Assignment Macro-F1", "NONE F1", "Hard Pool HEM"]
    boot_rows = []
    mcnemar_rows = []
    for split in splits:
        for m1, m2 in comparisons:
            d1 = load_joined(m1, split)
            d2 = load_joined(m2, split)
            for metric in metrics:
                res = bootstrap_delta(d1, d2, metric, SEED + hash((split, m1, m2, metric)) % 100000)
                boot_rows.append(
                    {
                        "split": split,
                        "comparison": f"{METHOD_LABELS[m1]} vs {METHOD_LABELS[m2]}",
                        "method_a": m1,
                        "method_b": m2,
                        "metric": metric,
                        "n": res["n"],
                        "method_a_value": metric_value(d1, metric),
                        "method_b_value": metric_value(d2, metric),
                        "delta_a_minus_b": res["delta"],
                        "ci_low": res["ci_low"],
                        "ci_high": res["ci_high"],
                        "raw_p_bootstrap": res["p"],
                    }
                )
            for metric, filter_hard in [("HEM", False), ("Hard Pool HEM", True)]:
                a = path_flags(d1)
                b = path_flags(d2)
                if filter_hard:
                    a = a[a["is_hard_pool_source"].map(boolish)]
                    b = b[b["is_hard_pool_source"].map(boolish)]
                if len(a) == 0:
                    b01 = c10 = 0
                    p = np.nan
                else:
                    b01 = int((a["hem"] & ~b["hem"]).sum())
                    c10 = int((~a["hem"] & b["hem"]).sum())
                    p = 1.0 if b01 + c10 == 0 else float(binomtest(min(b01, c10), n=b01 + c10, p=0.5, alternative="two-sided").pvalue)
                mcnemar_rows.append(
                    {
                        "split": split,
                        "comparison": f"{METHOD_LABELS[m1]} vs {METHOD_LABELS[m2]}",
                        "method_a": m1,
                        "method_b": m2,
                        "metric": metric,
                        "n": len(a),
                        "a_correct_b_wrong": b01,
                        "a_wrong_b_correct": c10,
                        "raw_p_mcnemar_exact": p,
                    }
                )
    for rows, p_col, adj_col in [
        (boot_rows, "raw_p_bootstrap", "holm_adjusted_p_bootstrap"),
        (mcnemar_rows, "raw_p_mcnemar_exact", "holm_adjusted_p_mcnemar"),
    ]:
        df = pd.DataFrame(rows)
        adjusted = []
        for _, g in df.groupby(["split", "metric"], sort=False):
            adj = holm_adjust(g[p_col].tolist())
            adjusted.extend(zip(g.index.tolist(), adj))
        for idx, adj in adjusted:
            rows[idx][adj_col] = adj
    write_csv(out_dir / "paired_bootstrap_results.csv", boot_rows)
    write_csv(out_dir / "mcnemar_results.csv", mcnemar_rows)
    summary = "# Paired Significance Summary\n\n"
    summary += f"- Bootstrap repetitions: {BOOTSTRAP_B}; seed: {SEED}.\n"
    summary += "- Holm correction is applied within each split and metric family.\n"
    sig = [r for r in boot_rows if r.get("holm_adjusted_p_bootstrap") != "NA" and r.get("holm_adjusted_p_bootstrap", 1) <= 0.05]
    summary += f"- Bootstrap Holm-significant comparisons at alpha=0.05: {len(sig)}.\n"
    summary += "- McNemar exact tests are reported for HEM and Hard Pool HEM discordant pairs.\n"
    (out_dir / "significance_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "significance_summary.json", {"bootstrap_rows": len(boot_rows), "mcnemar_rows": len(mcnemar_rows), "holm_significant_bootstrap_n": len(sig)})
    return {"bootstrap": boot_rows, "mcnemar": mcnemar_rows}


def label_depth(label: str) -> int:
    return {"none": 0, "storyline_only": 1, "episode_only": 2, "atomic_exact": 3}.get(norm_label(label), -1)


def scope_class(label: str) -> str:
    return "none" if norm_label(label) == "none" else "linkable"


def scope_gate_pair_rows(df: pd.DataFrame, id_col: str, gold_label_col: str, group_col: str, full_cols: dict, gated_cols: dict, dataset: str) -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        full_label = norm_label(r[full_cols["label"]])
        gated_label = norm_label(r[gated_cols["label"]])
        unchanged = (
            full_label == gated_label
            and clean(r[full_cols["story"]]) == clean(r[gated_cols["story"]])
            and clean(r[full_cols["episode"]]) == clean(r[gated_cols["episode"]])
            and clean(r[full_cols["atomic"]]) == clean(r[gated_cols["atomic"]])
        )
        full_correct = bool(r["full_correct"])
        gated_correct = bool(r["gated_correct"])
        if unchanged:
            outcome = "prediction_unchanged"
        elif gated_correct and not full_correct:
            outcome = "changed_and_rescued"
        elif full_correct and not gated_correct:
            outcome = "changed_and_harmed"
        elif full_correct and gated_correct:
            outcome = "changed_but_both_correct"
        else:
            outcome = "changed_but_both_wrong"
        rows.append(
            {
                "dataset": dataset,
                "record_id": r[id_col],
                "gold_label": norm_label(r[gold_label_col]),
                "source_group": r[group_col],
                "full_label": full_label,
                "gated_label": gated_label,
                "full_scope": scope_class(full_label),
                "gated_scope": scope_class(gated_label),
                "scope_transition": f"{scope_class(full_label)}->{scope_class(gated_label)}",
                "granularity_transition": f"{label_depth(full_label)}->{label_depth(gated_label)}",
                "predicted_label_transition": f"{full_label}->{gated_label}",
                "prediction_changed": not unchanged,
                "full_correct": full_correct,
                "gated_correct": gated_correct,
                "outcome": outcome,
            }
        )
    return rows


def scope_gate_task() -> dict:
    out_dir = OUT / "scope_gate"
    # Expansion: Full Cards vs GA-HEL-G.
    full = load_joined("full_cards_llm", "full_expansion")
    gated = load_joined("gahel_g", "full_expansion")
    exp = full.merge(
        gated[["clean_gold_candidate_id", "predicted_label", "predicted_storyline_ids", "predicted_episode_ids", "predicted_atomic_ids"]],
        on="clean_gold_candidate_id",
        suffixes=("_full", "_gated"),
        validate="one_to_one",
    )
    exp["full_correct"] = path_flags(full)["hem"].to_numpy()
    exp["gated_correct"] = path_flags(gated)["hem"].to_numpy()
    exp_rows = scope_gate_pair_rows(
        exp,
        "clean_gold_candidate_id",
        "gold_label",
        "pool_storyline_id",
        {"label": "predicted_label_full", "story": "predicted_storyline_ids_full", "episode": "predicted_episode_ids_full", "atomic": "predicted_atomic_ids_full"},
        {"label": "predicted_label_gated", "story": "predicted_storyline_ids_gated", "episode": "predicted_episode_ids_gated", "atomic": "predicted_atomic_ids_gated"},
        "Expansion",
    )
    # Pilot: direct Full Cards vs scope-gated Full Cards.
    p_full = pd.read_csv(PILOT_CODE / "LLM" / "direct_full_cards" / "outputs" / "predictions.csv")
    p_gate = pd.read_csv(PILOT_CODE / "LLM" / "scope_gated_full_cards" / "outputs" / "predictions.csv")
    pil = p_full.merge(
        p_gate[["sample_id", "pred_assignment_level", "pred_storyline_label", "pred_episode_label", "pred_atomic_event_label", "hierarchical_exact"]],
        on="sample_id",
        suffixes=("_full", "_gated"),
        validate="one_to_one",
    )
    pil["full_correct"] = pil["hierarchical_exact_full"].map(boolish)
    pil["gated_correct"] = pil["hierarchical_exact_gated"].map(boolish)
    pil["source_group"] = pil["sample_stratum"].fillna("UNKNOWN")
    pilot_rows = scope_gate_pair_rows(
        pil,
        "sample_id",
        "assignment_level",
        "source_group",
        {"label": "pred_assignment_level_full", "story": "pred_storyline_label_full", "episode": "pred_episode_label_full", "atomic": "pred_atomic_event_label_full"},
        {"label": "pred_assignment_level_gated", "story": "pred_storyline_label_gated", "episode": "pred_episode_label_gated", "atomic": "pred_atomic_event_label_gated"},
        "Pilot",
    )
    write_csv(out_dir / "scope_gate_intervention_pilot.csv", pilot_rows)
    write_csv(out_dir / "scope_gate_intervention_expansion.csv", exp_rows)
    all_rows = pilot_rows + exp_rows
    transition_rows = []
    for keys, group in pd.DataFrame(all_rows).groupby(["dataset", "predicted_label_transition"], dropna=False):
        transition_rows.append({"dataset": keys[0], "predicted_label_transition": keys[1], "n": len(group), **Counter(group["outcome"])})
    write_csv(out_dir / "scope_gate_transition_matrix.csv", transition_rows)
    by_label_rows = []
    for keys, group in pd.DataFrame(all_rows).groupby(["dataset", "gold_label"], dropna=False):
        by_label_rows.append({"dataset": keys[0], "gold_label": keys[1], "n": len(group), **Counter(group["outcome"]), "net_gain": int(((group["outcome"] == "changed_and_rescued").sum()) - ((group["outcome"] == "changed_and_harmed").sum()))})
    write_csv(out_dir / "scope_gate_by_gold_label.csv", by_label_rows)
    fig_rows = []
    for dataset, group in pd.DataFrame(all_rows).groupby("dataset"):
        counts = Counter(group["outcome"])
        fig_rows.append({"dataset": dataset, "prediction_changed": int(group["prediction_changed"].sum()), "rescued": counts["changed_and_rescued"], "harmed": counts["changed_and_harmed"], "net_gain": counts["changed_and_rescued"] - counts["changed_and_harmed"], "n": len(group)})
    write_csv(out_dir / "figure_scope_gate_intervention_data.csv", fig_rows)
    summary = "# Scope Gate Intervention Summary\n\n"
    for row in fig_rows:
        summary += f"- {row['dataset']}: changed={row['prediction_changed']}/{row['n']}, rescued={row['rescued']}, harmed={row['harmed']}, net_gain={row['net_gain']}.\n"
    summary += "\nPilot gains were larger because scope-gating changed more consequential out-of-scope or hard-boundary decisions. Expansion shows fewer useful Full Cards vs GA-HEL-G differences; most outputs are unchanged or equivalent, so the net intervention gain contracts.\n"
    (out_dir / "scope_gate_mechanism_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "scope_gate_mechanism_summary.json", {"figure_rows": fig_rows})
    return {"pilot_rows": pilot_rows, "expansion_rows": exp_rows}


def storyline_task() -> dict:
    out_dir = OUT / "storyline"
    rows = []
    label_rows = []
    for group_name in ["HARD_POOL", "SL24_CROWDSTRIKE_OUTAGE", "SL23_VISION_PRO_ROLLOUT", "SL23_STARSHIP_FLIGHT_TESTS", "SL24_EU_AI_ACT"]:
        base_df = load_joined("gahel_g")
        if group_name == "HARD_POOL":
            ids = set(base_df[base_df["is_hard_pool_source"].map(boolish)]["clean_gold_candidate_id"])
            group_gold = base_df[base_df["clean_gold_candidate_id"].isin(ids)]
        else:
            ids = set(base_df[base_df["pool_storyline_id"] == group_name]["clean_gold_candidate_id"])
            group_gold = base_df[base_df["clean_gold_candidate_id"].isin(ids)]
        counts = Counter(group_gold["gold_label"].map(norm_label))
        label_rows.append({"source_group": group_name, "n": len(group_gold), **{label: counts.get(label, 0) for label in LABELS}})
        for method in METHODS:
            df = load_joined(method)
            df = df[df["clean_gold_candidate_id"].isin(ids)].copy()
            m = metrics_for_joined(df)
            rows.append({"source_group": group_name, "method": method, "method_label": METHOD_LABELS[method], **m})
    write_csv(out_dir / "storyline_metrics_full.csv", rows)
    write_csv(out_dir / "storyline_label_distribution.csv", label_rows)
    metric_df = pd.DataFrame(rows)
    delta_rows = []
    for group_name, g in metric_df.groupby("source_group"):
        g_base = float(g[g["method"] == "gahel_g"]["HEM"].iloc[0])
        for _, r in g.iterrows():
            delta_rows.append({"source_group": group_name, "method": r["method"], "method_label": r["method_label"], "HEM": r["HEM"], "HEM_delta_vs_GA_HEL_G": float(r["HEM"]) - g_base})
    write_csv(out_dir / "storyline_method_delta.csv", delta_rows)
    hem_matrix = metric_df.pivot(index="source_group", columns="method", values="HEM").reset_index()
    none_matrix = metric_df.pivot(index="source_group", columns="method", values="NONE_F1").reset_index()
    heat_rows = []
    for _, r in metric_df.iterrows():
        heat_rows.append({"source_group": r["source_group"], "method": r["method"], "metric": "HEM", "value": r["HEM"]})
        heat_rows.append({"source_group": r["source_group"], "method": r["method"], "metric": "NONE_F1", "value": r["NONE_F1"]})
    write_csv(out_dir / "figure_storyline_heatmap_data.csv", heat_rows)
    summary = "# Storyline/Source Analysis Summary\n\n"
    best = metric_df.loc[metric_df.groupby("source_group")["HEM"].idxmax()][["source_group", "method_label", "HEM"]]
    summary += best.to_markdown(index=False)
    summary += "\n"
    (out_dir / "storyline_analysis_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "storyline_analysis_summary.json", {"groups": label_rows})
    return {"rows": rows, "label_rows": label_rows, "hem_matrix": hem_matrix, "none_matrix": none_matrix}


def metric_with_bootstrap(df: pd.DataFrame, metric: str, seed: int) -> tuple[float, float, float]:
    n = len(df)
    if n == 0:
        return np.nan, np.nan, np.nan
    flags = path_flags(df)
    rng = np.random.default_rng(seed)
    vals = np.empty(BOOTSTRAP_B)
    if metric == "HEM":
        arr = flags["hem"].astype(float).to_numpy()
        val = float(arr.mean())
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            vals[i] = float(arr[idx].mean())
    elif metric in {"Assignment Macro-F1", "NONE F1"}:
        y_true = flags["gold_label_norm"].to_numpy()
        y_pred = flags["pred_label_norm"].to_numpy()
        fn = macro_f1 if metric == "Assignment Macro-F1" else lambda t, p: f1_for_label(t, p, "none")
        val = fn(y_true, y_pred)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            vals[i] = fn(y_true[idx], y_pred[idx])
    elif metric == "Linkable F1":
        y_true = flags["gold_linkable"].astype(bool).to_numpy()
        y_pred = flags["pred_linkable"].astype(bool).to_numpy()
        val = binary_f1(y_true, y_pred)
        for i in range(BOOTSTRAP_B):
            idx = rng.integers(0, n, n)
            vals[i] = binary_f1(y_true[idx], y_pred[idx])
    else:
        raise ValueError(metric)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return val, float(lo), float(hi)


def reference_metrics(reference_df: pd.DataFrame, ref_name: str) -> list[dict]:
    rows = []
    ref = reference_df.copy()
    ref = ref[ref["gold_eligibility"].astype(str).str.lower() == "include"].copy()
    ref = ref.rename(
        columns={
            "clean_gold_id": "clean_gold_candidate_id",
            "reviewer_label": "gold_label",
            "selected_storyline_ids": "gold_storyline_id",
            "selected_episode_ids": "gold_episode_id",
            "selected_atomic_ids": "gold_atomic_id",
        }
    )
    for method in METHODS:
        pred = pd.read_csv(PRED_DIR / f"{method}_predictions_650.csv")
        df = ref.merge(pred, on="clean_gold_candidate_id", how="inner")
        m = metrics_for_joined(df)
        rows.append({"reference": ref_name, "method": method, "method_label": METHOD_LABELS[method], **m})
    return rows


def annotation_sensitivity_task() -> dict:
    out_dir = OUT / "annotation_sensitivity"
    provenance_rows = []
    gold = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0.csv")
    for prov in ["dual_consensus", "expert_adjudicated", "single_reviewed"]:
        ids = set(gold[gold["annotation_provenance"] == prov]["clean_gold_candidate_id"])
        for method in METHODS:
            df = load_joined(method)
            df = df[df["clean_gold_candidate_id"].isin(ids)].copy()
            for metric in ["HEM", "Assignment Macro-F1", "NONE F1", "Linkable F1"]:
                val, lo, hi = metric_with_bootstrap(df, metric, SEED + len(provenance_rows))
                provenance_rows.append({"provenance": prov, "method": method, "method_label": METHOD_LABELS[method], "metric": metric, "n": len(df), "value": val, "ci_low": lo, "ci_high": hi})
    write_csv(out_dir / "provenance_metrics.csv", provenance_rows)
    primary = pd.read_csv(CORRECTED_DIR / "primary_reviewer_650_checkpoint_corrected.csv")
    secondary = pd.read_csv(CORRECTED_DIR / "secondary_reviewer_200_checkpoint_corrected.csv")
    audited = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0_audited_subset.csv")
    a_ref = primary[primary["clean_gold_id"].isin(set(secondary["clean_gold_id"]))].copy()
    b_ref = secondary.copy()
    final_ref = audited.rename(
        columns={
            "clean_gold_candidate_id": "clean_gold_id",
            "gold_label": "reviewer_label",
            "gold_storyline_id": "selected_storyline_ids",
            "gold_episode_id": "selected_episode_ids",
            "gold_atomic_id": "selected_atomic_ids",
        }
    )
    a_rows = reference_metrics(a_ref, "Reviewer_A_corrected")
    b_rows = reference_metrics(b_ref, "Reviewer_B_corrected")
    f_rows = reference_metrics(final_ref, "Final_adjudicated_gold")
    write_csv(out_dir / "reviewer_A_reference_metrics.csv", a_rows)
    write_csv(out_dir / "reviewer_B_reference_metrics.csv", b_rows)
    write_csv(out_dir / "adjudicated_reference_metrics.csv", f_rows)
    rank_rows = []
    refs = {"Reviewer_A": pd.DataFrame(a_rows), "Reviewer_B": pd.DataFrame(b_rows), "Final": pd.DataFrame(f_rows)}
    rank_tables = {}
    for name, df in refs.items():
        rank_tables[name] = df.set_index("method")["HEM"].rank(ascending=False, method="average")
    for left, right in [("Reviewer_A", "Reviewer_B"), ("Reviewer_A", "Final"), ("Reviewer_B", "Final")]:
        common = rank_tables[left].index.intersection(rank_tables[right].index)
        rho = spearmanr(rank_tables[left].loc[common], rank_tables[right].loc[common]).statistic
        tau = kendalltau(rank_tables[left].loc[common], rank_tables[right].loc[common]).statistic
        rank_rows.append({"rank_reference_a": left, "rank_reference_b": right, "spearman_rho": rho, "kendall_tau": tau})
    write_csv(out_dir / "reviewer_rank_stability.csv", rank_rows)
    fig_rows = provenance_rows
    write_csv(out_dir / "figure_provenance_sensitivity_data.csv", fig_rows)
    summary = "# Annotation Sensitivity Summary\n\n"
    summary += "- Provenance metrics are bootstrapped within each provenance stratum.\n"
    summary += "- Reviewer A/B sensitivity uses corrected independent labels on the fixed 200-row dual subset; excluded rows are not forced into a core label.\n"
    summary += pd.DataFrame(rank_rows).to_markdown(index=False)
    (out_dir / "annotation_sensitivity_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "annotation_sensitivity_summary.json", {"rank_rows": rank_rows})
    return {"provenance_rows": provenance_rows, "rank_rows": rank_rows}


def structural_efficiency_task() -> dict:
    out_dir = OUT / "reliability_efficiency"
    struct_existing = pd.read_csv(STRUCT_DIR / "structural_validity_v1_0.csv")
    rows = []
    for _, r in struct_existing.iterrows():
        rows.append(
            {
                "method": r["method"],
                "raw_invalid_event_id": "NA",
                "raw_parent_child_violation": "NA",
                "raw_label_path_inconsistency": "NA",
                "parse_failure": int(pd.read_csv(PRED_DIR / f"{r['method']}_predictions_650.csv")["parse_error"].fillna("").astype(str).str.len().gt(0).sum()) if (PRED_DIR / f"{r['method']}_predictions_650.csv").exists() else "NA",
                "empty_output": "NA",
                "post_validation_matrix_violation": r.get("matrix_violation_count", "NA"),
                "post_validation_invalid_path": r.get("invalid_path_count", "NA"),
                "post_validation_parent_child_violation": r.get("hierarchy_violation_count", "NA"),
            }
        )
    write_csv(out_dir / "structural_validity.csv", rows)
    ledger = pd.read_csv(BASE / "27_blind_predictions_v1_0" / "private" / "execution_ledger.csv")
    eff_rows = []
    for _, r in ledger.iterrows():
        eff_rows.append(
            {
                "method": r["method_name"],
                "api_call_count": int(r["record_count"]) if r["method_name"] in {"full_cards_llm", "gahel_g", "gahel_s"} else "NA",
                "record_count": int(r["record_count"]),
                "completed_before_gold": int(r["completed_before_gold"]),
                "failed_before_gold": int(r["failed_before_gold"]),
                "token_count": "NA",
                "latency": "NA",
                "note": "Provider-side token and latency metadata unavailable in frozen logs; no model rerun performed.",
            }
        )
    write_csv(out_dir / "runtime_efficiency.csv", eff_rows)
    summary = "# Structural Validity and Efficiency Summary\n\n"
    summary += "- Post-validation structural validity is computed from existing frozen predictions and prior structural-validity analysis.\n"
    summary += "- Raw validation internals, provider token usage, and latency are unavailable in frozen logs and are therefore reported as NA.\n"
    summary += "- No model calls were rerun.\n"
    (out_dir / "structural_efficiency_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "structural_efficiency_summary.json", {"token_latency_available": False, "model_rerun": False})
    return {"structural": rows, "efficiency": eff_rows}


def fusion_summary_task() -> dict:
    out_dir = OUT / "fusion_summary"
    oracle = pd.read_csv(FUSION_DIR / "oracle_upper_bounds_v1_0.csv")
    oof = pd.read_csv(OOF_RULE_DIR / "oof_rule_search_summary_v1_0.csv")
    names = {
        "gahel_g+full_cards_llm": "GA-G + Full oracle",
        "gahel_g+cross_encoder": "GA-G + Cross oracle",
        "gahel_g+bge": "GA-G + BGE oracle",
        "gahel_g+full+cross+bge": "Four-expert oracle",
        "all_six": "All-six oracle",
    }
    rows = [{"method_or_oracle": "GA-HEL-G", "HEM": float(oracle.iloc[0]["gahel_g_correct_n"]) / float(oracle.iloc[0]["n"]), "gain_vs_GA_HEL_G": 0, "type": "base"}]
    for key, label in names.items():
        r = oracle[oracle["oracle_set"] == key].iloc[0]
        rows.append({"method_or_oracle": label, "HEM": r["oracle_HEM"], "gain_vs_GA_HEL_G": r["oracle_HEM_gain_vs_gahel_g"], "type": "oracle"})
    rows.append({"method_or_oracle": "Strict OOF selector", "HEM": oof.iloc[0]["HEM"], "gain_vs_GA_HEL_G": oof.iloc[0]["gain_vs_gahel_g"], "type": "development_diagnostic"})
    write_csv(out_dir / "fusion_oracle_summary.csv", rows)
    write_csv(out_dir / "figure_complementarity_envelope_data.csv", rows)
    summary = "# Fusion Summary\n\n"
    summary += pd.DataFrame(rows).to_markdown(index=False)
    summary += "\n\nFusion results are exploratory. Oracle complementarity is an upper bound; strict OOF selector did not improve over GA-HEL-G and no new method is frozen.\n"
    (out_dir / "fusion_summary.md").write_text(summary, encoding="utf-8")
    write_json(out_dir / "fusion_summary.json", {"rows": rows})
    return {"rows": rows}


def latex_table(df: pd.DataFrame, columns: list[str], caption: str, label: str) -> str:
    return df[columns].to_latex(index=False, float_format=lambda x: f"{x:.3f}", caption=caption, label=label, escape=True)


def paper_inputs_task(results: dict) -> None:
    out_dir = OUT / "paper_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(EVAL_DIR / "expansion_evaluation_metrics_v1_0.csv")
    full = metrics[metrics["split"] == "full_expansion"].copy()
    aud = metrics[metrics["split"] == "audited_subset"].copy()
    full.to_csv(out_dir / "main_expansion_results.csv", index=False, encoding="utf-8-sig")
    aud.to_csv(out_dir / "audited_subset_results.csv", index=False, encoding="utf-8-sig")
    sig = pd.read_csv(OUT / "statistics" / "paired_bootstrap_results.csv")
    sig_small = sig[(sig["metric"].isin(["HEM", "NONE F1", "Hard Pool HEM"])) & (sig["split"] == "full_expansion")].copy()
    (out_dir / "significance_table.tex").write_text(latex_table(sig_small, ["comparison", "metric", "delta_a_minus_b", "ci_low", "ci_high", "holm_adjusted_p_bootstrap"], "Paired bootstrap significance on Expansion.", "tab:significance"), encoding="utf-8")
    story = pd.read_csv(OUT / "storyline" / "storyline_metrics_full.csv")
    story_llm = story[story["method"].isin(["full_cards_llm", "gahel_s", "gahel_g"])].copy()
    (out_dir / "storyline_table.tex").write_text(latex_table(story_llm, ["source_group", "method_label", "n", "HEM", "NONE_F1"], "Storyline/source breakdown.", "tab:storyline"), encoding="utf-8")
    ann = pd.read_csv(CORRECTED_DIR / "corrected_dual_subset_raw_agreement_summary.csv")
    (out_dir / "annotation_reliability_table.tex").write_text(ann.to_latex(index=False, caption="Raw dual-review reliability before adjudication.", label="tab:annotation_reliability", escape=True), encoding="utf-8")
    fusion = pd.read_csv(OUT / "fusion_summary" / "fusion_oracle_summary.csv")
    (out_dir / "fusion_oracle_table.tex").write_text(latex_table(fusion, ["method_or_oracle", "HEM", "gain_vs_GA_HEL_G", "type"], "Fusion complementarity envelope.", "tab:fusion_oracle"), encoding="utf-8")
    evidence = """# Claims Evidence Map

## Allowed In Abstract
- The task is a hierarchical event-linking problem with frozen Event Cards and an adjudicated Expansion evaluation set.
- GA-HEL-G matches the strongest Full Cards LLM baseline on Expansion HEM while maintaining hierarchy-valid outputs.
- Open-set/scope handling is important, but its Expansion gain is modest rather than decisive.

## Results-Only Claims
- GA-HEL-G is numerically higher than Full Cards on Expansion HEM by a very small margin.
- GA-HEL-G and GA-HEL-S have numerically higher NONE F1 than Full Cards on Expansion.
- Hard Pool HEM is numerically higher for GA-HEL-G than Full Cards on Expansion.

## Discussion / Exploratory Only
- All-six oracle indicates substantial complementarity.
- Retrieval models and GA-HEL-S provide complementary corrections, but strict OOF fusion did not improve over GA-HEL-G.
- GA-HEL-F should remain future work unless confirmed on a new labeled confirmation set.

## Numerically Higher Wording Only
- Use "numerically higher" for GA-HEL-G vs Full Cards HEM, NONE F1, and Hard Pool HEM on Expansion.

## Statistically Significant Wording
- Use only where Holm-adjusted p-values in `statistics/paired_bootstrap_results.csv` or `statistics/mcnemar_results.csv` support it. Do not infer significance from point estimates.

## Forbidden Strong Claims
- Do not claim GA-HEL-G significantly outperforms Full Cards on Expansion HEM.
- Do not claim Scope Gate substantially improves hard-case robustness on Expansion.
- Do not claim GA-HEL-F is a validated method.
- Do not claim the full Expansion set was independently double-annotated.
- Do not hide the low raw fine-grained dual-review agreement before adjudication.
"""
    (out_dir / "all_claims_evidence_map.md").write_text(evidence, encoding="utf-8")
    registry = {
        "status": "FINAL_PAPER_ANALYSIS_FROZEN",
        "expansion_n": 497,
        "audited_subset_n": 200,
        "bootstrap_repetitions": BOOTSTRAP_B,
        "seed": SEED,
        "main_results_csv": "main_expansion_results.csv",
        "audited_results_csv": "audited_subset_results.csv",
        "annotation_reliability_source": str(CORRECTED_DIR / "corrected_dual_subset_raw_agreement_summary.csv"),
    }
    write_json(out_dir / "paper_numbers_registry.json", registry)


def final_hashes_and_manifest() -> None:
    hash_rows = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"final_analysis_file_hashes.csv", "final_analysis_manifest.json"}:
            hash_rows.append({"relative_path": str(path.relative_to(OUT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    write_csv(OUT / "final_analysis_file_hashes.csv", hash_rows)
    manifest = {
        "version": "final_paper_analysis_v1.0",
        "status": "FINAL_PAPER_ANALYSIS_FROZEN",
        "created_at": now_iso(),
        "artifact_root": "E:/blue_bird/download_data/[dataset_root]/annotation/event_cards_expansion_draft",
        "dataset_root_name": "non_ascii_dataset_root",
        "seed": SEED,
        "bootstrap_repetitions": BOOTSTRAP_B,
        "policy": {
            "inputs_read_only": True,
            "models_rerun": False,
            "new_annotation": False,
            "frozen_files_modified": False,
        },
        "file_count": len(hash_rows),
        "file_hashes_sha256": sha256_file(OUT / "final_analysis_file_hashes.csv"),
    }
    write_json(OUT / "final_analysis_manifest.json", manifest)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    results["significance"] = significance_task()
    results["scope_gate"] = scope_gate_task()
    results["storyline"] = storyline_task()
    results["annotation_sensitivity"] = annotation_sensitivity_task()
    results["structural_efficiency"] = structural_efficiency_task()
    results["fusion_summary"] = fusion_summary_task()
    paper_inputs_task(results)
    report = "# Final Paper Analysis v1.0\n\n"
    report += "Status: FINAL_PAPER_ANALYSIS_FROZEN\n\n"
    report += "- Inputs were read only.\n"
    report += "- No Gold, predictions, prompts, model configurations, or Event Cards were modified.\n"
    report += "- No models were rerun and no new annotations were created.\n"
    report += f"- Bootstrap repetitions: {BOOTSTRAP_B}; seed: {SEED}.\n\n"
    report += "## Output Sections\n\n"
    for name in ["statistics", "scope_gate", "storyline", "annotation_sensitivity", "reliability_efficiency", "fusion_summary", "paper_inputs"]:
        report += f"- `{name}/`\n"
    report += "\n## Claim Boundary\n\nSee `paper_inputs/all_claims_evidence_map.md` for allowed and forbidden wording.\n"
    (OUT / "final_analysis_report.md").write_text(report, encoding="utf-8")
    final_hashes_and_manifest()
    print(report)


if __name__ == "__main__":
    main()
