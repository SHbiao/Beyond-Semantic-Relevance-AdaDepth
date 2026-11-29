#!/usr/bin/env python3
"""Perform the one-time, post-freeze Expansion evaluation of GA-HEL-R.

This script verifies the completed Pilot method freeze before it reads
Expansion Gold. It never trains, tunes, or mutates the frozen routing model.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import (
    EXPERTS,
    SEED,
    build_features,
    choose_expert,
    ece_score,
    exact_match,
    holm_adjust,
    load_expansion_inputs,
    mcnemar_exact,
    normalize_label,
    normalize_path,
    paired_bootstrap,
    predict_correctness,
    prediction_for,
    router_risk,
    sha256_file,
    valid_output,
)


def read_frozen_bundle(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and integrity-check a completed GA-HEL-R method freeze."""
    artifact = root / "artifacts" / "gahel_r_freeze"
    manifest_path = artifact / "gahel_r_method_freeze_v1.0.json"
    model_path = root / "models" / "gahel_r_v1" / "gahel_r_v1.joblib"
    if not manifest_path.exists() or not model_path.exists():
        raise FileNotFoundError("GA-HEL-R method freeze is incomplete; evaluate only after development freeze.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_after_pilot_only_development":
        raise AssertionError("Method freeze status is not valid for Expansion evaluation.")
    expected = manifest.get("output_sha256", {}).get("models/gahel_r_v1/gahel_r_v1.joblib")
    if expected and expected != sha256_file(model_path):
        raise AssertionError("Frozen GA-HEL-R model hash does not match its manifest.")
    return joblib.load(model_path), manifest


def normalize_gold(frame: pd.DataFrame) -> pd.DataFrame:
    """Map frozen Expansion Gold into the shared evaluation schema."""
    included = frame[frame["gold_eligibility"].astype(str).str.lower().eq("include")].copy()
    result = pd.DataFrame({
        "sample_id": included["clean_gold_candidate_id"].astype(str),
        "assignment_level": included["gold_label"].map(normalize_label),
        "storyline_label": included["gold_storyline_id"].map(lambda value: normalize_path(value, "")),
        "episode_label": included["gold_episode_id"].map(lambda value: normalize_path(value, "")),
        "atomic_event_label": included["gold_atomic_id"].map(lambda value: normalize_path(value, "")),
        "source_group": included.get("pool_storyline_id", "").astype(str),
        "is_hard_pool": included.get("is_hard_pool_source", "").astype(str).str.lower().isin(["true", "1"]),
        "annotation_provenance": included.get("annotation_provenance", "").astype(str),
    })
    return result.reset_index(drop=True)


def predictions_from_router(wide: pd.DataFrame, bundle: dict[str, Any], features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate full-coverage router outputs solely from frozen artifacts."""
    columns = bundle["feature_columns"]
    missing = [column for column in columns if column not in features]
    if missing:
        raise ValueError(f"Feature schema mismatch: missing {missing}")
    x = features.loc[:, columns]
    medians = pd.Series(bundle["feature_medians"])
    if bundle["selected_family"] == "rule":
        from core import rule_probabilities
        probabilities = rule_probabilities(features, wide)
    else:
        probabilities = np.column_stack([predict_correctness(bundle["models"][expert], x, medians) for expert in bundle["experts"]])
    selected = choose_expert(probabilities)
    risk = router_risk(probabilities, features)
    rows: list[dict[str, Any]] = []
    for index, expert_index in enumerate(selected):
        expert = bundle["experts"][int(expert_index)]
        prediction = prediction_for(wide.iloc[index], expert)
        rows.append({
            "sample_id": str(wide.iloc[index]["sample_id"]),
            "selected_expert": expert,
            "router_confidence": float(probabilities[index, expert_index]),
            "router_risk": float(risk[index]),
            "assignment_level": prediction["assignment_level"],
            "storyline_id": prediction["storyline_id"],
            "episode_id": prediction["episode_id"],
            "atomic_id": prediction["atomic_id"],
            "hierarchy_legal": valid_output(prediction["assignment_level"], prediction["storyline_id"], prediction["episode_id"], prediction["atomic_id"]),
        })
    output = pd.DataFrame(rows)
    for expert_index, expert in enumerate(bundle["experts"]):
        output[f"p_correct__{expert}"] = probabilities[:, expert_index]
    return output, probabilities


def expert_output(wide: pd.DataFrame, expert: str) -> pd.DataFrame:
    """Materialize a frozen baseline output using its already-frozen prediction."""
    rows = []
    for _, row in wide.iterrows():
        prediction = prediction_for(row, expert)
        rows.append({"sample_id": str(row["sample_id"]), "selected_expert": expert, "router_confidence": np.nan, "router_risk": np.nan, "assignment_level": prediction["assignment_level"], "storyline_id": prediction["storyline_id"], "episode_id": prediction["episode_id"], "atomic_id": prediction["atomic_id"], "hierarchy_legal": valid_output(prediction["assignment_level"], prediction["storyline_id"], prediction["episode_id"], prediction["atomic_id"])})
    return pd.DataFrame(rows)


def hem_vector(gold: pd.DataFrame, output: pd.DataFrame) -> np.ndarray:
    """Return exact-match correctness vector in Gold order."""
    by_id = output.set_index("sample_id")
    return np.asarray([exact_match(row, by_id.loc[str(row["sample_id"])].to_dict()) for _, row in gold.iterrows()], dtype=bool)


def f1_for_label(y_true: pd.Series, y_pred: pd.Series, label: str) -> float:
    """Compute label F1 with NA for absent Gold support."""
    if not (y_true == label).any():
        return float("nan")
    tp = int(((y_true == label) & (y_pred == label)).sum())
    fp = int(((y_true != label) & (y_pred == label)).sum())
    fn = int(((y_true == label) & (y_pred != label)).sum())
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def metrics(gold: pd.DataFrame, output: pd.DataFrame) -> tuple[dict[str, float], np.ndarray]:
    """Compute the requested full or selective metrics without imputing review correctness."""
    vector = hem_vector(gold, output)
    ordered = output.set_index("sample_id").loc[gold["sample_id"].astype(str)].reset_index()
    true = gold["assignment_level"].map(normalize_label)
    predicted = ordered["assignment_level"].map(normalize_label)
    macro_values = [f1_for_label(true, predicted, label) for label in ("atomic_exact", "episode_only", "storyline_only", "none")]
    linkable_true, linkable_pred = true != "none", predicted != "none"
    def binary_f1(a: pd.Series, b: pd.Series) -> float:
        tp = int((a & b).sum()); fp = int((~a & b).sum()); fn = int((a & ~b).sum())
        return (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else float("nan")
    result = {
        "n": float(len(gold)),
        "HEM": float(vector.mean()) if len(vector) else float("nan"),
        "assignment_macro_f1": float(np.nanmean(macro_values)),
        "none_f1": f1_for_label(true, predicted, "none"),
        "linkable_f1": binary_f1(linkable_true, linkable_pred),
        "storyline_accuracy": float(vector[true == "storyline_only"].mean()) if (true == "storyline_only").any() else float("nan"),
        "episode_accuracy": float(vector[true == "episode_only"].mean()) if (true == "episode_only").any() else float("nan"),
        "atomic_accuracy": float(vector[true == "atomic_exact"].mean()) if (true == "atomic_exact").any() else float("nan"),
        "hard_pool_HEM": float(vector[gold["is_hard_pool"].to_numpy()].mean()) if gold["is_hard_pool"].any() else float("nan"),
        "hierarchy_violations": float((~ordered["hierarchy_legal"].astype(bool)).sum()),
    }
    return result, vector


def error_category(gold_row: pd.Series, output_row: pd.Series, correct: bool) -> str:
    """Classify a non-HEM output using the project error taxonomy."""
    if correct:
        return "correct"
    gold_label, pred_label = normalize_label(gold_row["assignment_level"]), normalize_label(output_row["assignment_level"])
    if gold_label == "none" and pred_label != "none": return "missed_rejection"
    if gold_label != "none" and pred_label == "none": return "false_rejection"
    depth = {"none": 0, "storyline_only": 1, "episode_only": 2, "atomic_exact": 3, "multi_event": 2}
    if depth.get(pred_label, 0) > depth.get(gold_label, 0): return "over_descending"
    if depth.get(pred_label, 0) < depth.get(gold_label, 0): return "under_descending"
    return "sibling_path_error"


def dataframe_to_latex(frame: pd.DataFrame, caption: str, label: str) -> str:
    """Produce a compact paper-ready LaTeX table using stable formatting."""
    return "\\begin{table*}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n" + frame.to_latex(index=False, escape=True, na_rep="N/A") + "\\end{table*}\n"


def save_figure(path: Path, figure: plt.Figure) -> None:
    """Save both PNG and PDF without clipping axis ranges."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=220)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def make_figures(root: Path, pilot_oof: pd.DataFrame, expansion_rows: pd.DataFrame, routing: pd.DataFrame, gold: pd.DataFrame, selected_output: pd.DataFrame, gahel_g_output: pd.DataFrame, thresholds: dict[str, dict[str, float]]) -> None:
    """Generate the requested paper figures from frozen outputs and final metrics."""
    figure_dir = root / "figures" / "gahel_r"
    pilot = pilot_oof.set_index("router_family")["pilot_oof_HEM"]
    exp = expansion_rows.set_index("method")["full_set_HEM"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); names = ["Rule", "Logistic", "HGB", "GA-HEL-R"]
    values = [pilot.get("rule", np.nan), pilot.get("logistic", np.nan), pilot.get("hist_gradient_boosting", np.nan), exp.get("GA-HEL-R-Full", np.nan)]
    ax.bar(names, values, color=["#9aa0a6", "#4c78a8", "#72b7b2", "#59a14f"]); ax.set_ylim(0, 1); ax.set_ylabel("HEM"); ax.set_title("Pilot OOF and frozen Expansion router performance")
    save_figure(figure_dir / "router_pilot_vs_expansion", fig)
    mode_rows = expansion_rows[expansion_rows["method"].str.startswith("GA-HEL-R@")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.plot(mode_rows["coverage"], 1 - mode_rows["auto_HEM"], marker="o", color="#e15759"); ax.set_xlabel("Automatic coverage"); ax.set_ylabel("Selective risk (1 - auto HEM)"); ax.set_title("Risk-coverage curve")
    save_figure(figure_dir / "risk_coverage", fig)
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.plot(mode_rows["coverage"], mode_rows["auto_HEM"], marker="o", color="#59a14f"); ax.set_xlabel("Automatic coverage"); ax.set_ylabel("Auto-set HEM"); ax.set_title("HEM-coverage curve")
    save_figure(figure_dir / "hem_coverage", fig)
    counts = routing["selected_expert"].value_counts().reindex(EXPERTS, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.bar(counts.index, counts.values, color="#4c78a8"); ax.tick_params(axis="x", rotation=30); ax.set_ylabel("Posts"); ax.set_title("GA-HEL-R expert-selection distribution")
    save_figure(figure_dir / "expert_selection_distribution", fig)
    base_vector = hem_vector(gold, gahel_g_output); r_vector = hem_vector(gold, selected_output)
    base_ordered = gahel_g_output.set_index("sample_id").loc[gold["sample_id"]].reset_index()
    categories = [error_category(gold.iloc[index], base_ordered.iloc[index], bool(base_vector[index])) for index in range(len(gold))]
    capture = pd.DataFrame({"category": categories, "rescued": (~base_vector & r_vector).astype(int)}).groupby("category")["rescued"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.bar(capture.index, capture.values, color="#f28e2b"); ax.tick_params(axis="x", rotation=30); ax.set_ylim(0, 1); ax.set_ylabel("Rescue rate"); ax.set_title("GA-HEL-R correction by GA-HEL-G error type")
    save_figure(figure_dir / "error_type_capture_rate", fig)
    rows = []
    for source in sorted(gold["source_group"].unique()):
        mask = gold["source_group"].eq(source).to_numpy(); rows.append({"source_group": source, "HEM": float(r_vector[mask].mean())})
    per_story = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.0, 3.6)); ax.bar(per_story["source_group"], per_story["HEM"], color="#76b7b2"); ax.tick_params(axis="x", rotation=25); ax.set_ylim(0, 1); ax.set_ylabel("HEM"); ax.set_title("GA-HEL-R HEM by source group")
    save_figure(figure_dir / "per_storyline_hem", fig)
    confidence = routing["router_confidence"].to_numpy(); observed = r_vector.astype(float)
    bins = np.linspace(0, 1, 6); centers=[]; accuracy=[]
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence >= lower) & ((confidence < upper) if upper < 1 else (confidence <= upper))
        if mask.any(): centers.append(float(confidence[mask].mean())); accuracy.append(float(observed[mask].mean()))
    fig, ax = plt.subplots(figsize=(4.2, 4.0)); ax.plot([0,1],[0,1],"--",color="#999999"); ax.plot(centers, accuracy, marker="o", color="#4c78a8"); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel("Predicted correctness"); ax.set_ylabel("Observed HEM"); ax.set_title("Expansion router reliability (descriptive)")
    save_figure(figure_dir / "reliability_curve", fig)


def manuscript_patch(root: Path, grade: str, metrics_row: dict[str, Any]) -> None:
    """Write a conservative standalone patch because the code repository has no manuscript source."""
    report = root / "reports" / "gahel_r" / "06_manuscript_revision_patch.md"
    status = "should be reported as an exploratory/selective extension" if grade == "C" else "can be reported as an additional routing component"
    report.write_text(f"""# GA-HEL-R Manuscript Revision Patch

No LaTeX manuscript source is present in this repository, so this file is a patch rather than an in-place revision.

## Decision

GA-HEL-R {status}. Frozen Expansion HEM is {metrics_row['HEM']:.3f}; hierarchy violations are {int(metrics_row['hierarchy_violations'])}. Do not replace the existing GA-HEL-G or Full Cards claims unless the final result table supports the relevant comparison.

## Methods paragraph

We additionally evaluated GA-HEL-R, an evidence-aware expert router operating over six frozen outputs. Rather than treating expert selection as a single multiclass decision, the router estimated the probability that each expert's complete hierarchical tuple would be correct. The estimators and selective-review thresholds were selected using Pilot-only out-of-fold predictions and frozen before the Expansion labels were read. At inference, GA-HEL-R selected the output with the highest estimated correctness probability and applied deterministic hierarchy validation. Selective modes referred uncertain cases for review; review was never counted as an automatically correct prediction.

## Results paragraph

Report the standalone GA-HEL-R table separately from the baseline comparison. State the full-coverage HEM, the paired confidence interval versus Full Cards, the Holm-adjusted McNemar result, and the selective coverage-risk trade-off. Do not present oracle bounds as executable performance, and do not describe a non-significant result as equivalence.

## Limitations paragraph

The router was developed on the 200-post Pilot and evaluated once on the frozen Expansion set. It is a lightweight deployment layer over fixed experts, not a new deep architecture. Its calibration and routing behavior require replication on additional independently annotated storylines.
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    bundle, freeze_manifest = read_frozen_bundle(root)
    result_dir = root / "results" / "gahel_r"; report_dir = root / "reports" / "gahel_r"; figure_dir = root / "figures" / "gahel_r"
    for directory in (result_dir, report_dir, figure_dir): directory.mkdir(parents=True, exist_ok=True)

    # All 650 predictions are generated and written before this function reads Expansion Gold.
    wide = load_expansion_inputs(root)
    expansion_cards = root / "datasets" / "expansion" / "event_cards_v3_2_frozen" / "atomic_events_v3_2_frozen.csv"
    features = build_features(wide, expansion_cards)
    start = time.perf_counter(); router_all, probabilities = predictions_from_router(wide, bundle, features); elapsed = time.perf_counter() - start
    router_all.to_csv(result_dir / "gahel_r_frozen_predictions_650.csv", index=False, encoding="utf-8")
    prediction_freeze = {"status": "generated_before_expansion_gold_read", "n": int(len(router_all)), "router_model_sha256": sha256_file(root / "models" / "gahel_r_v1" / "gahel_r_v1.joblib"), "prediction_sha256": sha256_file(result_dir / "gahel_r_frozen_predictions_650.csv"), "router_cpu_seconds": elapsed}
    (result_dir / "gahel_r_prediction_freeze_before_gold.json").write_text(json.dumps(prediction_freeze, indent=2), encoding="utf-8")

    # Expansion Gold is read only after the frozen prediction artifact exists.
    raw_gold = pd.read_csv(root / "datasets" / "expansion" / "gold" / "expansion_clean_gold_v1_0.csv", dtype=str, keep_default_na=False)
    gold = normalize_gold(raw_gold)
    selected_output = router_all[router_all["sample_id"].isin(gold["sample_id"])].copy()
    if len(selected_output) != len(gold): raise ValueError("GA-HEL-R prediction coverage is incomplete for Expansion Gold.")
    base_outputs = {expert: expert_output(wide, expert) for expert in EXPERTS}
    base_gold_outputs = {expert: output[output["sample_id"].isin(gold["sample_id"])].copy() for expert, output in base_outputs.items()}
    full_metrics, r_vector = metrics(gold, selected_output)

    comparison_outputs = {"Full Cards": base_gold_outputs["full_cards"], "GA-HEL-G": base_gold_outputs["gahel_g"], "GA-HEL-S": base_gold_outputs["gahel_s"], "Cross-encoder": base_gold_outputs["cross_encoder"]}
    test_rows = []
    raw_p = []
    for method, output in comparison_outputs.items():
        vector = hem_vector(gold, output)
        delta, lower, upper = paired_bootstrap(r_vector, vector)
        wins, losses, p_value = mcnemar_exact(r_vector, vector)
        raw_p.append(p_value)
        test_rows.append({"comparison": f"GA-HEL-R-Full vs {method}", "metric": "HEM", "delta": delta, "ci95_lower": lower, "ci95_upper": upper, "wins": wins, "losses": losses, "mcnemar_raw_p": p_value})
    adjusted = holm_adjust(raw_p)
    for row, value in zip(test_rows, adjusted): row["mcnemar_holm_p"] = value
    tests = pd.DataFrame(test_rows)
    tests.to_csv(result_dir / "statistical_tests.csv", index=False, encoding="utf-8")
    full_cards_test = tests[tests["comparison"].str.endswith("Full Cards")].iloc[0].to_dict()
    noninferior = bool(full_cards_test["ci95_lower"] > -0.02)

    # Selective modes use Pilot-frozen risk thresholds and never treat review as corrected.
    selective_rows = []
    gahel_g_vector = hem_vector(gold, base_gold_outputs["gahel_g"])
    base_ordered = base_gold_outputs["gahel_g"].set_index("sample_id").loc[gold["sample_id"]].reset_index()
    categories = np.asarray([error_category(gold.iloc[i], base_ordered.iloc[i], bool(gahel_g_vector[i])) for i in range(len(gold))])
    for name, detail in bundle["thresholds"].items():
        auto_mask = selected_output.set_index("sample_id").loc[gold["sample_id"], "router_risk"].to_numpy() <= float(detail["risk_threshold"])
        auto_gold = gold.loc[auto_mask].reset_index(drop=True); auto_output = selected_output.set_index("sample_id").loc[auto_gold["sample_id"]].reset_index()
        auto_metrics, _ = metrics(auto_gold, auto_output) if len(auto_gold) else ({key: float("nan") for key in full_metrics}, np.asarray([], dtype=bool))
        reviewed = ~auto_mask; baseline_errors = ~gahel_g_vector
        row = {"method": f"GA-HEL-R@{name}", "coverage": float(auto_mask.mean()), "review_rate": float(reviewed.mean()), "full_set_HEM": "N/A", "auto_HEM": auto_metrics["HEM"], "assignment_macro_f1": auto_metrics["assignment_macro_f1"], "none_f1": auto_metrics["none_f1"], "hard_pool_HEM": auto_metrics["hard_pool_HEM"], "hierarchy_violations": auto_metrics["hierarchy_violations"], "error_capture_rate": float(reviewed[baseline_errors].mean()) if baseline_errors.any() else float("nan")}
        for category in ("missed_rejection", "false_rejection", "over_descending", "under_descending", "sibling_path_error"):
            mask = categories == category; row[f"capture_{category}"] = float(reviewed[mask].mean()) if mask.any() else float("nan")
        selective_rows.append(row)
    selective = pd.DataFrame(selective_rows)

    full_row = {"method": "GA-HEL-R-Full", "coverage": 1.0, "review_rate": 0.0, "full_set_HEM": full_metrics["HEM"], "auto_HEM": full_metrics["HEM"], "assignment_macro_f1": full_metrics["assignment_macro_f1"], "none_f1": full_metrics["none_f1"], "hard_pool_HEM": full_metrics["hard_pool_HEM"], "hierarchy_violations": full_metrics["hierarchy_violations"], "error_capture_rate": 0.0}
    for category in ("missed_rejection", "false_rejection", "over_descending", "under_descending", "sibling_path_error"): full_row[f"capture_{category}"] = 0.0
    evaluation_rows = pd.DataFrame([full_row] + selective_rows)
    evaluation_rows.to_csv(result_dir / "gahel_r_evaluation_metrics.csv", index=False, encoding="utf-8")

    # Baseline table uses frozen outputs; hierarchical cross-encoder is read from its existing result when available.
    comparison_rows = []
    display = {"bm25": "BM25", "bge_small": "BGE-small", "cross_encoder": "Cross-encoder", "full_cards": "Full Cards", "gahel_s": "GA-HEL-S", "gahel_g": "GA-HEL-G"}
    for expert, name in display.items():
        item, _ = metrics(gold, base_gold_outputs[expert]); comparison_rows.append({"Method": name, **item})
    comparison_rows.append({"Method": "GA-HEL-R-Full", **full_metrics})
    comparison = pd.DataFrame(comparison_rows)
    hier_path = root / "datasets" / "expansion" / "hierarchical_cross_encoder_v1_0" / "hier_cross_encoder_predictions_expansion.csv"
    if hier_path.exists():
        hierarchical = pd.read_csv(hier_path, dtype=str, keep_default_na=False)
        if "clean_gold_candidate_id" in hierarchical:
            def series_for(*names: str) -> pd.Series:
                source = next((name for name in names if name in hierarchical.columns), None)
                return hierarchical[source] if source else pd.Series("", index=hierarchical.index)
            normalized = pd.DataFrame({"sample_id": hierarchical["clean_gold_candidate_id"].astype(str), "assignment_level": series_for("predicted_label").map(normalize_label), "storyline_id": series_for("predicted_storyline_ids", "predicted_storyline").map(lambda x: normalize_path(x, "")), "episode_id": series_for("predicted_episode_ids", "predicted_episode").map(lambda x: normalize_path(x, "")), "atomic_id": series_for("predicted_atomic_ids", "predicted_atomic").map(lambda x: normalize_path(x, ""))})
            normalized["hierarchy_legal"] = [valid_output(r.assignment_level, r.storyline_id, r.episode_id, r.atomic_id) for r in normalized.itertuples()]
            if set(gold["sample_id"]).issubset(set(normalized["sample_id"])):
                item, _ = metrics(gold, normalized[normalized["sample_id"].isin(gold["sample_id"])]); comparison = pd.concat([comparison, pd.DataFrame([{ "Method": "Hierarchical Cross-encoder", **item }])], ignore_index=True)
    comparison.to_csv(result_dir / "table_full_comparison.csv", index=False, encoding="utf-8")
    (result_dir / "table_full_comparison.tex").write_text(dataframe_to_latex(comparison.round(3), "Frozen Expansion comparison including GA-HEL-R.", "tab:full_comparison_gahel_r"), encoding="utf-8")

    # Standalone table follows the prescribed selective-reporting semantics.
    full_delta = float(full_cards_test["delta"]); full_ci = f"[{full_cards_test['ci95_lower']:.3f}, {full_cards_test['ci95_upper']:.3f}]"; full_p = float(full_cards_test["mcnemar_holm_p"])
    final_table_rows = []
    for _, row in evaluation_rows.iterrows():
        is_full = row["method"] == "GA-HEL-R-Full"
        final_table_rows.append({"Mode": row["method"], "Coverage": row["coverage"], "Review Rate": row["review_rate"], "Full-set HEM": row["full_set_HEM"], "Auto-set HEM": row["auto_HEM"], "Assignment Macro-F1": row["assignment_macro_f1"], "NONE F1": row["none_f1"], "Hard HEM": row["hard_pool_HEM"], "Error Capture Rate": row["error_capture_rate"], "Hierarchy Violations": row["hierarchy_violations"], "Delta HEM vs Full Cards": full_delta if is_full else "N/A", "95% CI of Delta": full_ci if is_full else "N/A", "Holm McNemar p": full_p if is_full else "N/A", "Non-inferior at 0.02": noninferior if is_full else "N/A", "Mean Router Latency (s)": elapsed / len(wide), "Tokens/Post": "N/A", "Cost/1,000 Posts": "N/A"})
    final_table = pd.DataFrame(final_table_rows)
    final_table.to_csv(result_dir / "table_gahel_r_final.csv", index=False, encoding="utf-8")
    final_table.to_markdown(index=False)
    (result_dir / "table_gahel_r_final.md").write_text("# Final Results of GA-HEL-R on the Frozen Expansion Evaluation Set\n\n" + final_table.to_markdown(index=False) + "\n\nThresholds for selective modes were frozen from Pilot OOF predictions only. REVIEW is not treated as correct.\n", encoding="utf-8")
    (result_dir / "table_gahel_r_final.tex").write_text(dataframe_to_latex(final_table, "Final Results of GA-HEL-R on the Frozen Expansion Evaluation Set", "tab:gahel_r_final"), encoding="utf-8")

    # Error attribution.
    r_ordered = selected_output.set_index("sample_id").loc[gold["sample_id"]].reset_index(); selected_experts = r_ordered["selected_expert"].value_counts().to_dict()
    attribution_rows = []
    for index in range(len(gold)):
        baseline_correct, router_correct = bool(gahel_g_vector[index]), bool(r_vector[index])
        attribution_rows.append({"sample_id": gold.iloc[index]["sample_id"], "gahel_g_error_type": categories[index], "gahel_r_selected_expert": r_ordered.iloc[index]["selected_expert"], "gahel_g_correct": baseline_correct, "gahel_r_correct": router_correct, "effect": "rescued" if (not baseline_correct and router_correct) else "harmed" if (baseline_correct and not router_correct) else "unchanged"})
    attribution = pd.DataFrame(attribution_rows); attribution.to_csv(result_dir / "error_expert_attribution.csv", index=False, encoding="utf-8")
    error_report = "# GA-HEL-R Error and Expert Attribution\n\n" + attribution.groupby(["gahel_g_error_type", "effect"]).size().reset_index(name="n").to_markdown(index=False) + "\n\n## Expert selection\n\n" + pd.DataFrame(sorted(selected_experts.items()), columns=["expert", "n"]).to_markdown(index=False) + "\n"
    (report_dir / "05_error_and_expert_attribution.md").write_text(error_report, encoding="utf-8")

    # Runtime and cost audit records only observed local router timing; unavailable LLM usage stays N/A.
    runtime = pd.DataFrame([{"component": "GA-HEL-R router", "mean_latency_seconds": elapsed / len(wide), "p50_latency_seconds": "N/A", "p95_latency_seconds": "N/A", "input_tokens_per_post": "N/A", "output_tokens_per_post": "N/A", "api_calls": 0, "cost_per_1000_posts": "N/A", "hierarchy_violation_rate": float(full_metrics["hierarchy_violations"] / len(gold)), "review_workload_at_90": float(selective.loc[selective["method"] == "GA-HEL-R@90", "review_rate"].iloc[0])}])
    runtime.to_csv(result_dir / "runtime_cost.csv", index=False, encoding="utf-8")
    (report_dir / "04_runtime_cost_analysis.md").write_text("# GA-HEL-R Runtime and Cost\n\nThe router inference time was measured locally on the 650 frozen prediction records. Provider-side LLM token, latency, and cost telemetry were not recoverable from the original frozen logs and are therefore reported as N/A rather than estimated.\n\n" + runtime.to_markdown(index=False) + "\n", encoding="utf-8")

    pilot_oof = pd.read_csv(root / "artifacts" / "gahel_r_freeze" / "pilot_oof_model_comparison.csv")
    make_figures(root, pilot_oof, evaluation_rows, selected_output, gold, selected_output, base_gold_outputs["gahel_g"], bundle["thresholds"])

    grade = "A" if (full_metrics["HEM"] >= 0.49 and full_delta >= 0.04 and full_metrics["hierarchy_violations"] == 0 and full_cards_test["ci95_lower"] > 0) else "B" if (0.46 <= full_metrics["HEM"] < 0.49 or float(selective.loc[selective["method"] == "GA-HEL-R@80", "auto_HEM"].iloc[0]) >= 0.55 or float(selective.loc[selective["method"] == "GA-HEL-R@70", "auto_HEM"].iloc[0]) >= 0.60) else "C"
    manuscript_patch(root, grade, full_metrics)
    significance = "# GA-HEL-R Statistical Analysis\n\n" + tests.to_markdown(index=False) + f"\n\nNon-inferiority versus Full Cards (margin 0.02): **{noninferior}**. The bootstrap lower bound is {full_cards_test['ci95_lower']:.3f}; non-significance is not interpreted as equivalence.\n"
    (report_dir / "03_statistical_analysis.md").write_text(significance, encoding="utf-8")
    executive = f"""# GA-HEL-R Final Report

## Executive summary

- GA-HEL-R-Full HEM: **{full_metrics['HEM']:.3f}**.
- Full Cards HEM: **{float(metrics(gold, base_gold_outputs['full_cards'])[0]['HEM']):.3f}**.
- GA-HEL-G HEM: **{float(metrics(gold, base_gold_outputs['gahel_g'])[0]['HEM']):.3f}**.
- Delta versus Full Cards: **{full_delta:.3f}**, 95% CI {full_ci}, Holm-adjusted McNemar p={full_p:.4g}.
- Non-inferiority versus Full Cards at margin 0.02: **{noninferior}**.
- Recommended selective point: **GA-HEL-R@80** (Pilot-frozen target coverage).
- Hierarchy violations: **{int(full_metrics['hierarchy_violations'])}**.
- Success grade: **{grade}**.

## Freeze integrity

Pilot-only development freeze: `{root / 'artifacts/gahel_r_freeze/gahel_r_method_freeze_v1.0.json'}`. Expansion predictions for all 650 candidates were generated before this script read Expansion Gold.

## Frozen Expansion results

{evaluation_rows.to_markdown(index=False)}

## Statistical tests

{tests.to_markdown(index=False)}

## Limits

The router is a lightweight, Pilot-trained evidence layer over frozen experts. It was evaluated once on the frozen Expansion Gold. Review cases are not assumed correct, and original LLM cost telemetry is unavailable.

## Reproduction

1. `python code/gahel_r/develop_and_freeze_gahel_r.py --repo-root .`
2. `python code/gahel_r/evaluate_frozen_gahel_r.py --repo-root .`

## Files

- `results/gahel_r/table_gahel_r_final.csv`
- `results/gahel_r/table_full_comparison.csv`
- `results/gahel_r/statistical_tests.csv`
- `reports/gahel_r/03_statistical_analysis.md`
- `reports/gahel_r/04_runtime_cost_analysis.md`
- `reports/gahel_r/05_error_and_expert_attribution.md`
- `reports/gahel_r/06_manuscript_revision_patch.md`
"""
    (report_dir / "GA_HEL_R_FINAL_REPORT.md").write_text(executive, encoding="utf-8")

    files = [path for path in sorted((root / "results" / "gahel_r").rglob("*")) if path.is_file()] + [path for path in sorted((root / "reports" / "gahel_r").rglob("*")) if path.is_file()] + [path for path in sorted((root / "figures" / "gahel_r").rglob("*")) if path.is_file()]
    manifest = {"version": "gahel_r_evaluation_v1.0", "status": "frozen_after_one_time_expansion_evaluation", "created_at": datetime.now(timezone.utc).isoformat(), "method_freeze": str(root / "artifacts/gahel_r_freeze/gahel_r_method_freeze_v1.0.json"), "expansion_gold_read_after_prediction_freeze": True, "random_seed": SEED, "files_sha256": {str(path.relative_to(root)).replace("\\", "/"): sha256_file(path) for path in files}, "success_grade": grade}
    (result_dir / "gahel_r_evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SUCCESS GRADE: {grade}")
    print(f"GA-HEL-R-Full HEM: {full_metrics['HEM']:.4f}")
    print(f"Full Cards HEM: {metrics(gold, base_gold_outputs['full_cards'])[0]['HEM']:.4f}")
    print(f"GA-HEL-G HEM: {metrics(gold, base_gold_outputs['gahel_g'])[0]['HEM']:.4f}")
    print(f"Delta vs Full Cards: {full_delta:.4f}; 95% CI {full_ci}; Holm p={full_p:.6f}; non-inferior={noninferior}")
    print("Recommended selective operating point: GA-HEL-R@80")
    print(f"Hierarchy violations: {int(full_metrics['hierarchy_violations'])}")
    print(final_table.to_string(index=False))
    print(f"Final report: {report_dir / 'GA_HEL_R_FINAL_REPORT.md'}")


if __name__ == "__main__":
    main()
