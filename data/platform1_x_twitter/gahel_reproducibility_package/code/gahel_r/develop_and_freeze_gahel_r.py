#!/usr/bin/env python3
"""Develop and freeze GA-HEL-R using Pilot data only.

This entry point deliberately rejects every Expansion path. It builds OOF
correctness estimates for each frozen expert, compares a rule router, logistic
router, and histogram-gradient-boosting router, selects the simplest option
within 0.005 HEM of the best OOF method, then freezes final Pilot-trained
correctness estimators and Pilot-derived selective thresholds.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, StratifiedKFold

from core import (
    EXPERTS,
    SEED,
    TIE_ORDER,
    build_features,
    ece_score,
    environment_details,
    exact_match,
    fit_correctness_model,
    load_pilot_inputs,
    prediction_for,
    predict_correctness,
    rule_probabilities,
    router_risk,
    sha256_file,
    choose_expert,
)


def assert_pilot_only(*paths: Path) -> None:
    """Prevent accidental Expansion-Gold use during model development."""
    for path in paths:
        normalized = str(path).replace("\\", "/").lower()
        if "expansion" in normalized:
            raise AssertionError(f"Development forbids Expansion input: {path}")


def git_commit(root: Path) -> str:
    """Best-effort git commit retrieval without making repository changes."""
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unavailable"


def make_folds(gold: pd.DataFrame) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Use source-query groups when available; otherwise use stratified folds."""
    if "source_query_ids" in gold and gold["source_query_ids"].nunique() >= 5:
        groups = gold["source_query_ids"].astype(str).to_numpy()
        return list(GroupKFold(n_splits=5).split(gold, groups=groups)), "GroupKFold(source_query_ids)"
    labels = gold["assignment_level"].astype(str).to_numpy()
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(gold)), labels)), "StratifiedKFold(assignment_level)"


def correctness_targets(gold: pd.DataFrame, wide: pd.DataFrame) -> np.ndarray:
    """Build one exact-tuple correctness target vector for every expert."""
    if not gold["sample_id"].astype(str).equals(wide["sample_id"].astype(str)):
        raise ValueError("Pilot Gold and expert snapshot IDs are not aligned.")
    columns = []
    for expert in EXPERTS:
        columns.append(np.asarray([exact_match(row, prediction_for(wide.iloc[index], expert)) for index, (_, row) in enumerate(gold.iterrows())], dtype=int))
    return np.column_stack(columns)


def output_for_choices(wide: pd.DataFrame, probabilities: np.ndarray, selected: np.ndarray, risk: np.ndarray) -> pd.DataFrame:
    """Materialize selected expert outputs without using labels."""
    rows: list[dict[str, Any]] = []
    for index, expert_index in enumerate(selected):
        expert = EXPERTS[int(expert_index)]
        prediction = prediction_for(wide.iloc[index], expert)
        rows.append({
            "sample_id": wide.iloc[index]["sample_id"],
            "selected_expert": expert,
            "router_confidence": float(probabilities[index, expert_index]),
            "router_risk": float(risk[index]),
            "assignment_level": prediction["assignment_level"],
            "storyline_id": prediction["storyline_id"],
            "episode_id": prediction["episode_id"],
            "atomic_id": prediction["atomic_id"],
        })
    return pd.DataFrame(rows)


def router_hem(gold: pd.DataFrame, output: pd.DataFrame) -> float:
    """Compute Pilot HEM from a router output used only in development."""
    prediction_by_id = output.set_index("sample_id")
    if set(gold["sample_id"].astype(str)) != set(prediction_by_id.index.astype(str)):
        raise ValueError("Pilot router output does not cover the complete Gold set.")
    return float(np.mean([
        exact_match(gold_row, prediction_by_id.loc[str(gold_row["sample_id"])].to_dict())
        for _, gold_row in gold.iterrows()
    ]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--pilot-gold", type=Path, default=Path("datasets/pilot/gold/pilot_gold_v1.0.csv"))
    parser.add_argument("--event-cards", type=Path, default=Path("datasets/pilot/event_cards/atomic_events.csv"))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    gold_path = (root / args.pilot_gold).resolve() if not args.pilot_gold.is_absolute() else args.pilot_gold.resolve()
    cards_path = (root / args.event_cards).resolve() if not args.event_cards.is_absolute() else args.event_cards.resolve()
    assert_pilot_only(gold_path, cards_path)

    report_dir = root / "reports" / "gahel_r"
    artifact_dir = root / "artifacts" / "gahel_r_freeze"
    model_dir = root / "models" / "gahel_r_v1"
    config_dir = root / "configs"
    for directory in (report_dir, artifact_dir, model_dir, config_dir):
        directory.mkdir(parents=True, exist_ok=True)

    gold, wide = load_pilot_inputs(root, gold_path)
    metadata = gold.loc[:, [column for column in ["sample_id", "media_present"] if column in gold]].copy()
    wide = wide.merge(metadata, on="sample_id", how="left", validate="one_to_one")
    post_length = wide.get("bm25__post_length", pd.Series(np.nan, index=wide.index))
    wide["post_length"] = post_length
    features = build_features(wide, cards_path)
    feature_columns = [column for column in features.columns if column != "sample_id"]
    x = features.loc[:, feature_columns]
    targets = correctness_targets(gold, wide)
    folds, fold_strategy = make_folds(gold)

    all_results: dict[str, dict[str, Any]] = {}
    oof_probability: dict[str, np.ndarray] = {"rule": rule_probabilities(features, wide)}
    for family in ("logistic", "hist_gradient_boosting"):
        probability = np.zeros((len(gold), len(EXPERTS)), dtype=float)
        for train_index, test_index in folds:
            medians = x.iloc[train_index].median(numeric_only=True)
            for expert_index, _ in enumerate(EXPERTS):
                model = fit_correctness_model(family, x.iloc[train_index], targets[train_index, expert_index])
                probability[test_index, expert_index] = predict_correctness(model, x.iloc[test_index], medians)
        oof_probability[family] = probability

    for family, probability in oof_probability.items():
        selected = choose_expert(probability)
        risk = router_risk(probability, features)
        output = output_for_choices(wide, probability, selected, risk)
        calibration = []
        for expert_index, expert in enumerate(EXPERTS):
            y = targets[:, expert_index]
            p = probability[:, expert_index]
            calibration.append({"expert": expert, "brier": float(np.mean((p - y) ** 2)), "ece": ece_score(y, p)})
        all_results[family] = {
            "HEM": router_hem(gold, output),
            "mean_brier": float(np.mean([item["brier"] for item in calibration])),
            "mean_ece": float(np.mean([item["ece"] for item in calibration])),
            "output": output,
            "risk": risk,
            "calibration": calibration,
        }

    priority = {"rule": 0, "logistic": 1, "hist_gradient_boosting": 2}
    best_hem = max(result["HEM"] for result in all_results.values())
    eligible = [family for family, result in all_results.items() if result["HEM"] >= best_hem - 0.005]
    selected_family = min(eligible, key=lambda family: priority[family])
    selected_result = all_results[selected_family]

    thresholds: dict[str, dict[str, float]] = {"100": {"risk_threshold": float("inf"), "target_coverage": 1.0}}
    for target in (0.90, 0.80, 0.70):
        threshold = float(np.quantile(selected_result["risk"], target, method="higher"))
        thresholds[str(int(target * 100))] = {
            "risk_threshold": threshold,
            "target_coverage": target,
            "pilot_oof_coverage": float(np.mean(selected_result["risk"] <= threshold)),
        }

    final_medians = x.median(numeric_only=True)
    frozen_models: dict[str, Any] = {}
    if selected_family != "rule":
        for expert_index, expert in enumerate(EXPERTS):
            frozen_models[expert] = fit_correctness_model(selected_family, x, targets[:, expert_index])
    frozen_bundle = {
        "version": "gahel_r_v1.0",
        "selected_family": selected_family,
        "experts": list(EXPERTS),
        "feature_columns": feature_columns,
        "feature_medians": final_medians.to_dict(),
        "models": frozen_models,
        "thresholds": thresholds,
        "tie_order": list(TIE_ORDER),
        "risk_formula": "1-max_probability + 0.30*(1-top2_probability_margin) + 0.20*none_linkable + 0.16*atomic_episode + 0.10*sibling_path + 0.08*gahel_g_s_depth",
    }
    joblib_path = model_dir / "gahel_r_v1.joblib"
    joblib.dump(frozen_bundle, joblib_path)

    result_rows = []
    calibration_rows = []
    for family, result in all_results.items():
        result_rows.append({"router_family": family, "pilot_oof_HEM": result["HEM"], "mean_brier": result["mean_brier"], "mean_ece": result["mean_ece"], "selected": family == selected_family})
        calibration_rows.extend([{"router_family": family, **row} for row in result["calibration"]])
        result["output"].assign(router_family=family).to_csv(artifact_dir / f"pilot_oof_router_outputs_{family}.csv", index=False, encoding="utf-8")
    pd.DataFrame(result_rows).to_csv(artifact_dir / "pilot_oof_model_comparison.csv", index=False, encoding="utf-8")
    pd.DataFrame(calibration_rows).to_csv(artifact_dir / "pilot_oof_calibration.csv", index=False, encoding="utf-8")

    config = {
        "version": "gahel_r_v1.0",
        "random_seed": SEED,
        "development_data": {"pilot_gold": str(args.pilot_gold).replace("\\", "/"), "router_inputs": "datasets/pilot/router_inputs"},
        "event_cards": str(args.event_cards).replace("\\", "/"),
        "selected_router_family": selected_family,
        "experts": list(EXPERTS),
        "features": feature_columns,
        "thresholds": thresholds,
        "tie_order": list(TIE_ORDER),
        "fold_strategy": fold_strategy,
        "commands": {
            "develop": "python code/gahel_r/develop_and_freeze_gahel_r.py --repo-root .",
            "evaluate": "python code/gahel_r/evaluate_frozen_gahel_r.py --repo-root .",
        },
    }
    config_path = config_dir / "gahel_r_v1.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    report = ["# GA-HEL-R Pilot OOF Model Selection", "", "## Leakage boundary", "", "This selection used only Pilot Gold, sanitized Pilot expert outputs, and Pilot event cards. Expansion Gold was rejected by assertion and was not read.", "", "## OOF router comparison", "", pd.DataFrame(result_rows).to_markdown(index=False), "", f"Selected family: **{selected_family}**. The selection rule chose the simplest family within 0.005 HEM of the best Pilot OOF result.", "", f"Fold strategy: `{fold_strategy}`.", "", "## Selective operating points", "", "| Mode | Target coverage | Pilot OOF coverage | Risk threshold |", "|---|---:|---:|---:|"]
    for name, details in thresholds.items():
        report.append(f"| GA-HEL-R@{name} | {details['target_coverage']:.2f} | {details.get('pilot_oof_coverage', 1.0):.3f} | {details['risk_threshold']:.6f} |")
    (report_dir / "01_pilot_oof_model_selection.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    input_files = [gold_path, cards_path] + sorted((root / "datasets" / "pilot" / "router_inputs").glob("*.csv"))
    manifest = {
        "version": "gahel_r_method_freeze_v1.0",
        "status": "frozen_after_pilot_only_development",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "selected_router_family": selected_family,
        "fold_strategy": fold_strategy,
        "experts": list(EXPERTS),
        "feature_columns": feature_columns,
        "thresholds": thresholds,
        "input_sha256": {str(path.relative_to(root)).replace("\\", "/"): sha256_file(path) for path in input_files},
        "output_sha256": {str(path.relative_to(root)).replace("\\", "/"): sha256_file(path) for path in [joblib_path, config_path, artifact_dir / "pilot_oof_model_comparison.csv", artifact_dir / "pilot_oof_calibration.csv", report_dir / "01_pilot_oof_model_selection.md"]},
        "git_commit": git_commit(root),
        "environment": environment_details(),
        "expansion_gold_read_before_freeze": False,
    }
    freeze_path = artifact_dir / "gahel_r_method_freeze_v1.0.json"
    freeze_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    hash_path = artifact_dir / "sha256_manifest.txt"
    hash_path.write_text("\n".join(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}" for path in sorted(artifact_dir.rglob("*")) if path.is_file()) + "\n", encoding="utf-8")
    print("GA-HEL-R METHOD FREEZE COMPLETE")
    print(pd.DataFrame(result_rows).to_string(index=False))


if __name__ == "__main__":
    main()
