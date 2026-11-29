"""Shared, deterministic GA-HEL-R data, routing, evaluation, and plotting code."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 202607227
EXPERTS = ("bm25", "bge_small", "cross_encoder", "full_cards", "gahel_s", "gahel_g")
RETRIEVAL_EXPERTS = ("bm25", "bge_small", "cross_encoder")
LLM_EXPERTS = ("full_cards", "gahel_s", "gahel_g")
LABELS = ("atomic_exact", "episode_only", "storyline_only", "multi_event", "none")
CORE_LABELS = ("atomic_exact", "episode_only", "storyline_only", "none")
TIE_ORDER = ("gahel_g", "full_cards", "gahel_s", "cross_encoder", "bge_small", "bm25")


def sha256_file(path: Path) -> str:
    """Return a SHA-256 hash for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_value(value: Any) -> str:
    """Normalize empty and special CSV values without collapsing valid NONE labels."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "null", "na"} else text


def normalize_label(value: Any) -> str:
    """Normalize assignment labels from Pilot and Expansion schemas."""
    text = normalize_value(value).lower()
    aliases = {"none": "none", "n/a": "", "": ""}
    return aliases.get(text, text)


def normalize_path(value: Any, level: str) -> str:
    """Normalize special output values to a comparable empty path representation."""
    text = normalize_value(value)
    if text.upper() in {"NONE", "N/A", "NA", "NULL", "MULTI_EVENT", "AMBIGUOUS"}:
        return ""
    if level == "none":
        return ""
    return text


def label_depth(label: str) -> int:
    """Map output labels to an ordinal depth for disagreement features."""
    return {"none": 0, "storyline_only": 1, "episode_only": 2, "multi_event": 2, "atomic_exact": 3}.get(label, 0)


def valid_output(label: str, storyline: str, episode: str, atomic: str) -> bool:
    """Check the label-path matrix independent of a particular registry."""
    if label == "none":
        return not any((storyline, episode, atomic))
    if label == "storyline_only":
        return bool(storyline) and not episode and not atomic
    if label == "episode_only":
        return bool(storyline and episode) and not atomic
    if label == "atomic_exact":
        return bool(storyline and episode and atomic)
    if label == "multi_event":
        return bool(storyline or episode or atomic)
    return False


def exact_match(gold: Mapping[str, Any], prediction: Mapping[str, Any], prefix: str = "") -> bool:
    """Compute full hierarchical exact match for a normalized record."""
    gold_label = normalize_label(gold["assignment_level"])
    pred_label = normalize_label(prediction[f"{prefix}assignment_level"])
    if gold_label != pred_label:
        return False
    gold_storyline = normalize_path(gold["storyline_label"], gold_label)
    gold_episode = normalize_path(gold["episode_label"], gold_label)
    gold_atomic = normalize_path(gold["atomic_event_label"], gold_label)
    pred_storyline = normalize_path(prediction[f"{prefix}storyline_id"], pred_label)
    pred_episode = normalize_path(prediction[f"{prefix}episode_id"], pred_label)
    pred_atomic = normalize_path(prediction[f"{prefix}atomic_id"], pred_label)
    return (gold_storyline, gold_episode, gold_atomic) == (pred_storyline, pred_episode, pred_atomic)


def _as_float(value: Any) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _parse_error_count(value: Any) -> float:
    text = normalize_value(value)
    if not text or text in {"[]", "{}"}:
        return 0.0
    return float(len(re.findall(r"[A-Za-z_]", text)) > 0)


def load_pilot_inputs(repo_root: Path, gold_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Pilot Gold and sanitized expert snapshots; never accepts Expansion paths."""
    lower = str(gold_path).replace("\\", "/").lower()
    if "expansion" in lower:
        raise AssertionError("Development rejects Expansion Gold paths.")
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    snapshots = []
    for expert in EXPERTS:
        path = repo_root / "datasets" / "pilot" / "router_inputs" / f"{expert}_pilot_predictions_sanitized.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing sanitized Pilot input for {expert}: {path}")
        snapshots.append(pd.read_csv(path, dtype=str, keep_default_na=False))
    return gold, stack_predictions(snapshots)


def load_expansion_inputs(repo_root: Path) -> pd.DataFrame:
    """Load only the frozen Expansion predictions and non-Gold metadata."""
    root = repo_root / "datasets" / "expansion"
    snapshots = []
    filename_map = {
        "bm25": "bm25_predictions_650.csv",
        "bge_small": "bge_predictions_650.csv",
        "cross_encoder": "cross_encoder_predictions_650.csv",
        "full_cards": "full_cards_llm_predictions_650.csv",
        "gahel_s": "gahel_s_predictions_650.csv",
        "gahel_g": "gahel_g_predictions_650.csv",
    }
    for expert, filename in filename_map.items():
        frame = pd.read_csv(root / "blind_predictions" / "predictions" / filename, dtype=str, keep_default_na=False)
        snapshots.append(normalize_expansion_prediction(frame, expert))
    predictions = stack_predictions(snapshots)
    predictions["public_clean_gold_id"] = predictions["sample_id"]
    # The public release intentionally omits candidate-pool post text and its
    # direct candidate-to-reviewer mapping. Missing media/text features remain
    # missing at inference rather than being reconstructed from Expansion Gold.
    return predictions


def normalize_expansion_prediction(frame: pd.DataFrame, expert: str) -> pd.DataFrame:
    """Convert frozen blind-prediction records into the common expert schema."""
    result = pd.DataFrame()
    result["sample_id"] = frame["clean_gold_candidate_id"].astype(str)
    result["public_clean_gold_id"] = frame["clean_gold_candidate_id"].astype(str)
    result["tweet_id"] = frame.get("tweet_id", "")
    result["assignment_level"] = frame["predicted_label"].map(normalize_label)
    result["storyline_id"] = frame["predicted_storyline_ids"].map(lambda value: normalize_path(value, ""))
    result["episode_id"] = frame["predicted_episode_ids"].map(lambda value: normalize_path(value, ""))
    result["atomic_id"] = frame["predicted_atomic_ids"].map(lambda value: normalize_path(value, ""))
    result["top_score"] = frame.get("raw_score", "")
    result["second_score"] = ""
    result["atomic_margin"] = ""
    result["episode_margin"] = ""
    result["confidence"] = frame.get("structured_output", "").map(extract_confidence) if "structured_output" in frame else ""
    result["parse_ok"] = frame.get("parse_error", "").map(lambda value: "false" if normalize_value(value) else "true")
    result["validation_errors"] = ""
    result["raw_validation_errors"] = ""
    result["gate_source"] = frame.get("structured_output", "").map(extract_gate_source) if "structured_output" in frame else ""
    result["post_length"] = np.nan
    result["method"] = expert
    return result


def extract_confidence(value: Any) -> str:
    """Extract a frozen confidence string without reinterpreting model output."""
    try:
        parsed = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return ""
    prediction = parsed.get("prediction", parsed)
    return normalize_value(prediction.get("confidence", "")) if isinstance(prediction, dict) else ""


def extract_gate_source(value: Any) -> str:
    """Extract the existing gate source field from frozen structured output."""
    try:
        parsed = json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return ""
    stage = parsed.get("stage_info", {})
    return normalize_value(stage.get("gate_source", "")) if isinstance(stage, dict) else ""


def stack_predictions(snapshots: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Join normalized long prediction snapshots into one sample-by-expert frame."""
    base: pd.DataFrame | None = None
    for snapshot in snapshots:
        expert = str(snapshot["method"].iloc[0])
        frame = snapshot.copy()
        frame["assignment_level"] = frame["assignment_level"].map(normalize_label)
        for key in ("storyline_id", "episode_id", "atomic_id"):
            frame[key] = frame[key].map(lambda value: normalize_path(value, ""))
        selected = ["sample_id"] + [column for column in frame.columns if column not in {"sample_id", "method"}]
        frame = frame.loc[:, selected].rename(columns={column: f"{expert}__{column}" for column in selected if column != "sample_id"})
        base = frame if base is None else base.merge(frame, on="sample_id", how="outer", validate="one_to_one")
    if base is None:
        raise ValueError("No expert snapshots supplied.")
    return base.sort_values("sample_id").reset_index(drop=True)


def prediction_for(row: Mapping[str, Any], expert: str) -> dict[str, str]:
    """Return the selected expert's normalized output tuple from a wide row."""
    return {
        "assignment_level": normalize_label(row.get(f"{expert}__assignment_level", "")),
        "storyline_id": normalize_path(row.get(f"{expert}__storyline_id", ""), ""),
        "episode_id": normalize_path(row.get(f"{expert}__episode_id", ""), ""),
        "atomic_id": normalize_path(row.get(f"{expert}__atomic_id", ""), ""),
    }


def build_features(wide: pd.DataFrame, event_cards: Path | None = None) -> pd.DataFrame:
    """Build deployable numeric evidence features from frozen expert outputs only."""
    output = pd.DataFrame({"sample_id": wide["sample_id"].astype(str)})
    labels = pd.DataFrame({expert: wide[f"{expert}__assignment_level"].map(normalize_label) for expert in EXPERTS})
    depths = labels.applymap(label_depth)
    paths = pd.DataFrame({expert: wide.apply(lambda row: "|".join(prediction_for(row, expert).values()), axis=1) for expert in EXPERTS})
    for expert in EXPERTS:
        output[f"{expert}__depth"] = depths[expert]
        for label in LABELS:
            output[f"{expert}__label_{label}"] = (labels[expert] == label).astype(float)
        output[f"{expert}__parse_ok"] = wide.get(f"{expert}__parse_ok", "").astype(str).str.lower().isin(["true", "1", "yes"]).astype(float)
        output[f"{expert}__validation_error"] = wide.get(f"{expert}__validation_errors", "").map(_parse_error_count)
        output[f"{expert}__raw_validation_error"] = wide.get(f"{expert}__raw_validation_errors", "").map(_parse_error_count)
        confidence = wide.get(f"{expert}__confidence", "").astype(str).str.lower()
        output[f"{expert}__confidence"] = confidence.map({"low": 0.0, "medium": 0.5, "high": 1.0}).fillna(0.0)
        for numeric in ("top_score", "second_score", "atomic_margin", "episode_margin"):
            output[f"{expert}__{numeric}"] = wide.get(f"{expert}__{numeric}", np.nan).map(_as_float)

    output["assignment_top_consensus"] = labels.apply(lambda row: row.value_counts().max() / len(EXPERTS), axis=1)
    output["assignment_unique_count"] = labels.nunique(axis=1)
    output["depth_range"] = depths.max(axis=1) - depths.min(axis=1)
    for field in ("storyline_id", "episode_id", "atomic_id"):
        values = pd.DataFrame({expert: wide[f"{expert}__{field}"].fillna("").astype(str) for expert in EXPERTS})
        output[f"{field}_top_consensus"] = values.apply(lambda row: row.value_counts().max() / len(EXPERTS), axis=1)
        output[f"{field}_unique_count"] = values.nunique(axis=1)
    output["llm_all_agree"] = (paths.loc[:, list(LLM_EXPERTS)].nunique(axis=1) == 1).astype(float)
    output["retrieval_all_agree"] = (paths.loc[:, list(RETRIEVAL_EXPERTS)].nunique(axis=1) == 1).astype(float)
    output["llm_retrieval_conflict"] = (
        paths.loc[:, list(LLM_EXPERTS)].mode(axis=1).iloc[:, 0]
        != paths.loc[:, list(RETRIEVAL_EXPERTS)].mode(axis=1).iloc[:, 0]
    ).astype(float)
    output["gahel_g_full_cards_agree"] = (paths["gahel_g"] == paths["full_cards"]).astype(float)
    output["gahel_g_s_depth_conflict"] = (depths["gahel_g"] != depths["gahel_s"]).astype(float)
    output["atomic_episode_conflict"] = (
        ((labels == "atomic_exact").any(axis=1)) & ((labels == "episode_only").any(axis=1))
    ).astype(float)
    output["none_linkable_conflict"] = (
        ((labels == "none").any(axis=1)) & ((labels != "none").any(axis=1))
    ).astype(float)
    output["sibling_path_conflict"] = (
        (output["episode_id_top_consensus"] >= 0.5) & (output["atomic_id_top_consensus"] < 0.5)
    ).astype(float)
    media = wide["media_present"] if "media_present" in wide else pd.Series("", index=wide.index)
    length = wide["post_length"] if "post_length" in wide else pd.Series(np.nan, index=wide.index)
    output["media_present"] = media.astype(str).str.lower().isin(["true", "1", "yes"]).astype(float)
    output["post_length"] = length.map(_as_float)
    output["candidate_atomic_count"] = np.nan
    output["candidate_sibling_count"] = np.nan
    if event_cards is not None and event_cards.exists():
        atomics = pd.read_csv(event_cards, dtype=str, keep_default_na=False)
        output["candidate_atomic_count"] = float(len(atomics))
        episodes = atomics["episode_id"].value_counts().to_dict()
        output["candidate_sibling_count"] = wide[f"gahel_g__episode_id"].map(lambda value: float(max(0, episodes.get(normalize_value(value), 0) - 1)))
    return output.replace([np.inf, -np.inf], np.nan)


def rule_probabilities(features: pd.DataFrame, wide: pd.DataFrame) -> np.ndarray:
    """Fixed agreement/margin heuristic with one score per expert, no Gold tuning."""
    scores: list[np.ndarray] = []
    global_margin = pd.concat([features[f"{expert}__atomic_margin"] for expert in RETRIEVAL_EXPERTS], axis=0).dropna()
    scale = float(global_margin.abs().quantile(0.75)) if len(global_margin) else 1.0
    scale = max(scale, 1e-6)
    for expert in EXPERTS:
        path_votes = []
        for _, row in wide.iterrows():
            own = "|".join(prediction_for(row, expert).values())
            path_votes.append(sum("|".join(prediction_for(row, other).values()) == own for other in EXPERTS) / len(EXPERTS))
        margin = features[f"{expert}__atomic_margin"].fillna(0.0).abs().clip(0.0, 3 * scale) / (3 * scale)
        score = 0.10 + 0.40 * np.asarray(path_votes) + 0.20 * features["assignment_top_consensus"].to_numpy() + 0.15 * margin.to_numpy() + 0.10 * features[f"{expert}__parse_ok"].to_numpy() + 0.05 * features[f"{expert}__confidence"].to_numpy()
        scores.append(np.clip(score, 0.001, 0.999))
    return np.column_stack(scores)


def build_estimator(family: str) -> Any:
    """Create a small calibrated correctness estimator with deterministic settings."""
    if family == "logistic":
        base = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)),
        ])
    elif family == "hist_gradient_boosting":
        base = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=7, l2_regularization=1.0, random_state=SEED)
    else:
        raise ValueError(f"Unsupported estimator family: {family}")
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def fit_correctness_model(family: str, x_train: pd.DataFrame, y_train: np.ndarray) -> Any:
    """Fit an estimator or a deterministic constant predictor for degenerate folds."""
    if len(np.unique(y_train)) < 2:
        return {"constant_probability": float(np.mean(y_train))}
    model = build_estimator(family)
    model.fit(x_train.fillna(x_train.median(numeric_only=True)).fillna(0.0), y_train)
    return model


def predict_correctness(model: Any, x: pd.DataFrame, medians: pd.Series) -> np.ndarray:
    """Predict calibrated correctness probability."""
    if isinstance(model, dict):
        return np.full(len(x), model["constant_probability"], dtype=float)
    prepared = x.fillna(medians).fillna(0.0)
    return model.predict_proba(prepared)[:, 1]


def ece_score(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error using uniform bins."""
    total = len(y_true)
    if total == 0:
        return float("nan")
    value = 0.0
    for lower, upper in zip(np.linspace(0, 1, bins, endpoint=False), np.linspace(1 / bins, 1, bins)):
        mask = (probability >= lower) & ((probability < upper) if upper < 1 else (probability <= upper))
        if mask.any():
            value += mask.mean() * abs(probability[mask].mean() - y_true[mask].mean())
    return float(value)


def choose_expert(probabilities: np.ndarray) -> np.ndarray:
    """Choose one expert with a fixed, documented tie-breaking order."""
    priority = np.array([TIE_ORDER.index(expert) for expert in EXPERTS])
    chosen = []
    for row in probabilities:
        best = np.max(row)
        candidates = np.flatnonzero(np.isclose(row, best))
        chosen.append(int(candidates[np.argmin(priority[candidates])]))
    return np.asarray(chosen, dtype=int)


def router_risk(probabilities: np.ndarray, features: pd.DataFrame) -> np.ndarray:
    """Compute a fixed risk score for selective review, calibrated only on Pilot OOF."""
    ordered = np.sort(probabilities, axis=1)
    max_probability = ordered[:, -1]
    probability_margin = ordered[:, -1] - ordered[:, -2]
    conflict = (
        0.20 * features["none_linkable_conflict"].to_numpy()
        + 0.16 * features["atomic_episode_conflict"].to_numpy()
        + 0.10 * features["sibling_path_conflict"].to_numpy()
        + 0.08 * features["gahel_g_s_depth_conflict"].to_numpy()
    )
    return np.clip((1.0 - max_probability) + 0.30 * (1.0 - probability_margin) + conflict, 0.0, 2.0)


def hierarchical_metrics(gold: pd.DataFrame, output: pd.DataFrame, source_column: str = "pool_storyline_id") -> dict[str, float]:
    """Compute full-system metrics; values with no support are returned as NaN."""
    merged = gold.merge(output, on="sample_id", how="inner", validate="one_to_one")
    if len(merged) != len(gold):
        raise ValueError("Prediction coverage is incomplete for the requested Gold set.")
    hem = np.array([exact_match(row, {"assignment_level": row["assignment_level"], "storyline_id": row["storyline_id"], "episode_id": row["episode_id"], "atomic_id": row["atomic_id"]}) for _, row in merged.iterrows()])
    y_true = merged["assignment_level"].map(normalize_label)
    y_pred = merged["assignment_level"].map(normalize_label)
    labels = [label for label in CORE_LABELS if (y_true == label).any()]
    metrics: dict[str, float] = {
        "n": float(len(merged)),
        "HEM": float(np.mean(hem)),
        "assignment_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if labels else float("nan"),
        "none_f1": float(f1_score(y_true == "none", y_pred == "none", zero_division=0)),
        "linkable_f1": float(f1_score(y_true != "none", y_pred != "none", zero_division=0)),
        "hierarchy_violations": float(sum(not valid_output(row["assignment_level"], row["storyline_id"], row["episode_id"], row["atomic_id"]) for _, row in merged.iterrows())),
    }
    for label, key in (("storyline_only", "storyline_accuracy"), ("episode_only", "episode_accuracy"), ("atomic_exact", "atomic_accuracy")):
        mask = y_true == label
        metrics[key] = float(np.mean(hem[mask])) if mask.any() else float("nan")
    if source_column in merged:
        hard = merged[source_column].astype(str).str.contains("HARD_POOL", case=False, na=False) | merged.get("is_hard_pool_source", pd.Series(False, index=merged.index)).astype(str).str.lower().isin(["true", "1"])
        metrics["hard_pool_HEM"] = float(np.mean(hem[hard])) if hard.any() else float("nan")
    else:
        metrics["hard_pool_HEM"] = float("nan")
    return metrics


def paired_bootstrap(left: np.ndarray, right: np.ndarray, seed: int = SEED, repetitions: int = 10_000) -> tuple[float, float, float]:
    """Return mean paired difference and percentile 95% CI."""
    rng = np.random.default_rng(seed)
    difference = left.astype(float) - right.astype(float)
    indices = rng.integers(0, len(difference), size=(repetitions, len(difference)))
    samples = difference[indices].mean(axis=1)
    return float(difference.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def mcnemar_exact(left: np.ndarray, right: np.ndarray) -> tuple[int, int, float]:
    """Return win/loss discordances and exact two-sided McNemar p-value."""
    wins = int(np.sum(left & ~right))
    losses = int(np.sum(~left & right))
    n = wins + losses
    return wins, losses, float(binomtest(min(wins, losses), n=n, p=0.5, alternative="two-sided").pvalue) if n else 1.0


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-adjust ordered p-values while preserving the original order."""
    order = np.argsort(p_values)
    adjusted = np.zeros(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def environment_details() -> dict[str, str]:
    """Return exact local runtime metadata for a freeze manifest."""
    import numpy
    import pandas
    import scipy
    import sklearn

    return {"python": sys.version, "platform": platform.platform(), "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__}
