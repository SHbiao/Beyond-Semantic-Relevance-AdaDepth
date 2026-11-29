from __future__ import annotations

import ast
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

RANDOM_SEED = 20260718
EVENT_CARD_VERSION = "v0.1-pilot"
POLICY_VERSION = "v0.4"
ASSIGNMENT_LABELS = ["atomic_exact", "episode_only", "storyline_only", "multi_event", "none"]
SPECIAL_LABELS = {"N/A", "NONE", "MULTI_EVENT", "AMBIGUOUS"}


@dataclass
class BenchmarkData:
    root: Path
    gold: pd.DataFrame
    storylines: pd.DataFrame
    episodes: pd.DataFrame
    atomics: pd.DataFrame
    candidates: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def _loads_list(value: str) -> list[str]:
    if value is None or value == "":
        return []
    try:
        parsed = json.loads(value)
    except Exception:
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            return [str(value)]
    if isinstance(parsed, list):
        return [str(x) for x in parsed]
    return [str(parsed)]


def load_benchmark_data(dataset_root: str | Path) -> BenchmarkData:
    root = Path(dataset_root)
    gold = _read_csv(root / "annotation" / "gold" / "pilot_gold_v1.0.csv")
    storylines = _read_csv(root / "event_cards" / "storylines.csv")
    episodes = _read_csv(root / "event_cards" / "episodes.csv")
    atomics = _read_csv(root / "event_cards" / "atomic_events.csv")
    candidates = build_atomic_candidates(storylines, episodes, atomics)
    return BenchmarkData(root, gold, storylines, episodes, atomics, candidates)


def build_atomic_candidates(storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame) -> pd.DataFrame:
    story_by_id = storylines.set_index("storyline_id").to_dict("index")
    ep_by_id = episodes.set_index("episode_id").to_dict("index")
    rows = []
    for _, a in atomics.iterrows():
        ep = ep_by_id[a["episode_id"]]
        st = story_by_id[a["storyline_id"]]
        participants = ", ".join(_loads_list(a.get("participants", "")))
        text = "\n".join(
            [
                f"Storyline: {st.get('storyline_name', a['storyline_id'])}.",
                f"Episode: {ep.get('episode_title', a['episode_id'])}.",
                f"Match date and teams: {ep.get('match_date', '')}; {ep.get('teams', '')}.",
                f"Atomic event: {a.get('canonical_summary', '')}.",
                f"Participants: {participants}.",
                f"Event time: {a.get('event_time', '')}.",
                f"Result state: {a.get('result_state', '')}.",
            ]
        )
        rows.append(
            {
                "atomic_event_id": a["atomic_event_id"],
                "episode_id": a["episode_id"],
                "storyline_id": a["storyline_id"],
                "candidate_text": text,
            }
        )
    return pd.DataFrame(rows)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def make_folds(gold: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    y = gold["assignment_level"].to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(np.zeros(len(gold)), y))


def rank_indices(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, axis=1)


def _unique_top(items: list[tuple[str, float]]) -> tuple[str, float, str, float]:
    best: dict[str, float] = {}
    for key, score in items:
        best[key] = max(float(score), best.get(key, -math.inf))
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    first = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ("", -math.inf)
    return first[0], first[1], second[0], second[1]


def predict_with_thresholds(scores: np.ndarray, candidates: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
    cand = candidates.reset_index(drop=True)
    ranked = rank_indices(scores)
    preds = []
    for i in range(scores.shape[0]):
        order = ranked[i]
        top_idx = int(order[0])
        second_idx = int(order[1])
        top_score = float(scores[i, top_idx])
        second_score = float(scores[i, second_idx])
        top = cand.iloc[top_idx]
        second = cand.iloc[second_idx]

        ep_items = [(str(cand.iloc[j]["episode_id"]), float(scores[i, j])) for j in range(len(cand))]
        st_items = [(str(cand.iloc[j]["storyline_id"]), float(scores[i, j])) for j in range(len(cand))]
        best_ep, best_ep_score, second_ep, second_ep_score = _unique_top(ep_items)
        best_st, best_st_score, second_st, second_st_score = _unique_top(st_items)
        ep_margin = best_ep_score - second_ep_score
        atomic_margin = top_score - second_score

        if top_score < params["none_thr"]:
            story, episode, atomic, level = "NONE", "NONE", "NONE", "none"
        elif ep_margin < params["episode_margin_thr"]:
            story, episode, atomic, level = best_st, "N/A", "N/A", "storyline_only"
        elif second_score >= params["multi_second_thr"] and atomic_margin <= params["multi_close_margin"]:
            if str(top["storyline_id"]) == str(second["storyline_id"]):
                story = str(top["storyline_id"])
                episode = str(top["episode_id"]) if str(top["episode_id"]) == str(second["episode_id"]) else "MULTI_EVENT"
            else:
                story, episode = "MULTI_EVENT", "MULTI_EVENT"
            atomic, level = "MULTI_EVENT", "multi_event"
        elif top_score >= params["atomic_thr"] and atomic_margin >= params["atomic_margin_thr"]:
            story = str(top["storyline_id"])
            episode = str(top["episode_id"])
            atomic = str(top["atomic_event_id"])
            level = "atomic_exact"
        else:
            story = str(top["storyline_id"])
            episode = best_ep
            atomic = "N/A"
            level = "episode_only"

        preds.append(
            {
                "pred_storyline_label": story,
                "pred_episode_label": episode,
                "pred_atomic_event_label": atomic,
                "pred_assignment_level": level,
                "top_atomic_event_id": str(top["atomic_event_id"]),
                "top_episode_id": str(top["episode_id"]),
                "top_storyline_id": str(top["storyline_id"]),
                "top_score": top_score,
                "second_atomic_event_id": str(second["atomic_event_id"]),
                "second_score": second_score,
                "atomic_margin": atomic_margin,
                "episode_margin": ep_margin,
            }
        )
    return pd.DataFrame(preds)


def hierarchical_exact(gold: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    return (
        (gold["storyline_label"].to_numpy() == pred["pred_storyline_label"].to_numpy())
        & (gold["episode_label"].to_numpy() == pred["pred_episode_label"].to_numpy())
        & (gold["atomic_event_label"].to_numpy() == pred["pred_atomic_event_label"].to_numpy())
        & (gold["assignment_level"].to_numpy() == pred["pred_assignment_level"].to_numpy())
    )


def atomic_recall_at_k(gold: pd.DataFrame, scores: np.ndarray, candidates: pd.DataFrame, k: int) -> float:
    mask = gold["assignment_level"].to_numpy() == "atomic_exact"
    if mask.sum() == 0:
        return 0.0
    ranked = rank_indices(scores[mask])[:, :k]
    cand_ids = candidates["atomic_event_id"].to_numpy()
    true_ids = gold.loc[mask, "atomic_event_label"].to_numpy()
    hits = [true_ids[i] in cand_ids[ranked[i]] for i in range(len(true_ids))]
    return float(np.mean(hits))


def evaluate_predictions(gold: pd.DataFrame, pred: pd.DataFrame, scores: np.ndarray, candidates: pd.DataFrame) -> dict[str, float]:
    hem_vec = hierarchical_exact(gold, pred)
    concrete_ep_mask = gold["episode_label"].str.startswith("EP").to_numpy()
    episode_labels = sorted([x for x in candidates["episode_id"].unique()])
    hard_mask = gold["sample_stratum"].to_numpy() == "B_hard_pool"
    return {
        "hierarchical_exact_match": float(np.mean(hem_vec)),
        "assignment_macro_f1": float(
            f1_score(
                gold["assignment_level"],
                pred["pred_assignment_level"],
                labels=ASSIGNMENT_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "episode_macro_f1": float(
            f1_score(
                gold.loc[concrete_ep_mask, "episode_label"],
                pred.loc[concrete_ep_mask, "pred_episode_label"],
                labels=episode_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "atomic_recall_at_1": atomic_recall_at_k(gold, scores, candidates, 1),
        "atomic_recall_at_3": atomic_recall_at_k(gold, scores, candidates, 3),
        "none_detection_f1": float(
            f1_score(
                gold["assignment_level"].eq("none"),
                pred["pred_assignment_level"].eq("none"),
                zero_division=0,
            )
        ),
        "hard_pool_hierarchical_exact_match": float(np.mean(hem_vec[hard_mask])) if hard_mask.any() else 0.0,
    }


def _grid_values(values: np.ndarray, quantiles: Iterable[float], add_zero: bool = False) -> list[float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return [0.0]
    vals = {float(np.quantile(clean, q)) for q in quantiles}
    if add_zero:
        vals.add(0.0)
    vals.add(float(clean.min()) - 1e-6)
    vals.add(float(clean.max()) + 1e-6)
    return sorted(vals)


def select_thresholds(scores: np.ndarray, candidates: pd.DataFrame, gold: pd.DataFrame, train_idx: np.ndarray) -> dict[str, float]:
    train_scores = scores[train_idx]
    ranked = rank_indices(train_scores)
    top_scores = train_scores[np.arange(train_scores.shape[0]), ranked[:, 0]]
    second_scores = train_scores[np.arange(train_scores.shape[0]), ranked[:, 1]]
    atomic_margins = top_scores - second_scores

    # Episode margins from preliminary zero-threshold pass.
    prelim = predict_with_thresholds(
        train_scores,
        candidates,
        {
            "none_thr": float(top_scores.min()) - 1,
            "episode_margin_thr": 0.0,
            "atomic_thr": float(top_scores.min()) - 1,
            "atomic_margin_thr": 0.0,
            "multi_second_thr": float(second_scores.max()) + 1,
            "multi_close_margin": -1.0,
        },
    )
    ep_margins = prelim["episode_margin"].to_numpy()
    train_gold = gold.iloc[train_idx].reset_index(drop=True)
    levels = train_gold["assignment_level"].to_numpy()

    none_scores = top_scores[levels == "none"]
    link_scores = top_scores[levels != "none"]
    if len(none_scores) and len(link_scores):
        none_thr = float((np.quantile(none_scores, 0.70) + np.quantile(link_scores, 0.20)) / 2)
    else:
        none_thr = float(np.quantile(top_scores, 0.20))

    concrete_ep = train_gold["episode_label"].str.startswith("EP").to_numpy()
    if concrete_ep.any():
        episode_margin_thr = float(np.quantile(ep_margins[concrete_ep], 0.15))
    else:
        episode_margin_thr = float(np.quantile(ep_margins, 0.15))
    episode_margin_thr = max(0.0, episode_margin_thr)

    atomic_mask = levels == "atomic_exact"
    if atomic_mask.any():
        atomic_thr = float(np.quantile(top_scores[atomic_mask], 0.20))
        atomic_margin_thr = float(np.quantile(atomic_margins[atomic_mask], 0.20))
    else:
        atomic_thr = float(np.quantile(top_scores, 0.75))
        atomic_margin_thr = float(np.quantile(atomic_margins, 0.50))

    multi_mask = levels == "multi_event"
    if multi_mask.any():
        multi_second_thr = float(np.quantile(second_scores[multi_mask], 0.25))
        multi_close_margin = float(np.quantile(atomic_margins[multi_mask], 0.75))
    else:
        multi_second_thr = float(np.quantile(second_scores, 0.85))
        multi_close_margin = float(np.quantile(atomic_margins, 0.15))

    return {
        "none_thr": none_thr,
        "episode_margin_thr": episode_margin_thr,
        "atomic_thr": atomic_thr,
        "atomic_margin_thr": max(0.0, atomic_margin_thr),
        "multi_second_thr": multi_second_thr,
        "multi_close_margin": max(0.0, multi_close_margin),
    }


def run_cross_validated_thresholding(
    model_name: str,
    scores: np.ndarray,
    data: BenchmarkData,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    folds = make_folds(data.gold)
    all_pred = []
    fold_summaries = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, 1):
        params = select_thresholds(scores, data.candidates, data.gold, train_idx)
        pred = predict_with_thresholds(scores[test_idx], data.candidates, params)
        gold_fold = data.gold.iloc[test_idx].reset_index(drop=True)
        metrics = evaluate_predictions(gold_fold, pred, scores[test_idx], data.candidates)
        pred.insert(0, "fold", fold_id)
        pred.insert(1, "sample_id", gold_fold["sample_id"].to_numpy())
        pred.insert(2, "text", gold_fold["text"].to_numpy())
        pred.insert(3, "gold_assignment_level", gold_fold["assignment_level"].to_numpy())
        pred.insert(4, "gold_storyline_label", gold_fold["storyline_label"].to_numpy())
        pred.insert(5, "gold_episode_label", gold_fold["episode_label"].to_numpy())
        pred.insert(6, "gold_atomic_event_label", gold_fold["atomic_event_label"].to_numpy())
        all_pred.append(pred)
        fold_summaries.append({"fold": fold_id, **metrics, **{f"param_{k}": v for k, v in params.items()}})

    predictions = pd.concat(all_pred, ignore_index=True).sort_values("sample_id")
    gold_ordered = data.gold.set_index("sample_id").loc[predictions["sample_id"]].reset_index()
    score_order = data.gold.reset_index().set_index("sample_id").loc[predictions["sample_id"]]["index"].to_numpy()
    metrics = evaluate_predictions(gold_ordered, predictions, scores[score_order], data.candidates)
    summary: dict[str, object] = {
        "model_name": model_name,
        "random_seed": RANDOM_SEED,
        "n_records": int(len(data.gold)),
        "n_atomic_candidates": int(len(data.candidates)),
        "metrics": metrics,
        "folds": fold_summaries,
        "prediction_assignment_distribution": dict(Counter(predictions["pred_assignment_level"])),
        "gold_assignment_distribution": dict(Counter(data.gold["assignment_level"])),
    }
    predictions.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_summaries).to_csv(output / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    with (output / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return predictions, summary
