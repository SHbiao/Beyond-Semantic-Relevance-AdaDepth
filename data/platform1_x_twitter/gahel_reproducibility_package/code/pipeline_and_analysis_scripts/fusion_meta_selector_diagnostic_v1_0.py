from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import fusion_complementarity_analysis_v1_0 as base


OUT = base.OUT
METHODS = base.METHODS
SEED = 2026072302
FOLDS = 5


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def depth(label: str) -> int:
    if label == "none":
        return 0
    if label == "storyline_only":
        return 1
    if label == "episode_only":
        return 2
    if label == "atomic_exact":
        return 3
    return -1


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    for method in METHODS:
        feat[f"{method}_label"] = df[f"{method}_label_norm"].astype(str)
        feat[f"{method}_depth"] = df[f"{method}_label_norm"].map(depth).astype(int)
        feat[f"{method}_is_none"] = (df[f"{method}_label_norm"] == "none").astype(int)
        feat[f"{method}_is_non_core"] = (~df[f"{method}_label_norm"].isin(base.LABELS)).astype(int)

    max_signature_votes = []
    max_label_votes = []
    distinct_signatures = []
    distinct_labels = []
    for _, row in df.iterrows():
        sig_counts = Counter(row[f"{m}_signature"] for m in METHODS)
        label_counts = Counter(row[f"{m}_label_norm"] for m in METHODS)
        max_signature_votes.append(max(sig_counts.values()))
        max_label_votes.append(max(label_counts.values()))
        distinct_signatures.append(len(sig_counts))
        distinct_labels.append(len(label_counts))
    feat["max_signature_vote_count"] = max_signature_votes
    feat["max_label_vote_count"] = max_label_votes
    feat["distinct_signature_count"] = distinct_signatures
    feat["distinct_label_count"] = distinct_labels

    for i, left in enumerate(METHODS):
        for right in METHODS[i + 1 :]:
            feat[f"{left}__{right}__same_label"] = (df[f"{left}_label_norm"] == df[f"{right}_label_norm"]).astype(int)
            feat[f"{left}__{right}__same_signature"] = (df[f"{left}_signature"] == df[f"{right}_signature"]).astype(int)
    return feat


def model_pipeline(feature_df: pd.DataFrame) -> Pipeline:
    categorical = [c for c in feature_df.columns if c.endswith("_label")]
    numeric = [c for c in feature_df.columns if c not in categorical]
    transformer = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    return Pipeline(
        [
            ("features", transformer),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = base.load_combined()
    features = build_feature_frame(df)
    fold_key = df["gold_label_norm"].astype(str)
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    scores = pd.DataFrame(index=df.index, columns=METHODS, dtype=float)
    for method in METHODS:
        y = df[f"{method}_correct"].astype(int).to_numpy()
        if y.min() == y.max():
            scores[method] = float(y[0])
            continue
        for train_idx, test_idx in skf.split(features, fold_key):
            pipe = model_pipeline(features)
            pipe.fit(features.iloc[train_idx], y[train_idx])
            scores.iloc[test_idx, scores.columns.get_loc(method)] = pipe.predict_proba(features.iloc[test_idx])[:, 1]

    selected_methods = scores.idxmax(axis=1)
    selected_correct = np.array([bool(df.loc[idx, f"{method}_correct"]) for idx, method in selected_methods.items()])
    selected_signature = [df.loc[idx, f"{method}_signature"] for idx, method in selected_methods.items()]
    selected_label = [df.loc[idx, f"{method}_label_norm"] for idx, method in selected_methods.items()]

    prediction_rows = []
    for idx, row in df.iterrows():
        method = selected_methods.loc[idx]
        prediction_rows.append(
            {
                "clean_gold_candidate_id": row["clean_gold_candidate_id"],
                "fold_selector_selected_method": method,
                "selected_label": selected_label[idx],
                "selected_signature": selected_signature[idx],
                "selected_correct": bool(selected_correct[idx]),
                "gahel_g_correct": bool(row["gahel_g_correct"]),
                "full_cards_llm_correct": bool(row["full_cards_llm_correct"]),
                "cross_encoder_correct": bool(row["cross_encoder_correct"]),
                "bge_correct": bool(row["bge_correct"]),
                "bm25_correct": bool(row["bm25_correct"]),
                "gahel_s_correct": bool(row["gahel_s_correct"]),
                "max_selector_score": round(float(scores.loc[idx, method]), 6),
            }
        )

    selector_hem = float(selected_correct.mean())
    rows = [
        {
            "diagnostic": "five_fold_oof_logistic_selector",
            "n": len(df),
            "HEM": round(selector_hem, 6),
            "gain_vs_gahel_g": round(selector_hem - float(df["gahel_g_correct"].mean()), 6),
            "gain_vs_full_cards": round(selector_hem - float(df["full_cards_llm_correct"].mean()), 6),
            "selected_bm25_n": int((selected_methods == "bm25").sum()),
            "selected_bge_n": int((selected_methods == "bge").sum()),
            "selected_cross_encoder_n": int((selected_methods == "cross_encoder").sum()),
            "selected_full_cards_llm_n": int((selected_methods == "full_cards_llm").sum()),
            "selected_gahel_s_n": int((selected_methods == "gahel_s").sum()),
            "selected_gahel_g_n": int((selected_methods == "gahel_g").sum()),
        }
    ]
    for method in METHODS:
        rows.append(
            {
                "diagnostic": f"base_{method}",
                "n": len(df),
                "HEM": round(float(df[f"{method}_correct"].mean()), 6),
                "gain_vs_gahel_g": round(float(df[f"{method}_correct"].mean() - df["gahel_g_correct"].mean()), 6),
                "gain_vs_full_cards": round(float(df[f"{method}_correct"].mean() - df["full_cards_llm_correct"].mean()), 6),
            }
        )

    write_csv(OUT / "meta_selector_oof_diagnostic_summary_v1_0.csv", rows, list(rows[0].keys()))
    write_csv(OUT / "meta_selector_oof_predictions_v1_0.csv", prediction_rows, list(prediction_rows[0].keys()))
    report = "# Fusion Meta-selector OOF Diagnostic v1.0\n\n"
    report += "Five-fold out-of-fold logistic meta-selector on the 497 Expansion development labels. Features exclude Gold provenance, Storyline source, Hard Pool flags, and annotation metadata. This is a development diagnostic, not an independent test result.\n\n"
    report += pd.DataFrame(rows).to_markdown(index=False)
    report += "\n"
    (OUT / "meta_selector_oof_diagnostic_report_v1_0.md").write_text(report, encoding="utf-8")

    manifest = {
        "version": "fusion_meta_selector_oof_diagnostic_v1.0",
        "status": "development_diagnostic_not_independent_test",
        "created_at": now_iso(),
        "folds": FOLDS,
        "seed": SEED,
        "feature_policy": "prediction labels, prediction depths, and inter-method agreement only; no provenance/storyline/hard-pool/gold-source features",
        "summary_sha256": sha256_file(OUT / "meta_selector_oof_diagnostic_summary_v1_0.csv"),
        "predictions_sha256": sha256_file(OUT / "meta_selector_oof_predictions_v1_0.csv"),
    }
    (OUT / "meta_selector_oof_manifest_v1_0.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
