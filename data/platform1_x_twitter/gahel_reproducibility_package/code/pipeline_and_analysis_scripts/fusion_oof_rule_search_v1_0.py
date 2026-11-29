from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import fusion_complementarity_analysis_v1_0 as comp
import fusion_override_diagnostics_v1_0 as diag


OUT = comp.BASE / "34_fusion_oof_rule_search_v1_0"
SEED = 2026072303
FOLDS = 5
METHODS = comp.METHODS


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
            writer.writerow({c: row.get(c, "") for c in columns})


def max_signature_vote(df: pd.DataFrame) -> pd.Series:
    counts = []
    for _, row in df.iterrows():
        values = [row[f"{m}_signature"] for m in METHODS]
        counts.append(max(values.count(v) for v in set(values)))
    return pd.Series(counts, index=df.index)


def rule_stats(df: pd.DataFrame, mask: pd.Series, selected_method: str) -> dict:
    subset = df[mask].copy()
    if len(subset) == 0:
        return {"covered_n": 0, "rescued_n": 0, "harmed_n": 0, "net_gain_n": 0, "selected_HEM": "", "gahel_g_HEM": ""}
    rescued = (~subset["gahel_g_correct"]) & subset[f"{selected_method}_correct"]
    harmed = subset["gahel_g_correct"] & (~subset[f"{selected_method}_correct"])
    return {
        "covered_n": int(len(subset)),
        "rescued_n": int(rescued.sum()),
        "harmed_n": int(harmed.sum()),
        "net_gain_n": int(rescued.sum() - harmed.sum()),
        "selected_HEM": float(subset[f"{selected_method}_correct"].mean()),
        "gahel_g_HEM": float(subset["gahel_g_correct"].mean()),
    }


def apply_rule(df: pd.DataFrame, mask: pd.Series, selected_method: str) -> pd.Series:
    correct = df["gahel_g_correct"].copy()
    correct.loc[mask] = df.loc[mask, f"{selected_method}_correct"]
    return correct


def candidate_rules(train: pd.DataFrame) -> list[dict]:
    q = {}
    for method in ["bge", "cross_encoder", "bm25"]:
        for field in ["atomic_margin", "episode_margin", "top_score"]:
            col = f"{method}_{field}"
            q[col] = {p: float(train[col].quantile(p)) for p in [0.25, 0.5, 0.75, 0.9]}

    rules: list[dict] = []

    def add(name: str, selected: str, fn: Callable[[pd.DataFrame], pd.Series]) -> None:
        rules.append({"rule_name": name, "selected_method": selected, "mask_fn": fn})

    # Retrieval override: require agreement among retrieval experts, then optionally margin thresholds.
    for p in [0.25, 0.5, 0.75, 0.9]:
        add(
            f"retrieval_cross_bge_same_signature_margin_p{int(p*100)}",
            "cross_encoder",
            lambda d, p=p: (d["cross_encoder_signature"] == d["bge_signature"])
            & (d["cross_encoder_signature"] != d["gahel_g_signature"])
            & (d["cross_encoder_atomic_margin"] >= q["cross_encoder_atomic_margin"][p])
            & (d["bge_atomic_margin"] >= q["bge_atomic_margin"][p]),
        )
        add(
            f"retrieval_cross_bge_same_episode_margin_p{int(p*100)}",
            "cross_encoder",
            lambda d, p=p: (d["cross_encoder_storyline"].map(comp.clean) == d["bge_storyline"].map(comp.clean))
            & (d["cross_encoder_episode"].map(comp.clean) == d["bge_episode"].map(comp.clean))
            & (d["cross_encoder_signature"] != d["gahel_g_signature"])
            & (d["cross_encoder_label_norm"].isin(["atomic_exact", "episode_only"]))
            & (d["bge_label_norm"].isin(["atomic_exact", "episode_only"]))
            & (d["cross_encoder_episode_margin"] >= q["cross_encoder_episode_margin"][p])
            & (d["bge_episode_margin"] >= q["bge_episode_margin"][p]),
        )

    # Scope-like retrieval override is intentionally tested but expected to be risky.
    for p in [0.5, 0.75, 0.9]:
        add(
            f"retrieval_bge_cross_none_g_linkable_margin_p{int(p*100)}",
            "bge",
            lambda d, p=p: (d["gahel_g_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"]))
            & (d["bge_label_norm"] == "none")
            & (d["cross_encoder_label_norm"] == "none")
            & (d["bge_top_score"] <= q["bge_top_score"][p])
            & (d["cross_encoder_top_score"] <= q["cross_encoder_top_score"][p]),
        )

    # Granularity backoff: GA-HEL-S must be a parent of GA-HEL-G.
    for p in [0.25, 0.5, 0.75, 0.9]:
        add(
            f"backoff_g_atomic_s_parent_low_bge_margin_p{int(p*100)}",
            "gahel_s",
            lambda d, p=p: (d["gahel_g_label_norm"] == "atomic_exact")
            & (d["gahel_s_label_norm"] == "episode_only")
            & pd.Series([diag.is_ancestor_or_same(s, g) for s, g in zip(d["gahel_s_signature"], d["gahel_g_signature"])], index=d.index)
            & (d["bge_atomic_margin"] <= q["bge_atomic_margin"][p]),
        )
        add(
            f"backoff_g_atomic_s_parent_low_cross_margin_p{int(p*100)}",
            "gahel_s",
            lambda d, p=p: (d["gahel_g_label_norm"] == "atomic_exact")
            & (d["gahel_s_label_norm"] == "episode_only")
            & pd.Series([diag.is_ancestor_or_same(s, g) for s, g in zip(d["gahel_s_signature"], d["gahel_g_signature"])], index=d.index)
            & (d["cross_encoder_atomic_margin"] <= q["cross_encoder_atomic_margin"][p]),
        )
        add(
            f"backoff_g_atomic_s_parent_vote_le3_margin_p{int(p*100)}",
            "gahel_s",
            lambda d, p=p: (d["gahel_g_label_norm"] == "atomic_exact")
            & (d["gahel_s_label_norm"] == "episode_only")
            & pd.Series([diag.is_ancestor_or_same(s, g) for s, g in zip(d["gahel_s_signature"], d["gahel_g_signature"])], index=d.index)
            & (max_signature_vote(d) <= 3)
            & (d["cross_encoder_atomic_margin"] <= q["cross_encoder_atomic_margin"][p]),
        )

    add(
        "backoff_g_atomic_s_parent_no_threshold",
        "gahel_s",
        lambda d: (d["gahel_g_label_norm"] == "atomic_exact")
        & (d["gahel_s_label_norm"] == "episode_only")
        & pd.Series([diag.is_ancestor_or_same(s, g) for s, g in zip(d["gahel_s_signature"], d["gahel_g_signature"])], index=d.index),
    )
    return rules


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = diag.load_with_scores()
    y_strata = df["gold_label_norm"].astype(str)
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_rows = []
    pred_rows = []
    final_correct = pd.Series(index=df.index, dtype=bool)

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, y_strata), start=1):
        train = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()
        candidates = []
        for rule in candidate_rules(train):
            train_mask = rule["mask_fn"](train)
            train_stats = rule_stats(train, train_mask, rule["selected_method"])
            if train_stats["covered_n"] < 5:
                continue
            train_precision = train_stats["rescued_n"] / max(1, train_stats["covered_n"])
            train_harm = train_stats["harmed_n"] / max(1, train_stats["covered_n"])
            candidates.append({**rule, **train_stats, "train_switch_precision": train_precision, "train_harm_rate": train_harm})

        # Prefer positive net gain, then low harm, then coverage. Fallback to no-op.
        candidates = sorted(
            candidates,
            key=lambda r: (r["net_gain_n"], -r["harmed_n"], r["rescued_n"], r["covered_n"]),
            reverse=True,
        )
        chosen = candidates[0] if candidates and candidates[0]["net_gain_n"] > 0 else None
        if chosen is None:
            test_correct = test["gahel_g_correct"].copy()
            fold_rows.append(
                {
                    "fold": fold,
                    "chosen_rule": "NO_OP_GAHEL_G",
                    "selected_method": "gahel_g",
                    "train_covered_n": 0,
                    "train_rescued_n": 0,
                    "train_harmed_n": 0,
                    "train_net_gain_n": 0,
                    "test_covered_n": 0,
                    "test_rescued_n": 0,
                    "test_harmed_n": 0,
                    "test_net_gain_n": 0,
                    "test_HEM_after_rule": round(float(test_correct.mean()), 6),
                    "test_gahel_g_HEM": round(float(test["gahel_g_correct"].mean()), 6),
                }
            )
            for idx in test.index:
                final_correct.loc[idx] = bool(test_correct.loc[idx])
                pred_rows.append({"clean_gold_candidate_id": df.loc[idx, "clean_gold_candidate_id"], "fold": fold, "selected_method": "gahel_g", "rule": "NO_OP_GAHEL_G", "selected_correct": bool(test_correct.loc[idx])})
            continue

        test_mask = chosen["mask_fn"](test)
        test_stats = rule_stats(test, test_mask, chosen["selected_method"])
        test_correct = apply_rule(test, test_mask, chosen["selected_method"])
        fold_rows.append(
            {
                "fold": fold,
                "chosen_rule": chosen["rule_name"],
                "selected_method": chosen["selected_method"],
                "train_covered_n": chosen["covered_n"],
                "train_rescued_n": chosen["rescued_n"],
                "train_harmed_n": chosen["harmed_n"],
                "train_net_gain_n": chosen["net_gain_n"],
                "test_covered_n": test_stats["covered_n"],
                "test_rescued_n": test_stats["rescued_n"],
                "test_harmed_n": test_stats["harmed_n"],
                "test_net_gain_n": test_stats["net_gain_n"],
                "test_HEM_after_rule": round(float(test_correct.mean()), 6),
                "test_gahel_g_HEM": round(float(test["gahel_g_correct"].mean()), 6),
            }
        )
        for idx in test.index:
            selected_method = chosen["selected_method"] if bool(test_mask.loc[idx]) else "gahel_g"
            final_correct.loc[idx] = bool(test_correct.loc[idx])
            pred_rows.append({"clean_gold_candidate_id": df.loc[idx, "clean_gold_candidate_id"], "fold": fold, "selected_method": selected_method, "rule": chosen["rule_name"] if selected_method != "gahel_g" else "GAHEL_G_DEFAULT", "selected_correct": bool(test_correct.loc[idx])})

    summary = [
        {
            "diagnostic": "single_rule_per_fold_oof",
            "n": len(df),
            "HEM": round(float(final_correct.mean()), 6),
            "gahel_g_HEM": round(float(df["gahel_g_correct"].mean()), 6),
            "gain_vs_gahel_g": round(float(final_correct.mean() - df["gahel_g_correct"].mean()), 6),
            "folds_non_decreasing_n": sum(r["test_HEM_after_rule"] >= r["test_gahel_g_HEM"] for r in fold_rows),
            "total_test_rescued_n": sum(int(r["test_rescued_n"]) for r in fold_rows),
            "total_test_harmed_n": sum(int(r["test_harmed_n"]) for r in fold_rows),
            "net_gain_n": sum(int(r["test_net_gain_n"]) for r in fold_rows),
        }
    ]

    write_csv(OUT / "oof_rule_search_summary_v1_0.csv", summary, list(summary[0].keys()))
    write_csv(OUT / "oof_rule_search_fold_details_v1_0.csv", fold_rows, list(fold_rows[0].keys()))
    write_csv(OUT / "oof_rule_search_predictions_v1_0.csv", pred_rows, list(pred_rows[0].keys()))
    report = "# Fusion OOF Rule Search v1.0\n\n"
    report += "Each fold selects at most one positive-net-gain rule using only the other four folds, then applies it to the held-out fold. This is a development diagnostic, not an independent test.\n\n"
    report += "## Summary\n\n"
    report += pd.DataFrame(summary).to_markdown(index=False)
    report += "\n\n## Fold Details\n\n"
    report += pd.DataFrame(fold_rows).to_markdown(index=False)
    (OUT / "oof_rule_search_report_v1_0.md").write_text(report, encoding="utf-8")

    manifest = {
        "version": "fusion_oof_rule_search_v1.0",
        "status": "development_diagnostic_not_frozen_method",
        "created_at": now_iso(),
        "folds": FOLDS,
        "seed": SEED,
        "summary_sha256": sha256_file(OUT / "oof_rule_search_summary_v1_0.csv"),
        "fold_details_sha256": sha256_file(OUT / "oof_rule_search_fold_details_v1_0.csv"),
    }
    (OUT / "oof_rule_search_manifest_v1_0.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
