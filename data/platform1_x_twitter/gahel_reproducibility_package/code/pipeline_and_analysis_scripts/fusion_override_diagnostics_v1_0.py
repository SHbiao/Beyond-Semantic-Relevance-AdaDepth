from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import fusion_complementarity_analysis_v1_0 as comp


BASE = comp.BASE
PRED_DIR = BASE / "27_blind_predictions_v1_0" / "predictions"
OUT = BASE / "33_fusion_error_mode_decomposition_v1_0"
METHODS = comp.METHODS
RETRIEVAL = ["bm25", "bge", "cross_encoder"]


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


def parse_json(value: object) -> dict:
    try:
        return json.loads(str(value))
    except Exception:
        return {}


def load_with_scores() -> pd.DataFrame:
    df = comp.load_combined()
    for method in RETRIEVAL:
        pred = pd.read_csv(PRED_DIR / f"{method}_predictions_650.csv")
        pred = pred[["clean_gold_candidate_id", "tweet_id", "structured_output", "raw_score"]].copy()
        parsed = pred["structured_output"].map(parse_json)
        pred[f"{method}_top_score"] = parsed.map(lambda x: x.get("top_score", np.nan))
        pred[f"{method}_second_score"] = parsed.map(lambda x: x.get("second_score", np.nan))
        pred[f"{method}_atomic_margin"] = parsed.map(lambda x: x.get("atomic_margin", np.nan))
        pred[f"{method}_episode_margin"] = parsed.map(lambda x: x.get("episode_margin", np.nan))
        pred[f"{method}_top_atomic_event_id"] = parsed.map(lambda x: x.get("top_atomic_event_id", ""))
        pred[f"{method}_second_atomic_event_id"] = parsed.map(lambda x: x.get("second_atomic_event_id", ""))
        pred = pred.drop(columns=["structured_output"]).rename(columns={"raw_score": f"{method}_raw_score"})
        df = df.merge(pred, on=["clean_gold_candidate_id", "tweet_id"], how="left", validate="one_to_one")
    return df


def is_ancestor_or_same(parent_sig: str, child_sig: str) -> bool:
    p = parent_sig.split("|")
    c = child_sig.split("|")
    if len(p) != 4 or len(c) != 4:
        return False
    pl, ps, pe, pa = p
    cl, cs, ce, ca = c
    if pl == "none" or cl == "none":
        return pl == cl
    if ps != cs:
        return False
    if pl == "storyline_only":
        return True
    if pl == "episode_only":
        return pe and pe == ce
    if pl == "atomic_exact":
        return pe == ce and pa == ca
    return False


def switch_stats(df: pd.DataFrame, mask: pd.Series, selected_method: str, rule_name: str) -> dict:
    subset = df[mask].copy()
    base_correct = subset["gahel_g_correct"] if len(subset) else pd.Series(dtype=bool)
    selected_correct = subset[f"{selected_method}_correct"] if len(subset) else pd.Series(dtype=bool)
    rescued = (~base_correct) & selected_correct
    harmed = base_correct & (~selected_correct)
    unchanged_correct = base_correct & selected_correct
    unchanged_wrong = (~base_correct) & (~selected_correct)
    return {
        "rule_name": rule_name,
        "selected_method": selected_method,
        "covered_n": int(len(subset)),
        "rescued_n": int(rescued.sum()),
        "harmed_n": int(harmed.sum()),
        "net_gain_n": int(rescued.sum() - harmed.sum()),
        "switch_precision": round(float(rescued.sum() / max(1, len(subset))), 6),
        "harm_rate": round(float(harmed.sum() / max(1, len(subset))), 6),
        "covered_gahel_g_HEM": round(float(base_correct.mean()), 6) if len(subset) else "",
        "covered_selected_HEM": round(float(selected_correct.mean()), 6) if len(subset) else "",
        "unchanged_correct_n": int(unchanged_correct.sum()),
        "unchanged_wrong_n": int(unchanged_wrong.sum()),
    }


def retrieval_diagnostics(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    rows = []
    rules = []
    for method in ["bge", "cross_encoder", "bm25"]:
        mask = (~df["gahel_g_correct"]) & df[f"{method}_correct"]
        group = df[mask]
        rows.append(
            {
                "retrieval_method": method,
                "gahel_g_wrong_method_correct_n": int(mask.sum()),
                "method_correct_total_n": int(df[f"{method}_correct"].sum()),
                "method_unique_correct_n": int((mask & ~df[[f"{m}_correct" for m in METHODS if m not in {method, "gahel_g"}]].any(axis=1)).sum()),
                "median_atomic_margin_when_rescue": round(float(group[f"{method}_atomic_margin"].median()), 6) if len(group) else "",
                "median_episode_margin_when_rescue": round(float(group[f"{method}_episode_margin"].median()), 6) if len(group) else "",
                "p75_atomic_margin_when_rescue": round(float(group[f"{method}_atomic_margin"].quantile(0.75)), 6) if len(group) else "",
            }
        )

    both_correct = (~df["gahel_g_correct"]) & df["bge_correct"] & df["cross_encoder_correct"]
    both_same_sig = df["bge_signature"] == df["cross_encoder_signature"]
    rows.append(
        {
            "retrieval_method": "bge_and_cross",
            "gahel_g_wrong_method_correct_n": int(both_correct.sum()),
            "method_correct_total_n": "",
            "method_unique_correct_n": "",
            "median_atomic_margin_when_rescue": "",
            "median_episode_margin_when_rescue": "",
            "p75_atomic_margin_when_rescue": "",
            "same_exact_path_when_both_rescue_n": int((both_correct & both_same_sig).sum()),
        }
    )

    candidate_masks = {
        "cross_bge_same_signature": both_same_sig,
        "cross_bge_same_signature_and_g_diff": both_same_sig & (df["bge_signature"] != df["gahel_g_signature"]),
        "cross_bge_same_signature_high_margin": both_same_sig
        & (df["bge_atomic_margin"] >= df["bge_atomic_margin"].quantile(0.75))
        & (df["cross_encoder_atomic_margin"] >= df["cross_encoder_atomic_margin"].quantile(0.75)),
        "cross_bge_same_parent_episode": (df["bge_storyline"] == df["cross_encoder_storyline"])
        & (df["bge_episode"] == df["cross_encoder_episode"])
        & (df["bge_label_norm"].isin(["atomic_exact", "episode_only"]))
        & (df["cross_encoder_label_norm"].isin(["atomic_exact", "episode_only"])),
        "bge_none_cross_none_g_linkable": (df["bge_label_norm"] == "none")
        & (df["cross_encoder_label_norm"] == "none")
        & (df["gahel_g_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"])),
    }
    for name, mask in candidate_masks.items():
        selected = "bge" if "none" in name else "cross_encoder"
        rules.append(switch_stats(df, mask, selected, name))
    return rows, rules


def backoff_diagnostics(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    rows = []
    masks = {
        "gahel_s_rescues_gahel_g": (~df["gahel_g_correct"]) & df["gahel_s_correct"],
        "gahel_s_unique_correct": df["gahel_s_correct"] & ~df[[f"{m}_correct" for m in METHODS if m != "gahel_s"]].any(axis=1),
        "g_atomic_s_parent_episode": (df["gahel_g_label_norm"] == "atomic_exact")
        & (df["gahel_s_label_norm"] == "episode_only")
        & [
            is_ancestor_or_same(s, g)
            for s, g in zip(df["gahel_s_signature"], df["gahel_g_signature"])
        ],
        "g_episode_s_parent_storyline": (df["gahel_g_label_norm"] == "episode_only")
        & (df["gahel_s_label_norm"] == "storyline_only")
        & [
            is_ancestor_or_same(s, g)
            for s, g in zip(df["gahel_s_signature"], df["gahel_g_signature"])
        ],
    }
    for name, mask in masks.items():
        mask = pd.Series(mask, index=df.index) if not isinstance(mask, pd.Series) else mask
        group = df[mask]
        rows.append(
            {
                "pattern": name,
                "n": int(mask.sum()),
                "gahel_g_correct_n": int(group["gahel_g_correct"].sum()),
                "gahel_s_correct_n": int(group["gahel_s_correct"].sum()),
                "gold_atomic_n": int((group["gold_label_norm"] == "atomic_exact").sum()),
                "gold_episode_n": int((group["gold_label_norm"] == "episode_only").sum()),
                "gold_storyline_n": int((group["gold_label_norm"] == "storyline_only").sum()),
                "gold_none_n": int((group["gold_label_norm"] == "none").sum()),
            }
        )

    rules = [
        switch_stats(
            df,
            pd.Series(masks["g_atomic_s_parent_episode"], index=df.index),
            "gahel_s",
            "backoff_atomic_to_gahel_s_parent_episode",
        ),
        switch_stats(
            df,
            pd.Series(masks["g_episode_s_parent_storyline"], index=df.index),
            "gahel_s",
            "backoff_episode_to_gahel_s_parent_storyline",
        ),
        switch_stats(
            df,
            (df["gahel_g_label_norm"] == "atomic_exact") & (df["gahel_s_label_norm"] == "episode_only"),
            "gahel_s",
            "backoff_atomic_to_any_gahel_s_episode",
        ),
    ]
    return rows, rules


def harm_matrix(df: pd.DataFrame) -> list[dict]:
    rows = []
    for method in METHODS:
        if method == "gahel_g":
            continue
        rows.append(switch_stats(df, pd.Series([True] * len(df), index=df.index), method, f"always_switch_to_{method}"))
    return rows


def make_report(retrieval: list[dict], retrieval_rules: list[dict], backoff: list[dict], backoff_rules: list[dict], harm: list[dict]) -> str:
    report = "# Fusion Error Mode Decomposition v1.0\n\n"
    report += "This diagnostic uses frozen Expansion Gold and frozen pre-Gold predictions. It does not select or freeze a fusion method.\n\n"
    report += "## Retrieval Coverage\n\n"
    report += pd.DataFrame(retrieval).to_markdown(index=False)
    report += "\n\n## Retrieval Override Candidate Rules\n\n"
    report += pd.DataFrame(retrieval_rules).to_markdown(index=False)
    report += "\n\n## GA-HEL-S Backoff Patterns\n\n"
    report += pd.DataFrame(backoff).to_markdown(index=False)
    report += "\n\n## Backoff Candidate Rules\n\n"
    report += pd.DataFrame(backoff_rules).to_markdown(index=False)
    report += "\n\n## Harm Matrix\n\n"
    report += pd.DataFrame(harm).to_markdown(index=False)
    report += "\n\n## Reading\n\n"
    report += "- A useful fusion rule must have positive net_gain_n and low harm_rate under OOF or confirmation testing.\n"
    report += "- Retrieval margins are available from frozen structured outputs for BM25, BGE, and Cross-encoder.\n"
    report += "- Rules shown here are diagnostics only; thresholds are not selected for deployment in this file.\n"
    return report


def write_hashes_and_manifest() -> None:
    hash_rows = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"error_mode_file_hashes.csv", "error_mode_manifest.json"}:
            hash_rows.append(
                {
                    "relative_path": str(path.relative_to(OUT)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    write_csv(OUT / "error_mode_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    manifest = {
        "version": "fusion_error_mode_decomposition_v1.0",
        "status": "diagnostic_only_no_fusion_rule_selected",
        "created_at": now_iso(),
        "input_prediction_dir": "27_blind_predictions_v1_0/predictions",
        "input_evaluation_dir": "30_expansion_model_evaluation_v1_0",
        "file_hashes_sha256": sha256_file(OUT / "error_mode_file_hashes.csv"),
    }
    (OUT / "error_mode_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_with_scores()
    retrieval, retrieval_rules = retrieval_diagnostics(df)
    backoff, backoff_rules = backoff_diagnostics(df)
    harm = harm_matrix(df)

    write_csv(OUT / "retrieval_coverage_diagnostics_v1_0.csv", retrieval, list(retrieval[0].keys()))
    write_csv(OUT / "retrieval_override_candidate_rules_v1_0.csv", retrieval_rules, list(retrieval_rules[0].keys()))
    write_csv(OUT / "gahel_s_backoff_diagnostics_v1_0.csv", backoff, list(backoff[0].keys()))
    write_csv(OUT / "backoff_candidate_rules_v1_0.csv", backoff_rules, list(backoff_rules[0].keys()))
    write_csv(OUT / "harm_matrix_v1_0.csv", harm, list(harm[0].keys()))

    report = make_report(retrieval, retrieval_rules, backoff, backoff_rules, harm)
    (OUT / "fusion_error_mode_decomposition_report_v1_0.md").write_text(report, encoding="utf-8")
    write_hashes_and_manifest()
    print(report)


if __name__ == "__main__":
    main()
