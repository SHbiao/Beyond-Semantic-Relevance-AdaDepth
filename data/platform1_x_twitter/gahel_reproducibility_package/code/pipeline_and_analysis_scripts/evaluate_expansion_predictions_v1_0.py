from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
GOLD_DIR = BASE / "28_expansion_clean_gold_annotation_v1_0" / "29_expansion_clean_gold_v1_0"
PRED_DIR = BASE / "27_blind_predictions_v1_0" / "predictions"
OUT = BASE / "30_expansion_model_evaluation_v1_0"

METHODS = ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]
LABELS = ["atomic_exact", "episode_only", "storyline_only", "none"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(v: object) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"nan", "n/a", "na", "none", "null"} else s


def norm_label(v: object) -> str:
    s = clean(v)
    if s in LABELS:
        return s
    if s == "multi_event":
        return "multi_event"
    return s or "none"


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


def f1_for_label(y_true: list[str], y_pred: list[str], label: str) -> float:
    tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
    fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
    fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def binary_f1(y_true_bool: list[bool], y_pred_bool: list[bool]) -> float:
    tp = sum(t and p for t, p in zip(y_true_bool, y_pred_bool))
    fp = sum((not t) and p for t, p in zip(y_true_bool, y_pred_bool))
    fn = sum(t and (not p) for t, p in zip(y_true_bool, y_pred_bool))
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def exact_match(row: pd.Series) -> bool:
    gl = row["gold_label_norm"]
    pl = row["pred_label_norm"]
    if gl != pl:
        return False
    if gl == "none":
        return True
    if clean(row["gold_storyline_id"]) != clean(row["predicted_storyline_ids"]):
        return False
    if gl in {"episode_only", "atomic_exact"} and clean(row["gold_episode_id"]) != clean(row["predicted_episode_ids"]):
        return False
    if gl == "atomic_exact" and clean(row["gold_atomic_id"]) != clean(row["predicted_atomic_ids"]):
        return False
    return True


def path_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gold_label_norm"] = df["gold_label"].map(norm_label)
    df["pred_label_norm"] = df["predicted_label"].map(norm_label)
    df["hem"] = df.apply(exact_match, axis=1)
    df["gold_linkable"] = df["gold_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"])
    df["pred_linkable"] = df["pred_label_norm"].isin(["atomic_exact", "episode_only", "storyline_only"])
    df["storyline_match_if_gold_linkable"] = df.apply(lambda r: clean(r["gold_storyline_id"]) == clean(r["predicted_storyline_ids"]) if r["gold_linkable"] else False, axis=1)
    df["episode_match_if_gold_episode_known"] = df.apply(lambda r: clean(r["gold_episode_id"]) == clean(r["predicted_episode_ids"]) if r["gold_label_norm"] in {"episode_only", "atomic_exact"} else False, axis=1)
    df["atomic_match_if_gold_atomic"] = df.apply(lambda r: clean(r["gold_atomic_id"]) == clean(r["predicted_atomic_ids"]) if r["gold_label_norm"] == "atomic_exact" else False, axis=1)
    return df


def metrics_for(df: pd.DataFrame, method: str, split_name: str) -> dict:
    df = path_flags(df)
    y_true = df["gold_label_norm"].tolist()
    y_pred = df["pred_label_norm"].tolist()
    gold_atomic = df[df["gold_label_norm"] == "atomic_exact"]
    gold_episode_known = df[df["gold_label_norm"].isin(["episode_only", "atomic_exact"])]
    gold_linkable = df[df["gold_linkable"]]
    hard = df[df["is_hard_pool_source"].astype(str).str.lower().isin(["true", "1"])]
    return {
        "split": split_name,
        "method": method,
        "n": len(df),
        "HEM": round(float(df["hem"].mean()), 4) if len(df) else "",
        "assignment_macro_f1": round(sum(f1_for_label(y_true, y_pred, l) for l in LABELS) / len(LABELS), 4),
        "none_f1": round(f1_for_label(y_true, y_pred, "none"), 4),
        "linkable_f1": round(binary_f1(df["gold_linkable"].tolist(), df["pred_linkable"].tolist()), 4),
        "storyline_acc_gold_linkable": round(float(gold_linkable["storyline_match_if_gold_linkable"].mean()), 4) if len(gold_linkable) else "",
        "episode_acc_gold_episode_known": round(float(gold_episode_known["episode_match_if_gold_episode_known"].mean()), 4) if len(gold_episode_known) else "",
        "atomic_acc_gold_atomic": round(float(gold_atomic["atomic_match_if_gold_atomic"].mean()), 4) if len(gold_atomic) else "",
        "hard_pool_HEM": round(float(hard["hem"].mean()), 4) if len(hard) else "",
        "gold_atomic_n": len(gold_atomic),
        "gold_none_n": int((df["gold_label_norm"] == "none").sum()),
        "prediction_failed_n": int((df["execution_status"] == "failed_before_gold").sum()) if "execution_status" in df else 0,
    }


def confusion_rows(df: pd.DataFrame, method: str, split_name: str) -> list[dict]:
    df = path_flags(df)
    rows = []
    for (g, p), n in Counter(zip(df["gold_label_norm"], df["pred_label_norm"])).items():
        rows.append({"split": split_name, "method": method, "gold_label": g, "predicted_label": p, "count": n})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0.csv")
    audited = pd.read_csv(GOLD_DIR / "expansion_clean_gold_v1_0_audited_subset.csv")
    audited_ids = set(audited["clean_gold_candidate_id"].astype(str))

    metric_rows = []
    confusion = []
    for method in METHODS:
        pred = pd.read_csv(PRED_DIR / f"{method}_predictions_650.csv")
        merged = gold.merge(pred, on=["clean_gold_candidate_id", "tweet_id"], how="left", suffixes=("", "_pred"))
        merged.to_csv(OUT / f"{method}_joined_full_expansion.csv", index=False, encoding="utf-8-sig")
        audited_merged = merged[merged["clean_gold_candidate_id"].astype(str).isin(audited_ids)].copy()
        audited_merged.to_csv(OUT / f"{method}_joined_audited_subset.csv", index=False, encoding="utf-8-sig")

        metric_rows.append(metrics_for(merged, method, "full_expansion"))
        metric_rows.append(metrics_for(audited_merged, method, "audited_subset"))
        confusion.extend(confusion_rows(merged, method, "full_expansion"))
        confusion.extend(confusion_rows(audited_merged, method, "audited_subset"))

    cols = list(metric_rows[0].keys())
    write_csv(OUT / "expansion_evaluation_metrics_v1_0.csv", metric_rows, cols)
    write_csv(OUT / "expansion_evaluation_confusion_counts_v1_0.csv", confusion, ["split", "method", "gold_label", "predicted_label", "count"])
    write_csv(OUT / "expansion_evaluation_metrics_full_only_v1_0.csv", [r for r in metric_rows if r["split"] == "full_expansion"], cols)
    write_csv(OUT / "expansion_evaluation_metrics_audited_subset_v1_0.csv", [r for r in metric_rows if r["split"] == "audited_subset"], cols)

    report = "# Expansion Model Evaluation v1.0\n\n"
    report += "Predictions were frozen before human Gold labels. Metrics were computed after `expansion_clean_gold_v1.0` freeze.\n\n"
    report += "## Full Expansion\n\n"
    full = pd.DataFrame([r for r in metric_rows if r["split"] == "full_expansion"])
    report += full[["method", "n", "HEM", "assignment_macro_f1", "none_f1", "linkable_f1", "storyline_acc_gold_linkable", "episode_acc_gold_episode_known", "atomic_acc_gold_atomic", "hard_pool_HEM"]].to_markdown(index=False)
    report += "\n\n## Audited Subset\n\n"
    aud = pd.DataFrame([r for r in metric_rows if r["split"] == "audited_subset"])
    report += aud[["method", "n", "HEM", "assignment_macro_f1", "none_f1", "linkable_f1", "storyline_acc_gold_linkable", "episode_acc_gold_episode_known", "atomic_acc_gold_atomic", "hard_pool_HEM"]].to_markdown(index=False)
    (OUT / "expansion_evaluation_report_v1_0.md").write_text(report, encoding="utf-8")

    hash_rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in {"expansion_evaluation_file_hashes.csv", "expansion_evaluation_manifest.json"}:
            hash_rows.append({"relative_path": str(p.relative_to(OUT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_csv(OUT / "expansion_evaluation_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    manifest = {
        "version": "expansion_model_evaluation_v1.0",
        "status": "computed_after_gold_freeze",
        "created_at": now_iso(),
        "gold_dependency": str(GOLD_DIR / "expansion_clean_gold_v1_0_manifest.json").replace("\\", "/"),
        "blind_prediction_dependency": str(BASE / "27_blind_predictions_v1_0" / "private" / "blind_predictions_manifest.json").replace("\\", "/"),
        "methods": METHODS,
        "file_hashes_sha256": sha256_file(OUT / "expansion_evaluation_file_hashes.csv"),
    }
    (OUT / "expansion_evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(metric_rows).to_string(index=False))


if __name__ == "__main__":
    main()
