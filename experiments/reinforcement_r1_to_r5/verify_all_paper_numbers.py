"""Verify every single benchmark count, IAA number, and metric across Platform 1 (X) and Platform 2 (HN)
before writing the two LaTeX manuscripts so zero discrepancies can slip through.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_CARDS = HN_BASE / "event_cards_v1_frozen"
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
HN_DUAL = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_audited_dual_160_v1.0.csv"

# 1. X/Twitter local_id_map active atomics & single/multi-child split
x_map = pd.read_csv(X_SYNC / "local_id_map.csv", keep_default_na=False)
print("=== PLATFORM 1 (X/TWITTER EXPANSION) ===")
print("n_cands:", len(x_map), "unique pred_atomic_id:", x_map["pred_atomic_id"].nunique(),
      "unique pred_episode_id:", x_map["pred_episode_id"].nunique())
print("single_child cands:", int((x_map["n_siblings"] == 0).sum()),
      "multi_child cands:", int((x_map["n_siblings"] >= 1).sum()))
print("KeepOK:", int(x_map["keep_ok"].sum()), "BackoffOK:", int(x_map["backoff_ok"].sum()),
      "OD_raw (gold==episode_only):", int((x_map["gold_label"] == "episode_only").sum()))
sc = x_map[x_map["n_siblings"] == 0]
print("Single-child BackoffOK:", int(sc["backoff_ok"].sum()), "/", int(x_map["backoff_ok"].sum()),
      f"({100*sc['backoff_ok'].sum()/x_map['backoff_ok'].sum():.1f}%)")
# Check T2 free-form audit
t2 = pd.DataFrame([json.loads(l) for l in (X_OUT / "t2_evid_cmp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
print("T2 keys:", list(t2.columns), "n:", len(t2))
m_t2 = x_map.merge(t2, on="uid")
dec_t2 = m_t2[(m_t2["keep_ok"] == 1) | (m_t2["backoff_ok"] == 1)]
for col in [c for c in t2.columns if "score" in c or "margin" in c or "prob" in c or "conf" in c or "child" in c]:
    if pd.api.types.is_numeric_dtype(dec_t2[col]):
        print(f"  T2 col {col}: AUC={roc_auc_score(dec_t2['keep_ok'], dec_t2[col]):.4f}")
for col in ["parent_evid_found", "child_evid_found", "verdict", "child_quote"]:
    if col in m_t2.columns:
        print(f"  T2 {col} value counts:", m_t2[col].value_counts().head(5).to_dict())

# 2. HN Stories card & gold stats
sl = pd.read_csv(HN_CARDS / "storylines_hn_v1.0_frozen.csv")
ep = pd.read_csv(HN_CARDS / "episodes_hn_v1.0_frozen.csv")
ae = pd.read_csv(HN_CARDS / "atomic_events_hn_v1.0_frozen.csv")
inc = pd.read_csv(HN_CARDS / "card_incremental_assertion_hn_v1.0_frozen.csv")
gold320 = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
gold160 = pd.read_csv(HN_DUAL, dtype=str, keep_default_na=False)
gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
master = pd.read_csv(HN_BASE / "private_master" / "hns_locked_queue_480_master.csv", dtype=str, keep_default_na=False)
col_man = json.loads((HN_BASE / "hn_stories_collection_manifest.json").read_text(encoding="utf-8"))

print("\n=== PLATFORM 2 (HN STORIES) ===")
print("Collection manifest summary:", {k: v for k, v in col_man.items() if not isinstance(v, (list, dict))})
if "pool_counts" in col_man:
    print("Pool counts:", col_man["pool_counts"])
print(f"Cards: SL={len(sl)}, EP={len(ep)}, AE={len(ae)}")
ep_child_cnts = ae.groupby("episode_id").size()
print("EP single-child:", int((ep_child_cnts == 1).sum()), "multi-child:", int((ep_child_cnts > 1).sum()))
print("AE pre_gold_granularity_gap counts:", inc["pre_gold_granularity_gap"].value_counts().to_dict())
print("Gold-320 label counts:", gold320["assignment_level"].value_counts().to_dict())
print("Gold-320 provenance counts:", gold320["annotation_provenance"].value_counts().to_dict())
print("Gold-160 label counts:", gold160["assignment_level"].value_counts().to_dict())
print("Gold-160 provenance counts:", gold160["annotation_provenance"].value_counts().to_dict())
print("master cols:", list(master.columns))
pcol = [c for c in master.columns if "pool" in c.lower()][0]
cp1_m = gold320.merge(master[["candidate_id", pcol]], on="candidate_id", how="left")
print("CP1-320 by pool:", cp1_m[pcol].value_counts().to_dict())
print("CP1-320 median words:", float(gold320["text_clean"].apply(lambda s: len(s.split())).median()))

# Also check HN Stories Direct_AB & SymDiff across granularity gaps & single/multi-child for both models
full = gold320.merge(gen, on="candidate_id")
cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
cands = cands.merge(inc[["atomic_event_id", "pre_gold_granularity_gap", "n_active_siblings"]],
                    left_on="pred_atomic_id", right_on="atomic_event_id", how="left", suffixes=("", "_c"))
for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
    d_dir = pd.DataFrame([json.loads(l) for l in (HN_FREEZE / f"{prefix}_hns_direct.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    d_sym = pd.DataFrame([json.loads(l) for l in (HN_FREEZE / f"{prefix}_hns_sym_nli.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    df = cands.merge(d_dir[["uid", "margin_b_minus_a"]], left_on="candidate_id", right_on="uid").merge(
        d_sym[["uid", "sym_diff_c_minus_p"]], on="uid"
    )
    dec = df[(df["keep_ok"] == 1) | (df["backoff_ok"] == 1)]
    print(f"\nHN {mname} gap stratification (Direct_AB / SymDiff):")
    for g in ["low", "medium", "high"]:
        s = dec[dec["pre_gold_granularity_gap"] == g]
        print(f"  gap={g:6s} (n={len(s):2d}, pos={int(s['keep_ok'].sum()):2d}): Direct={roc_auc_score(s['keep_ok'], s['margin_b_minus_a']):.4f} | SymDiff={roc_auc_score(s['keep_ok'], s['sym_diff_c_minus_p']):.4f}")
    for tag, cond in [("single_child", dec["n_active_siblings"] == 0), ("multi_child", dec["n_active_siblings"] >= 1)]:
        s = dec[cond]
        if s["keep_ok"].nunique() == 2:
            print(f"  {tag:12s} (n={len(s):2d}, pos={int(s['keep_ok'].sum()):2d}): Direct={roc_auc_score(s['keep_ok'], s['margin_b_minus_a']):.4f} | SymDiff={roc_auc_score(s['keep_ok'], s['sym_diff_c_minus_p']):.4f}")
        else:
            print(f"  {tag:12s} (n={len(s):2d}, pos={int(s['keep_ok'].sum()):2d}): single class")
