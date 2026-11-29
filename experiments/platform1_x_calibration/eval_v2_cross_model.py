"""Unified cross-model, cross-dataset (Expansion 299 + Pilot 35) evaluator.
Tests:
  1. Single-Child vs Multi-Child ROC-AUC across Direct, Symmetric NLI, and Multi-Layer Representation Margins
  2. Zero-Parameter Topology-Aware Rule (single_child -> layer_sim >= 0, multi_child -> direct >= 0)
  3. Blind Pilot generalization (all 35 multi-child)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SYNC_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
OUT_DIR = SYNC_DIR / "remote_out"


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def eval_split(dataset_name: str, id_map_path: Path, base_non_at: int, total_n: int, model_tag: str, direct_file: str) -> None:
    id_map = pd.read_csv(id_map_path, keep_default_na=False)
    p_dir = OUT_DIR / direct_file
    p_sym = OUT_DIR / f"{model_tag}_sym_nli.jsonl"
    p_lay = OUT_DIR / f"{model_tag}_layer_sim.jsonl"
    if not (p_dir.exists() and p_sym.exists() and p_lay.exists()):
        print(f"[skip] {model_tag} ({dataset_name}): waiting for files")
        return

    df = id_map.merge(load_jsonl(p_dir)[["uid", "margin_b_minus_a"]], on="uid")
    df = df.merge(load_jsonl(p_sym)[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
    lay = load_jsonl(p_lay)
    margin_cols = [c for c in lay.columns if c.endswith("_margin_cp")]
    df = df.merge(lay[["uid"] + margin_cols], on="uid")

    dec = df[(df["keep_ok"] == 1) | (df["backoff_ok"] == 1)]
    print(f"\n================ {dataset_name} | {model_tag} (n={len(df)}, decisive={len(dec)}) ================")

    # Check AUC overall, single-child, multi-child
    score_cols = ["margin_b_minus_a", "sym_diff_c_minus_p", "child_yes_margin"] + margin_cols
    print(f"{'Signal':26s} | {'All AUC':>8s} | {'Single AUC':>10s} | {'Multi AUC':>9s} | {'ZeroThr HEM':>11s} | {'RetAt':>7s} | {'RemOD':>7s}")
    print("-" * 96)
    sc_sub = dec[dec["n_siblings"] == 0]
    mc_sub = dec[dec["n_siblings"] > 0]
    pos_tot = int(df["keep_ok"].sum())
    od_tot = int((df["gold_label"] == "episode_only").sum())

    for col in score_cols:
        a_all = roc_auc_score(dec["keep_ok"], dec[col]) if dec["keep_ok"].nunique() == 2 else float("nan")
        a_sc = roc_auc_score(sc_sub["keep_ok"], sc_sub[col]) if len(sc_sub) > 0 and sc_sub["keep_ok"].nunique() == 2 else float("nan")
        a_mc = roc_auc_score(mc_sub["keep_ok"], mc_sub[col]) if len(mc_sub) > 0 and mc_sub["keep_ok"].nunique() == 2 else float("nan")
        keep = df[col].to_numpy(dtype=float) >= 0.0
        ret = int((keep & (df["keep_ok"] == 1)).sum())
        resc = int(((~keep) & (df["backoff_ok"] == 1)).sum())
        od = int((keep & (df["gold_label"] == "episode_only")).sum())
        hem = (base_non_at + ret + resc) / total_n
        print(f"{col:26s} | {a_all:8.4f} | {a_sc:10.4f} | {a_mc:9.4f} | {hem:11.4f} | {ret:3d}/{pos_tot:<3d} | {od:3d}/{od_tot:<3d}")

    # Test Zero-Parameter Topology-Aware Rule using last-layer mean pooling (same as v1) and mid-late mean pooling
    last_mean_col = [c for c in margin_cols if c.endswith("_mean_margin_cp")][-1]
    keep_topo = np.where(df["n_siblings"] == 0, df[last_mean_col] >= 0.0, df["margin_b_minus_a"] >= 0.0)
    ret = int((keep_topo & (df["keep_ok"] == 1)).sum())
    resc = int(((~keep_topo) & (df["backoff_ok"] == 1)).sum())
    od = int((keep_topo & (df["gold_label"] == "episode_only")).sum())
    hem_topo = (base_non_at + ret + resc) / total_n
    print(f"--> Topology-Aware Zero-Param (0-sib:{last_mean_col}>=0, >=1-sib:direct>=0): HEM={hem_topo:.4f} | RetAt={ret}/{pos_tot} | RescEp={resc} | RemOD={od}/{od_tot}")


def main() -> None:
    eval_split("Expansion-299", SYNC_DIR / "local_id_map.csv", 113, 497, "m7b_exp", "t1_direct.jsonl")
    eval_split("Pilot-35 (BLIND)", SYNC_DIR / "pilot_local_id_map.csv", 127, 200, "m7b_pil", "m7b_pil_direct.jsonl")
    eval_split("Expansion-299", SYNC_DIR / "local_id_map.csv", 113, 497, "m4b_exp", "m4b_exp_direct.jsonl")
    eval_split("Pilot-35 (BLIND)", SYNC_DIR / "pilot_local_id_map.csv", 127, 200, "m4b_pil", "m4b_pil_direct.jsonl")


if __name__ == "__main__":
    main()
