"""Test ZERO-PARAMETER Anisotropy-Corrected Granularity-Gap Gate g_sem(e,a) for AdaDepth:
  g_sem(e,a) = 1 - clip((sim_pc(e,a) - s_null_mean(e,a)) / (1 - s_null_mean(e,a)), 0, 1)
Strictly zero labels, zero tuned parameters!
Evaluates across X_Exp, X_Pil, HN_320, HN_160 for both Qwen2.5-7B and Phi-4-mini.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade")
from prototype_adadepth import (
    X_SYNC, X_OUT, HN_FREEZE, load_jsonl, load_dataset, robust_z, full_hem_vec, mcnemar_p, ret_at_od_frac
)


def attach_null_sim(df: pd.DataFrame, dname: str, prefix: str) -> pd.DataFrame:
    if dname in ("X_Exp", "X_Pil"):
        c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
        sim_tc_col = [c for c in c_lay.columns if c.endswith("_mean_sim_tc")][-1]
        margin_col = [c for c in c_lay.columns if c.endswith("_mean_margin_cp")][-1]
        c_lay["sim_tp"] = c_lay[sim_tc_col] - c_lay[margin_col]
        c_lay["s_null_avg"] = 0.5 * (c_lay[sim_tc_col] + c_lay["sim_tp"])
        c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
        m = c_lay.groupby("pair_id", as_index=False)["s_null_avg"].mean()
        return df.merge(m, on="pair_id", how="left")
    else:
        c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
        sim_tc_col = [c for c in c_lay.columns if c.endswith("_mean_sim_tc")][-1]
        margin_col = [c for c in c_lay.columns if c.endswith("_mean_margin_cp")][-1]
        c_lay["sim_tp"] = c_lay[sim_tc_col] - c_lay[margin_col]
        c_lay["s_null_avg"] = 0.5 * (c_lay[sim_tc_col] + c_lay["sim_tp"])
        c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        m = c_lay.groupby("neutral_pair_id", as_index=False)["s_null_avg"].mean()
        return df.merge(m, on="neutral_pair_id", how="left")


def main() -> None:
    for dname in ["X_Exp", "X_Pil", "HN_320", "HN_160"]:
        print(f"\n==================== {dname} ====================")
        for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
            df, base_non, tot_n = load_dataset(dname, prefix)
            df = attach_null_sim(df, dname, prefix)
            dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
            y = df.loc[dec, "keep_ok"].to_numpy(int)
            pos_tot = int(df["keep_ok"].sum())
            od_raw = int((df["gold_label"] == "episode_only").sum())
            bo_hem = (base_non + int(df["backoff_ok"].sum())) / tot_n
            v_bo = full_hem_vec(df, np.zeros(len(df), dtype=bool), base_non, tot_n)

            # Anisotropy-corrected semantic gap g_sem in [0, 1]
            denom = np.maximum(1.0 - df["s_null_avg"].to_numpy(float), 1e-4)
            norm_sim = np.clip((df["sim_pc"].to_numpy(float) - df["s_null_avg"].to_numpy(float)) / denom, 0.0, 1.0)
            g_sem = 1.0 - norm_sim
            # Combined card-intrinsic gap: geometric/arithmetic blend of g_sem and d_lex
            g_comb = 0.5 * g_sem + 0.5 * df["d_lex"].to_numpy(float)

            z_l = robust_z(df["L_cal"].to_numpy(float))
            z_sym = robust_z(df["SymDiff"].to_numpy(float))
            z_dir = robust_z(df["Direct_AB"].to_numpy(float))
            z_prm = 0.5 * (z_sym + z_dir)

            keep_l0 = df["L_cal"].to_numpy(float) >= 0.0
            k_keep = int(keep_l0.sum())

            print(f"\n[{mname}] s_null={df['s_null_avg'].mean():.3f} | g_sem mean={g_sem.mean():.3f} [{g_sem.min():.2f},{g_sem.max():.2f}] | g_comb={g_comb.mean():.3f} | pi_L={k_keep}/{len(df)} | AllBO={bo_hem:.4f}")
            for cname, w_p, prm in [
                ("AdaDepth-Sem (g_sem, Dual)", g_sem, z_prm),
                ("AdaDepth-Sem (g_sem, Sym)", g_sem, z_sym),
                ("AdaDepth-Comb (0.5sem+0.5lex, Dual)", g_comb, z_prm),
                ("AdaDepth-Comb (0.5sem+0.5lex, Sym)", g_comb, z_sym),
                ("AdaDepth-Sqrt (sqrt(g_sem), Dual)", np.sqrt(g_sem), z_prm),
                ("AdaDepth-Fixed0.5 (Dual)", np.full_like(g_sem, 0.5), z_prm),
            ]:
                sc = (1.0 - w_p) * z_l + w_p * prm
                auc = roc_auc_score(y, sc[dec])
                r25, _ = ret_at_od_frac(df, sc, 0.25)
                r50, _ = ret_at_od_frac(df, sc, 0.50)
                if k_keep == 0:
                    km = np.zeros(len(df), dtype=bool)
                elif k_keep >= len(df):
                    km = np.ones(len(df), dtype=bool)
                else:
                    km = sc >= np.sort(sc)[-k_keep]
                v = full_hem_vec(df, km, base_non, tot_n)
                hem = float(v.mean())
                p_bo = mcnemar_p(v, v_bo)
                ret = int((km & (df["keep_ok"] == 1)).sum())
                od = int((km & (df["gold_label"] == "episode_only")).sum())
                print(f"  {cname:36s} | AUC={auc:.4f} | R@25={r25:3d}/{pos_tot:<3d} | R@50={r50:3d}/{pos_tot:<3d} | HEM={hem:.4f} (vsBO {hem-bo_hem:+.4f}, p={p_bo:.4g}) | Ret={ret:3d}/{pos_tot:<3d} | OD={od:3d}/{od_raw:<3d}")


if __name__ == "__main__":
    main()
