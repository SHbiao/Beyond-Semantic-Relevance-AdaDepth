"""Test Ontology-Gap-Aware AdaDepth (ZERO tuned parameters, ZERO Gold labels):
  w_prompt(e, a) = 0.5 * d_lex(e, a)            if |A_e| == 1 (single-child branch -> low-gap prior, [0.0, 0.5])
                 = 0.5 + 0.5 * d_lex(e, a)      if |A_e| >= 2 (multi-child branch  -> high-gap prior, [0.5, 1.0])
  S_AdaDepth(p; e, a) = (1 - w_prompt) * z(L_cal) + w_prompt * z(Prompt)
  Threshold: Null-Anchored Prevalence Quantile tau_Ada = Q_{1 - pi_L}(S_AdaDepth), where pi_L = mean(L_cal >= 0).
Also compares against equal-weight (0.5/0.5) and individual baselines across X-Exp, X-Pil, HN-320, HN-160.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade")
from prototype_adadepth import load_dataset, robust_z, full_hem_vec, mcnemar_p, ret_at_od_frac

# Need n_siblings on HN datasets too! Let's load it cleanly from hns_child_cands.jsonl
import json
from pathlib import Path
import pandas as pd

HN_FREEZE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\pre_gold_predictions_frozen")
hn_sib_map = {
    r["uid"]: int(r["n_siblings"])
    for r in (json.loads(l) for l in (HN_FREEZE / "hns_child_cands.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
}


def main() -> None:
    for dname in ["X_Exp", "X_Pil", "HN_320", "HN_160"]:
        print(f"\n==================== {dname} ====================")
        for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
            df, base_non, tot_n = load_dataset(dname, prefix)
            if "n_siblings" not in df.columns:
                df["n_siblings"] = df["candidate_id"].map(hn_sib_map).astype(int)
            dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
            y = df.loc[dec, "keep_ok"].to_numpy(int)
            pos_tot = int(df["keep_ok"].sum())
            od_raw = int((df["gold_label"] == "episode_only").sum())
            bo_hem = (base_non + int(df["backoff_ok"].sum())) / tot_n
            orig_hem = (base_non + pos_tot) / tot_n
            v_bo = full_hem_vec(df, np.zeros(len(df), dtype=bool), base_non, tot_n)
            v_orig = full_hem_vec(df, np.ones(len(df), dtype=bool), base_non, tot_n)

            d_lex = df["d_lex"].to_numpy(float)
            is_multi = (df["n_siblings"].to_numpy(int) >= 1).astype(float)
            w_gap = 0.5 * is_multi + 0.5 * d_lex  # Strictly in [0, 1], zero hyperparameters!

            z_l = robust_z(df["L_cal"].to_numpy(float))
            z_sym = robust_z(df["SymDiff"].to_numpy(float))
            z_dir = robust_z(df["Direct_AB"].to_numpy(float))
            z_prm = 0.5 * (z_sym + z_dir)

            keep_l0 = df["L_cal"].to_numpy(float) >= 0.0
            k_keep = int(keep_l0.sum())

            print(f"\n[{mname}] mean(w_gap)={w_gap.mean():.3f} | pi_L={k_keep}/{len(df)} | Orig={orig_hem:.4f} | AllBO={bo_hem:.4f}")
            for cname, sc in [
                ("L_cal (single)", df["L_cal"].to_numpy(float)),
                ("SymDiff (single)", df["SymDiff"].to_numpy(float)),
                ("Direct_AB (single)", df["Direct_AB"].to_numpy(float)),
                ("AdaDepth-Dual [w_gap + pi_L]", (1.0 - w_gap) * z_l + w_gap * z_prm),
                ("AdaDepth-Sym  [w_gap + pi_L]", (1.0 - w_gap) * z_l + w_gap * z_sym),
                ("AdaDepth-Dir  [w_gap + pi_L]", (1.0 - w_gap) * z_l + w_gap * z_dir),
                ("Fixed-0.5     [0.5   + pi_L]", 0.5 * z_l + 0.5 * z_prm),
            ]:
                auc = roc_auc_score(y, sc[dec])
                r25, _ = ret_at_od_frac(df, sc, 0.25)
                r50, _ = ret_at_od_frac(df, sc, 0.50)
                if cname.endswith("(single)"):
                    km = sc >= 0.0
                else:
                    km = np.zeros(len(df), dtype=bool) if k_keep == 0 else (np.ones(len(df), dtype=bool) if k_keep >= len(df) else (sc >= np.sort(sc)[-k_keep]))
                v = full_hem_vec(df, km, base_non, tot_n)
                hem = float(v.mean())
                p_bo = mcnemar_p(v, v_bo)
                p_or = mcnemar_p(v, v_orig)
                ret = int((km & (df["keep_ok"] == 1)).sum())
                od = int((km & (df["gold_label"] == "episode_only")).sum())
                print(f"  {cname:30s} | AUC={auc:.4f} | R@25={r25:3d}/{pos_tot:<3d} | R@50={r50:3d}/{pos_tot:<3d} | HEM={hem:.4f} (vsBO {hem-bo_hem:+.4f} p={p_bo:.3g} | vsOrig {hem-orig_hem:+.4f} p={p_or:.3g}) | Ret={ret:3d} OD={od:3d}")


if __name__ == "__main__":
    main()
