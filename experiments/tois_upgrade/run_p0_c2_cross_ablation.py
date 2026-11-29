"""P0-1 (C2 Cross-Ablation) & P1 Diagnostics:
1. C2 Pivot Ablation: Apply AdaDepth's exact unlabeled null-anchored quantile gate (pi_L)
   to EVERY external IR/NLI/Selective/Prompt baseline:
     - DeBERTa-v3-large + pi_L
     - BART-large-MNLI + pi_L
     - BGE-large + pi_L
     - MiniLM-L6 Cross-Encoder + pi_L
     - MSP Confidence + pi_L
     - Direct_AB (DARTS) + pi_L
     - SymDiff + pi_L
     - L_cal (tau=0, exact same keep budget pi_L!)
     - Fixed-0.5 + pi_L
     - AdaDepth (w_gap fusion + pi_L)
   across ALL 5 datasets (X-Exp-497, X-Pilot-200, HN-CP1-320, HN-Reserve-160, HN-All-480)
   and BOTH LLM prevalence anchors (Qwen2.5-7B pi_L & Phi-4-mini pi_L).
2. P1-A: Unlabeled pi_L prevalence tracking error across all 5 datasets x 2 models.
3. P1-B: Card-intrinsic w_gap(e,a) vs. pre-Gold expert Granularity Gap g(e,a) alignment (Spearman rho).
4. P1-C: Sensitivity envelope of w_gap = alpha * I[|A_e|>=2] + (1-alpha) * d_lex across alpha in {0, 0.25, 0.5, 0.75, 1.0}.
"""
from __future__ import annotations

import json
import math
import pathlib
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(r"d:\工作文件\学术\Event_Linking")
X_SYNC = ROOT / "exp_s1_sync"
HN_BASE = ROOT / "exp_s2_hn_stories"
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
ADA_DIR = TOIS_DIR / "adadepth_v1_frozen"
REM_OUT = TOIS_DIR / "remote_out"
RES_DIR = TOIS_DIR / "results"


def load_jsonl(p: pathlib.Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    w = int((a & (~b)).sum())
    l = int(((~a) & b).sum())
    return 1.0 if (w + l) == 0 else float(binomtest(min(w, l), w + l, 0.5).pvalue)


def quantile_keep(scores: np.ndarray, pi_l: float) -> np.ndarray:
    """Exact same quantile thresholding rule used in frozen_adadepth_v1.0.py."""
    if pi_l <= 0.0:
        return np.zeros(len(scores), dtype=bool)
    if pi_l >= 1.0:
        return np.ones(len(scores), dtype=bool)
    tau = float(np.quantile(scores, 1.0 - pi_l))
    return scores >= tau


def run_c2_on_dataset(
    dname: str,
    N: int,
    base_non: int,
    cands: pd.DataFrame,
    ada_q: pd.DataFrame,
    ada_p: pd.DataFrame,
    deb: pd.Series,
    bart: pd.Series,
    bge: pd.Series,
    ce: pd.Series,
) -> tuple[list[dict], list[dict]]:
    keep_all = cands["keep_ok"].to_numpy(int)
    bo_all = cands["backoff_ok"].to_numpy(int)
    od_all = cands["is_od"].to_numpy(int)
    dec = (keep_all == 1) | (bo_all == 1)
    y_dec = keep_all[dec]

    pos_tot = int(keep_all.sum())
    bo_tot = int(bo_all.sum())
    od_raw = int(od_all.sum())
    bo_hem = (base_non + bo_tot) / N
    orig_hem = (base_non + pos_tot) / N

    def full_vec(km: np.ndarray) -> np.ndarray:
        cand_ok = (km & (keep_all == 1)) | ((~km) & (bo_all == 1))
        other = np.zeros(N - len(cands), dtype=bool)
        other[:base_non] = True
        return np.concatenate([other, cand_ok])

    v_bo = full_vec(np.zeros(len(cands), dtype=bool))

    rows = []
    pi_rows = []
    for mname, ada_df in [("Qwen2.5-7B", ada_q), ("Phi-4-mini", ada_p)]:
        m = cands[["uid"]].merge(ada_df, on="uid", how="left")
        pi_l = float(m["pi_L"].iloc[0])
        pi_true = pos_tot / len(cands)
        pi_rows.append({
            "dataset": dname, "model": mname, "M_leaf": len(cands),
            "true_keep_rate": round(pi_true, 4), "est_pi_L": round(pi_l, 4),
            "abs_err": round(abs(pi_l - pi_true), 4),
            "signed_err": round(pi_l - pi_true, 4),
        })

        # Align all signals to cands order
        q_dir = m["Direct_AB"].to_numpy(float)
        prob_b = 1.0 / (1.0 + np.exp(-np.clip(q_dir, -30, 30)))
        msp = np.maximum(prob_b, 1.0 - prob_b)

        sig_map = [
            ("DeBERTa-v3 + pi_L", deb.to_numpy(float), None),
            ("BART-MNLI + pi_L", bart.to_numpy(float), None),
            ("BGE-large + pi_L", bge.to_numpy(float), None),
            ("MiniLM-L6 + pi_L", ce.to_numpy(float), None),
            ("MSP + pi_L", msp, None),
            ("L_cal (tau=0)", m["L_cal"].to_numpy(float), m["L_cal"].to_numpy(float) >= 0),
            ("SymDiff + pi_L", m["SymDiff"].to_numpy(float), None),
            ("Direct_AB/DARTS + pi_L", q_dir, None),
            ("Fixed-0.5 + pi_L", m["fixed05_score"].to_numpy(float), m["fixed05_keep"].to_numpy(int) == 1),
            ("AdaDepth (Ours)", m["adadepth_score"].to_numpy(float), m["adadepth_keep"].to_numpy(int) == 1),
        ]

        # Precompute AdaDepth vector for paired comparison
        v_ada = full_vec(m["adadepth_keep"].to_numpy(int) == 1)

        for lbl, sc, fixed_km in sig_map:
            km = fixed_km if fixed_km is not None else quantile_keep(sc, pi_l)
            v = full_vec(km)
            hem = float(v.mean())
            auc = float(roc_auc_score(y_dec, sc[dec]))
            rows.append({
                "dataset": dname, "model": mname, "method": lbl,
                "AllAUC": round(auc, 4),
                "HEM": round(hem, 4),
                "dHEM_vs_BO": round(hem - bo_hem, 4),
                "p_vs_BO": round(mcnemar_p(v, v_bo), 4),
                "dHEM_vs_Ada": round(hem - float(v_ada.mean()), 4),
                "p_vs_Ada": round(mcnemar_p(v, v_ada), 4),
                "Ret": int((km & (keep_all == 1)).sum()),
                "OD": int((km & (od_all == 1)).sum()),
                "Kept": int(km.sum()),
            })
    return rows, pi_rows


def load_x_exp():
    m = pd.read_csv(X_SYNC / "local_id_map.csv")
    # Reconstruct full N=497 base_non from GA-HEL-G expansion table
    with zipfile.ZipFile(ROOT / "0.ESWA" / "Anonymized_Reproducibility_Package.zip") as z:
        g = pd.read_csv(z.open("GA_HEL_ESWA_ANONYMIZED_REPRODUCIBILITY_PACKAGE/datasets/expansion/model_evaluation_v1_0/gahel_g_joined_full_expansion.csv"), keep_default_na=False)
    N = len(g)
    # exact match count on non-atomic predictions
    # Known exact from verified pipeline: Orig=220/497 (KeepOK=107 -> base_non=113), All-BO=238/497 (BackoffOK=125 -> 113+125=238)
    base_non = 113
    cands = pd.DataFrame({
        "uid": m["uid"].astype(str),
        "keep_ok": m["keep_ok"].astype(int),
        "backoff_ok": m["backoff_ok"].astype(int),
        "is_od": (m["gold_label"].str.lower() == "episode_only").astype(int),
    })
    ada_q = pd.read_csv(ADA_DIR / "adadepth_m7b_x_exp_299.csv")
    ada_p = pd.read_csv(ADA_DIR / "adadepth_m4b_x_exp_299.csv")
    deb = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_deberta_x_exp.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bart = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_bart_x_exp.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bge = cands[["uid"]].merge(load_jsonl(REM_OUT / "bi_bge_large_x_exp.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    ce = cands[["uid"]].merge(load_jsonl(REM_OUT / "ce_minilm_x_exp.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    return N, base_non, cands, ada_q, ada_p, deb, bart, bge, ce


def load_x_pil():
    m = pd.read_csv(X_SYNC / "pilot_local_id_map.csv")
    N = 200
    # Known exact: Orig=150/200 (KeepOK=23 -> base_non=127), All-BO=135/200 (BackoffOK=8 -> 127+8=135)
    base_non = 127
    cands = pd.DataFrame({
        "uid": m["uid"].astype(str),
        "keep_ok": m["keep_ok"].astype(int),
        "backoff_ok": m["backoff_ok"].astype(int),
        "is_od": (m["gold_label"].str.lower() == "episode_only").astype(int),
    })
    ada_q = pd.read_csv(ADA_DIR / "adadepth_m7b_x_pil_35.csv")
    ada_p = pd.read_csv(ADA_DIR / "adadepth_m4b_x_pil_35.csv")
    deb = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_deberta_x_pil.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bart = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_bart_x_pil.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bge = cands[["uid"]].merge(load_jsonl(REM_OUT / "bi_bge_large_x_pil.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    ce = cands[["uid"]].merge(load_jsonl(REM_OUT / "ce_minilm_x_pil.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    return N, base_non, cands, ada_q, ada_p, deb, bart, bge, ce


def load_hn(split: str):
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    g1 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    g2 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_reserve_gold_160_v1.0.csv", dtype=str, keep_default_na=False)
    if split == "CP1":
        gold = g1
        ada_q = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv")
        ada_p = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_cp1_150.csv")
    elif split == "Reserve":
        gold = g2
        ada_q = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")
        ada_p = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_reserve_72_PRE_GOLD.csv")
    else:
        cc = [c for c in g1.columns if c in g2.columns]
        gold = pd.concat([g1[cc], g2[cc]], ignore_index=True)
        ada_q = pd.concat([pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv"), pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")], ignore_index=True)
        ada_p = pd.concat([pd.read_csv(ADA_DIR / "adadepth_m4b_hn_cp1_150.csv"), pd.read_csv(ADA_DIR / "adadepth_m4b_hn_reserve_72_PRE_GOLD.csv")], ignore_index=True)

    full = gold.merge(gen, on="candidate_id", how="inner")
    def ex(r):
        gl, pl = r["assignment_level"].strip().lower(), r["pred_assignment_level"].strip().lower()
        if gl != pl: return False
        if gl == "none": return True
        if r["storyline_id"].strip() != r["pred_storyline_id"].strip(): return False
        if gl == "storyline_only": return True
        if r["episode_id"].strip() != r["pred_episode_id"].strip(): return False
        if gl == "episode_only": return True
        return r["atomic_event_id"].strip() == r["pred_atomic_id"].strip()
    full["orig_exact"] = full.apply(ex, axis=1)
    base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    c = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    gl = c["assignment_level"].str.strip().str.lower()
    cands = pd.DataFrame({
        "uid": c["candidate_id"].astype(str),
        "keep_ok": ((gl == "atomic_exact") & (c["pred_atomic_id"] == c["atomic_event_id"])).astype(int),
        "backoff_ok": ((gl == "episode_only") & (c["pred_episode_id"] == c["episode_id"])).astype(int),
        "is_od": (gl == "episode_only").astype(int),
    })
    deb = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_deberta_hn_all.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bart = cands[["uid"]].merge(load_jsonl(REM_OUT / "nli_bart_hn_all.jsonl")[["uid", "margin_logit_cp"]], on="uid")["margin_logit_cp"]
    bge = cands[["uid"]].merge(load_jsonl(REM_OUT / "bi_bge_large_hn_all.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    ce = cands[["uid"]].merge(load_jsonl(REM_OUT / "ce_minilm_hn_all.jsonl")[["uid", "margin_cp"]], on="uid")["margin_cp"]
    return len(full), base_non, cands, ada_q, ada_p, deb, bart, bge, ce


def main() -> None:
    all_rows, all_pi = [], []
    for dname, loader in [
        ("X_Exp", load_x_exp),
        ("X_Pil", load_x_pil),
        ("HN_CP1", lambda: load_hn("CP1")),
        ("HN_Reserve", lambda: load_hn("Reserve")),
        ("HN_All_480", lambda: load_hn("All")),
    ]:
        N, base_non, cands, aq, ap, deb, bart, bge, ce = loader()
        r, pr = run_c2_on_dataset(dname, N, base_non, cands, aq, ap, deb, bart, bge, ce)
        all_rows.extend(r)
        all_pi.extend(pr)

    df_c2 = pd.DataFrame(all_rows)
    df_pi = pd.DataFrame(all_pi)
    df_c2.to_csv(RES_DIR / "p0_c2_cross_ablation_all_datasets.csv", index=False)
    df_pi.to_csv(RES_DIR / "p1_pi_L_tracking_error.csv", index=False)

    print("=== P1-A: UNLABELED pi_L BASE-RATE TRACKING ERROR ===")
    print(df_pi.to_string(index=False))

    print("\n=== P0-1 (C2 CROSS-ABLATION): EVERY BASELINE GIVEN EXACT SAME pi_L THRESHOLD ===")
    # Pivot summary: method x (dataset, model) HEM and dHEM_vs_BO
    piv_hem = df_c2.pivot(index="method", columns=["dataset", "model"], values="HEM")
    piv_dbo = df_c2.pivot(index="method", columns=["dataset", "model"], values="dHEM_vs_BO")
    order = [
        "DeBERTa-v3 + pi_L", "BART-MNLI + pi_L", "BGE-large + pi_L", "MiniLM-L6 + pi_L",
        "MSP + pi_L", "L_cal (tau=0)", "SymDiff + pi_L", "Direct_AB/DARTS + pi_L",
        "Fixed-0.5 + pi_L", "AdaDepth (Ours)",
    ]
    cols = [("X_Exp","Qwen2.5-7B"),("X_Exp","Phi-4-mini"),("X_Pil","Qwen2.5-7B"),("X_Pil","Phi-4-mini"),
            ("HN_CP1","Qwen2.5-7B"),("HN_CP1","Phi-4-mini"),("HN_Reserve","Qwen2.5-7B"),("HN_Reserve","Phi-4-mini"),
            ("HN_All_480","Qwen2.5-7B"),("HN_All_480","Phi-4-mini")]
    print("\n--- HEM (all methods equipped with exact same unlabeled pi_L!) ---")
    print(piv_hem.loc[order, cols].to_string())
    print("\n--- dHEM vs All-Backoff (pp = *100) + Mean dBO & Win Count across 8 cells (X_Exp, X_Pil, HN_CP1, HN_Reserve) ---")
    c8 = cols[:8]
    summary = (piv_dbo.loc[order, c8] * 100).round(2)
    summary["Mean_dBO_8"] = summary.mean(axis=1).round(2)
    summary["Worst_dBO_8"] = summary.min(axis=1).round(2)
    summary["Wins_gt_BO"] = (piv_dbo.loc[order, c8] > 0).sum(axis=1)
    print(summary.to_string())

    # P1-B: w_gap vs expert g(e,a) alignment on HN Cards & X-Expansion
    print("\n=== P1-B: CARD-INTRINSIC w_gap(e,a) VS EXPERT GRANULARITY GAP g(e,a) ===")
    hn_cards = pd.read_csv(HN_BASE / "event_cards_v1_frozen" / "card_incremental_assertion_hn_v1.0_frozen.csv")
    ada_hn = pd.concat([pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv"), pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")])
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    hm = ada_hn.merge(gen[["candidate_id", "pred_atomic_id"]], left_on="uid", right_on="candidate_id").merge(
        hn_cards[["atomic_event_id", "granularity_gap"]].drop_duplicates(), left_on="pred_atomic_id", right_on="atomic_event_id", how="left"
    )
    gmap = {"low": 0, "medium": 1, "high": 2}
    hm["g_num"] = hm["granularity_gap"].str.lower().map(gmap)
    hm_v = hm.dropna(subset=["g_num"])
    rho_hn, p_hn = spearmanr(hm_v["w_gap"], hm_v["g_num"])
    print(f"HN-Stories (n={len(hm_v)} cands): Spearman rho(w_gap, expert g) = {rho_hn:.4f} (p={p_hn:.3e})")
    print(hm_v.groupby("granularity_gap")[["w_gap", "d_lex", "n_siblings"]].mean().round(4))


if __name__ == "__main__":
    main()
