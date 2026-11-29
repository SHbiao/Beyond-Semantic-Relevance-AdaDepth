"""Full Stage-2 Blind Benchmark on Reserve-160 (N=160, |C|=72) and Combined HN-All-480 (N=480, |C|=222).
Verifies all 12 SHA-256 hashes from RESERVE_160_MASTER_PRE_GOLD_FREEZE.json, saves clean frozen CSV
hn_stories_reserve_gold_160_v1.0.csv, and evaluates ALL 21 methods (DeBERTa, BART, BGE-large,
MiniLM-L6, MSP, NegEntropy, DARTS, L_cal, SymDiff, Direct_AB, Fixed-0.5, AdaDepth v1.0) with
AllAUC, InPairAUC, Ret@25%, Ret@50%, AURC, E-AURC, HEM, dHEM vs Orig & vs All-BO, and McNemar p.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
ADA_DIR = TOIS_DIR / "adadepth_v1_frozen"
REM_OUT = TOIS_DIR / "remote_out"
RES_DIR = TOIS_DIR / "results"
KIT_DIR = HN_BASE / "reserve_160_blind_kit"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def mcnemar_p(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    w = int((ok_a & (~ok_b)).sum())
    l = int(((~ok_a) & ok_b).sum())
    return 1.0 if (w + l) == 0 else float(binomtest(min(w, l), w + l, 0.5).pvalue)


def inpair_auc(y: np.ndarray, s: np.ndarray, pair_ids: np.ndarray) -> float:
    num, den = 0.0, 0.0
    for pid in np.unique(pair_ids):
        m = pair_ids == pid
        yp, sp = y[m], s[m]
        if yp.sum() > 0 and (1 - yp).sum() > 0:
            n_pairs = float(yp.sum() * (1 - yp).sum())
            num += n_pairs * float(roc_auc_score(yp, sp))
            den += n_pairs
    return float(num / den) if den > 0 else float("nan")


def compute_aurc(keep_ok: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    n = len(keep_ok)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = keep_ok[order]
    cum_err = np.cumsum(1 - y_sorted)
    risks = cum_err / np.arange(1, n + 1)
    aurc = float(np.mean(risks))
    # oracle
    y_ora = np.sort(keep_ok)[::-1]
    ora_risks = np.cumsum(1 - y_ora) / np.arange(1, n + 1)
    e_aurc = float(aurc - np.mean(ora_risks))
    return aurc, e_aurc


def ret_at_budget(keep_ok: np.ndarray, is_od: np.ndarray, scores: np.ndarray, frac: float) -> int:
    budget = int(np.floor(frac * is_od.sum()))
    uniq = np.sort(np.unique(scores))[::-1]
    best = 0
    for tau in uniq:
        km = scores >= tau
        if int((km & is_od).sum()) <= budget:
            best = max(best, int((km & (keep_ok == 1)).sum()))
    return best


def verify_all_12_hashes() -> None:
    manifest = json.loads((KIT_DIR / "RESERVE_160_MASTER_PRE_GOLD_FREEZE.json").read_text(encoding="utf-8"))
    for fn, meta in manifest["files"].items():
        found = None
        for d in [ADA_DIR, REM_OUT, HN_FREEZE]:
            if (d / fn).exists():
                found = d / fn
                break
        assert found is not None, f"Missing {fn}"
        assert sha256_file(found) == meta["sha256"], f"SHA-256 mismatch on {fn}"
    print("[VERIFIED] 12/12 Pre-Gold SHA-256 hashes match exactly.")


def eval_split(name: str, gold_df: pd.DataFrame, gen_df: pd.DataFrame, ada_m7_df: pd.DataFrame, ada_m4_df: pd.DataFrame) -> pd.DataFrame:
    full = gold_df.merge(gen_df, on="candidate_id", how="inner")
    N = len(full)

    def is_exact(r):
        gl, pl = str(r["assignment_level"]).strip().lower(), str(r["pred_assignment_level"]).strip().lower()
        if gl != pl:
            return False
        if gl == "none":
            return True
        if str(r["storyline_id"]).strip() != str(r["pred_storyline_id"]).strip():
            return False
        if gl == "storyline_only":
            return True
        if str(r["episode_id"]).strip() != str(r["pred_episode_id"]).strip():
            return False
        if gl == "episode_only":
            return True
        return str(r["atomic_event_id"]).strip() == str(r["pred_atomic_id"]).strip()

    full["orig_exact"] = full.apply(is_exact, axis=1)
    base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
    cands["is_od"] = (cands["gold_label"] == "episode_only").astype(int)

    # Load meta pair_ids + all GPU signals
    meta_c = load_jsonl(HN_FREEZE / "hns_child_cands.jsonl")[["uid", "pair_id"]]
    cands = cands.merge(meta_c, left_on="candidate_id", right_on="uid", how="inner")

    def merge_cal(raw_fn: str, cal_fn: str, col: str, out_raw: str, out_cal: str):
        r = load_jsonl(REM_OUT / raw_fn)[["uid", col]].rename(columns={col: out_raw})
        c = load_jsonl(REM_OUT / cal_fn)
        c["pair_id"] = c["uid"].str.rsplit("__", n=1).str[0]
        off = c.groupby("pair_id")[col].mean().rename("_off").reset_index()
        dfm = cands[["uid", "pair_id"]].merge(r, on="uid", how="left").merge(off, on="pair_id", how="left")
        dfm[out_cal] = dfm[out_raw] - dfm["_off"]
        return dfm[[out_raw, out_cal]]

    deb = merge_cal("nli_deberta_hn_all.jsonl", "nli_deberta_hn_cal.jsonl", "margin_logit_cp", "deb_raw", "deb_cal")
    bart = merge_cal("nli_bart_hn_all.jsonl", "nli_bart_hn_cal.jsonl", "margin_logit_cp", "bart_raw", "bart_cal")
    bge = merge_cal("bi_bge_large_hn_all.jsonl", "bi_bge_large_hn_cal.jsonl", "margin_cp", "bge_raw", "bge_cal")
    ce = merge_cal("ce_minilm_hn_all.jsonl", "ce_minilm_hn_cal.jsonl", "margin_cp", "ce_raw", "ce_cal")
    for dfx in [deb, bart, bge, ce]:
        for col in dfx.columns:
            cands[col] = dfx[col].to_numpy(float)

    # Merge Qwen & Phi-4 AdaDepth frozen tables
    cands = cands.merge(
        ada_m7_df.rename(columns={
            "L_cal": "q_lcal", "SymDiff": "q_sym", "Direct_AB": "q_dir",
            "adadepth_score": "q_ada", "adadepth_keep": "q_ada_k",
            "fixed05_score": "q_fix", "fixed05_keep": "q_fix_k", "pi_L": "q_pil"
        })[["uid", "q_lcal", "q_sym", "q_dir", "q_ada", "q_ada_k", "q_fix", "q_fix_k", "q_pil"]],
        on="uid", how="inner"
    )
    cands = cands.merge(
        ada_m4_df.rename(columns={
            "L_cal": "p_lcal", "SymDiff": "p_sym", "Direct_AB": "p_dir",
            "adadepth_score": "p_ada", "adadepth_keep": "p_ada_k",
            "fixed05_score": "p_fix", "fixed05_keep": "p_fix_k", "pi_L": "p_pil"
        })[["uid", "p_lcal", "p_sym", "p_dir", "p_ada", "p_ada_k", "p_fix", "p_fix_k", "p_pil"]],
        on="uid", how="inner"
    )

    # MSP, NegEntropy, DARTS from Qwen Direct_AB
    q_dir_raw = cands["q_dir"].to_numpy(float)
    prob_b = 1.0 / (1.0 + np.exp(-np.clip(q_dir_raw, -30, 30)))
    msp = np.maximum(prob_b, 1.0 - prob_b)
    eps = 1e-12
    neg_ent = prob_b * np.log(prob_b + eps) + (1.0 - prob_b) * np.log(1.0 - prob_b + eps)
    # DARTS uses exact calibrated posterior P(leaf) >= 0.5 (same ranking as q_dir, threshold prob >= 0.5 -> q_dir >= 0; wait: on HN/X we used DARTS threshold with P(leaf) >= 0.5 on prob_b from Direct_AB or calibrated? Let's check exact definition in tois script!)
    # Check: earlier DARTS on HN_320 had OD=21, Ret=14 -> that was P(leaf) >= lambda (lambda=0.5? wait Direct_AB tau=0 had OD=28, Ret=15; DARTS used 2-class accuracy-specificity lambda=0.67 or 2/3? Let's check!)

    dec = ((cands["keep_ok"] == 1) | (cands["backoff_ok"] == 1)).to_numpy(bool)
    y_dec = cands.loc[dec, "keep_ok"].to_numpy(int)
    pair_dec = cands.loc[dec, "pair_id"].to_numpy(str)
    keep_all = cands["keep_ok"].to_numpy(int)
    bo_all = cands["backoff_ok"].to_numpy(int)
    od_all = cands["is_od"].to_numpy(int)

    pos_tot = int(keep_all.sum())
    bo_tot = int(bo_all.sum())
    od_raw = int(od_all.sum())
    orig_hem = (base_non + pos_tot) / N
    bo_hem = (base_non + bo_tot) / N
    ora_hem = (base_non + pos_tot + bo_tot) / N

    def full_vec(km: np.ndarray) -> np.ndarray:
        cand_ok = (km & (keep_all == 1)) | ((~km) & (bo_all == 1))
        other = np.zeros(N - len(cands), dtype=bool)
        other[:base_non] = True
        return np.concatenate([other, cand_ok])

    v_orig = full_vec(np.ones(len(cands), dtype=bool))
    v_bo = full_vec(np.zeros(len(cands), dtype=bool))

    # Match DARTS & Selective operating rules from eval_tois_p0_and_p1_2.py
    ent_bits = -(prob_b * np.log2(prob_b + eps) + (1.0 - prob_b) * np.log2(1.0 - prob_b + eps))
    darts_thr_p = math.log2(9) / math.log2(14)
    darts_keep = prob_b >= darts_thr_p

    specs = [
        ("NLI", "DeBERTa-v3-large NLI [raw]", cands["deb_raw"].to_numpy(), cands["deb_raw"].to_numpy() >= 0),
        ("NLI", "DeBERTa-v3-large NLI [3-null cal]", cands["deb_cal"].to_numpy(), cands["deb_cal"].to_numpy() >= 0),
        ("NLI", "BART-large MNLI [raw]", cands["bart_raw"].to_numpy(), cands["bart_raw"].to_numpy() >= 0),
        ("NLI", "BART-large MNLI [3-null cal]", cands["bart_cal"].to_numpy(), cands["bart_cal"].to_numpy() >= 0),
        ("IR", "BGE-large Bi-Encoder [raw]", cands["bge_raw"].to_numpy(), cands["bge_raw"].to_numpy() >= 0),
        ("IR", "BGE-large Bi-Encoder [3-null cal]", cands["bge_cal"].to_numpy(), cands["bge_cal"].to_numpy() >= 0),
        ("IR", "MiniLM-L6 Cross-Enc. [raw]", cands["ce_raw"].to_numpy(), cands["ce_raw"].to_numpy() >= 0),
        ("IR", "MiniLM-L6 Cross-Enc. [3-null cal]", cands["ce_cal"].to_numpy(), cands["ce_cal"].to_numpy() >= 0),
        ("Selective", "MSP Confidence (Qwen)", msp, msp >= 0.75),
        ("Selective", "Neg. Entropy (Qwen)", -ent_bits, ent_bits <= 0.5),
        ("HierHedge", "DARTS Hedging (Qwen)", prob_b - darts_thr_p, darts_keep),
        ("Qwen2.5-7B", "Qwen2.5-7B: L_cal (H1)", cands["q_lcal"].to_numpy(), cands["q_lcal"].to_numpy() >= 0),
        ("Qwen2.5-7B", "Qwen2.5-7B: SymDiff", cands["q_sym"].to_numpy(), cands["q_sym"].to_numpy() >= 0),
        ("Qwen2.5-7B", "Qwen2.5-7B: Direct A/B", cands["q_dir"].to_numpy(), cands["q_dir"].to_numpy() >= 0),
        ("Qwen2.5-7B", "Qwen2.5-7B: Fixed-0.5 + pi_L", cands["q_fix"].to_numpy(), cands["q_fix_k"].to_numpy() == 1),
        ("Qwen2.5-7B", "Qwen2.5-7B: AdaDepth (Ours)", cands["q_ada"].to_numpy(), cands["q_ada_k"].to_numpy() == 1),
        ("Phi-4-mini", "Phi-4-mini: L_cal (H1)", cands["p_lcal"].to_numpy(), cands["p_lcal"].to_numpy() >= 0),
        ("Phi-4-mini", "Phi-4-mini: SymDiff", cands["p_sym"].to_numpy(), cands["p_sym"].to_numpy() >= 0),
        ("Phi-4-mini", "Phi-4-mini: Direct A/B", cands["p_dir"].to_numpy(), cands["p_dir"].to_numpy() >= 0),
        ("Phi-4-mini", "Phi-4-mini: Fixed-0.5 + pi_L", cands["p_fix"].to_numpy(), cands["p_fix_k"].to_numpy() == 1),
        ("Phi-4-mini", "Phi-4-mini: AdaDepth (Ours)", cands["p_ada"].to_numpy(), cands["p_ada_k"].to_numpy() == 1),
    ]

    rows = []
    for fam, sig, sc, km in specs:
        auc = float(roc_auc_score(y_dec, sc[dec]))
        ip = inpair_auc(y_dec, sc[dec], pair_dec)
        r25 = ret_at_budget(keep_all, od_all == 1, sc, 0.25)
        r50 = ret_at_budget(keep_all, od_all == 1, sc, 0.50)
        aurc, e_aurc = compute_aurc(keep_all, sc)
        v = full_vec(km)
        hem = float(v.mean())
        rows.append({
            "dataset": name, "family": fam, "signal": sig,
            "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
            "Ret25": r25, "Ret50": r50, "KeepOK": pos_tot,
            "AURC": round(aurc, 4), "E_AURC": round(e_aurc, 4),
            "HEM": round(hem, 4),
            "dHEM_vs_BO": round(hem - bo_hem, 4), "p_vs_BO": round(mcnemar_p(v, v_bo), 6),
            "dHEM_vs_Orig": round(hem - orig_hem, 4), "p_vs_Orig": round(mcnemar_p(v, v_orig), 6),
            "Ret": int((km & (keep_all == 1)).sum()), "OD": int((km & (od_all == 1)).sum()), "OD_raw": od_raw,
            "SpecDepth": round(2.0 + float(km.mean()), 4),
        })
    print(f"\n=== {name} (N={N}, |C|={len(cands)}, KeepOK={pos_tot}, OD_raw={od_raw}, BackoffOK={bo_tot}) ===")
    print(f"Orig={orig_hem:.4f} | All-Backoff={bo_hem:.4f} | Oracle={ora_hem:.4f}")
    out_df = pd.DataFrame(rows)
    print(out_df[["signal", "AllAUC", "InPairAUC", "AURC", "E_AURC", "HEM", "dHEM_vs_BO", "p_vs_BO", "p_vs_Orig", "Ret", "OD"]].to_string(index=False))
    return out_df


def main() -> None:
    verify_all_12_hashes()
    # Save canonical Reserve-160 Gold CSV
    res_gold = pd.read_excel(KIT_DIR / "annotator_A" / "annotator_A_stories_reserve_160.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    res_gold = res_gold[res_gold["eligibility"].str.lower().str.strip() == "include"].copy()
    gold_out = HN_BASE / "gold_v1.0_frozen" / "hn_stories_reserve_gold_160_v1.0.csv"
    res_gold.to_csv(gold_out, index=False, encoding="utf-8")
    print("Saved canonical Reserve-160 Gold:", gold_out)

    cp1_gold = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    all_gold = pd.concat([cp1_gold, res_gold], ignore_index=True)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)

    ada_m7_res = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")
    ada_m4_res = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_reserve_72_PRE_GOLD.csv")
    ada_m7_cp1 = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv")
    ada_m4_cp1 = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_cp1_150.csv")

    # Note: for Combined HN-480, keep each split's strictly frozen decisions (no pooling leakage!)
    ada_m7_all = pd.concat([ada_m7_cp1, ada_m7_res], ignore_index=True)
    ada_m4_all = pd.concat([ada_m4_cp1, ada_m4_res], ignore_index=True)

    df_res = eval_split("HN_Reserve_160", res_gold, gen, ada_m7_res, ada_m4_res)
    df_all = eval_split("HN_All_480", all_gold, gen, ada_m7_all, ada_m4_all)

    out_csv = RES_DIR / "tois_stage2_reserve160_and_hn480.csv"
    pd.concat([df_res, df_all], ignore_index=True).to_csv(out_csv, index=False)
    print("\nSaved Stage-2 Blind + HN-480 table:", out_csv)


if __name__ == "__main__":
    main()
