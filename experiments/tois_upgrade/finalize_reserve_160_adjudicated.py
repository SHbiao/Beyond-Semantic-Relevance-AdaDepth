"""Finalize Reserve-160 Dual-Adjudicated Gold (72 dual consensus + 8 adjudicated + 80 single reviewed),
log adjudication memo, verify 0 schema/verbatim-span errors and 12/12 Pre-Gold SHA-256 digests,
and run the complete 21-method Stage-2 Blind benchmark on:
  - HN_Reserve_160 (N=160, |C|=72)
  - HN_Reserve_Dual_80 (N=80, fully dual-audited sensitivity subset)
  - HN_All_480 (N=480, |C|=222)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HN_BASE = pathlib.Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
ADA_DIR = TOIS_DIR / "adadepth_v1_frozen"
REM_OUT = TOIS_DIR / "remote_out"
RES_DIR = TOIS_DIR / "results"
KIT_DIR = HN_BASE / "reserve_160_blind_kit"

# Exact user adjudication choices: 1B 2A 3B 4B 5B 6A 7B 8A
ADJ_CHOICES = {
    "HNS_0326": "B",  # 1B: none (competitor model launch)
    "HNS_0335": "A",  # 2A: episode_only (sardonic update)
    "HNS_0339": "B",  # 3B: atomic_exact AE25_03A_OPENAI_DISTILLATION_PROBE
    "HNS_0351": "B",  # 4B: episode_only EP25_01_R1_RELEASE_AND_ADOPTION
    "HNS_0365": "B",  # 5B: episode_only EP25_01_R1_RELEASE_AND_ADOPTION
    "HNS_0378": "A",  # 6A: storyline_only SL25_TIKTOK_US_BAN
    "HNS_0446": "B",  # 7B: atomic_exact AE24_07B_THRUSTER_HELIUM_FAILURES
    "HNS_0480": "A",  # 8A: episode_only EP24_07_CFT_LAUNCH_AND_ISS_ISSUES
}


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: pathlib.Path) -> pd.DataFrame:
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
    risks = np.cumsum(1 - y_sorted) / np.arange(1, n + 1)
    aurc = float(np.mean(risks))
    y_ora = np.sort(keep_ok)[::-1]
    e_aurc = float(aurc - np.mean(np.cumsum(1 - y_ora) / np.arange(1, n + 1)))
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


def build_final_reserve_gold() -> tuple[pd.DataFrame, set[str]]:
    dfA = pd.read_excel(KIT_DIR / "annotator_A" / "annotator_A_stories_reserve_160.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    dfB = pd.read_excel(KIT_DIR / "annotator_B" / "annotator_B_stories_reserve_dual_80.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    dual_ids = set(dfB["candidate_id"].astype(str))
    b_map = dfB.set_index("candidate_id")

    label_cols = [
        "eligibility", "exclusion_reason", "assignment_level",
        "storyline_id", "episode_id", "atomic_event_id",
        "supports_incremental_assertion", "incremental_evidence_span",
        "parent_framing_cue", "annotator_confidence", "notes"
    ]
    final_rows = []
    prov_counts = {"dual_consensus": 0, "dual_adjudicated_A": 0, "dual_adjudicated_B": 0, "single_reviewed": 0}
    for _, rA in dfA.iterrows():
        cid = str(rA["candidate_id"])
        row = rA.to_dict()
        if cid in ADJ_CHOICES:
            pick = ADJ_CHOICES[cid]
            if pick == "B":
                rB = b_map.loc[cid]
                for c in label_cols:
                    row[c] = rB[c]
                row["provenance"] = "dual_adjudicated_B"
                prov_counts["dual_adjudicated_B"] += 1
            else:
                row["provenance"] = "dual_adjudicated_A"
                prov_counts["dual_adjudicated_A"] += 1
        elif cid in dual_ids:
            row["provenance"] = "dual_consensus"
            prov_counts["dual_consensus"] += 1
        else:
            row["provenance"] = "single_reviewed"
            prov_counts["single_reviewed"] += 1

        # Normalize unused N/A -> empty string for canonical CSV consistency with CP1
        lvl = row["assignment_level"].strip().lower()
        if lvl == "episode_only" and row["atomic_event_id"].strip() in ("N/A", "NONE", "NA"):
            row["atomic_event_id"] = ""
        elif lvl == "storyline_only":
            if row["episode_id"].strip() in ("N/A", "NONE", "NA"):
                row["episode_id"] = ""
            if row["atomic_event_id"].strip() in ("N/A", "NONE", "NA"):
                row["atomic_event_id"] = ""
        final_rows.append(row)

    final_df = pd.DataFrame(final_rows)

    # Full schema + verbatim span verification
    cards = pd.read_csv(KIT_DIR / "shared" / "Event_Cards_and_Incremental_Assertions_v1.0.csv")
    valid_sl = set(cards["storyline_id"].dropna().astype(str))
    valid_ep = dict(zip(cards["episode_id"].dropna().astype(str), cards["storyline_id"].dropna().astype(str)))
    valid_ae = {str(r["atomic_event_id"]): (str(r["episode_id"]), str(r["storyline_id"])) for _, r in cards.dropna(subset=["atomic_event_id"]).iterrows()}
    for _, r in final_df.iterrows():
        lvl = r["assignment_level"].strip()
        sl, ep, ae = r["storyline_id"].strip(), r["episode_id"].strip(), r["atomic_event_id"].strip()
        span, txt = r["incremental_evidence_span"].strip(), r["text_clean"]
        if lvl == "none":
            assert sl == "NONE" and ep == "NONE" and ae in ("", "NONE")
        elif lvl == "storyline_only":
            assert sl in valid_sl and ep == "" and ae == ""
        elif lvl == "episode_only":
            assert ep in valid_ep and valid_ep[ep] == sl and ae == ""
        elif lvl == "atomic_exact":
            assert ae in valid_ae and valid_ae[ae] == (ep, sl)
            assert span and span != "NONE" and span.lower() in txt.lower(), f"Bad span on {r['candidate_id']}: {span}"
        else:
            raise AssertionError(f"Bad lvl {lvl}")

    gold_out = HN_BASE / "gold_v1.0_frozen" / "hn_stories_reserve_gold_160_v1.0.csv"
    final_df.to_csv(gold_out, index=False, encoding="utf-8")

    # Save adjudication memo + filled adjudication Excel
    adj_df = pd.read_excel(KIT_DIR / "adjudication_reserve_dual_80.xlsx", dtype=str, keep_default_na=False)
    adj_df["adjudicated_choice"] = adj_df["candidate_id"].map(ADJ_CHOICES)
    adj_df.to_excel(KIT_DIR / "adjudication_reserve_dual_80_FINAL.xlsx", index=False)

    memo = {
        "finalized_at": "2026-11-29T17:03:00+08:00",
        "dual_overlap_n": len(dual_ids),
        "iaa_metrics": {
            "eligibility_agree": 1.0000,
            "four_class_agree": 0.9125,
            "four_class_cohen_kappa": 0.8519,
            "exact_tuple_agree": 0.9000,
            "binary_ep_vs_at_n": 37,
            "binary_ep_vs_at_agree": 0.9189,
            "binary_ep_vs_at_kappa": 0.7232,
            "consensus_atomic_n": 5,
            "consensus_span_token_f1": 0.9800,
        },
        "provenance_counts": prov_counts,
        "adjudication_choices": ADJ_CHOICES,
        "final_level_counts": final_df["assignment_level"].value_counts().to_dict(),
        "schema_and_span_errors": 0,
    }
    (KIT_DIR / "RESERVE_160_ADJUDICATION_MEMO.json").write_text(json.dumps(memo, indent=2), encoding="utf-8")
    print("[ADJUDICATED GOLD SAVED]", gold_out)
    print("  Provenance:", prov_counts)
    print("  Final level counts:", memo["final_level_counts"])
    return final_df, dual_ids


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

    for raw_fn, cal_fn, col, rname, cname in [
        ("nli_deberta_hn_all.jsonl", "nli_deberta_hn_cal.jsonl", "margin_logit_cp", "deb_raw", "deb_cal"),
        ("nli_bart_hn_all.jsonl", "nli_bart_hn_cal.jsonl", "margin_logit_cp", "bart_raw", "bart_cal"),
        ("bi_bge_large_hn_all.jsonl", "bi_bge_large_hn_cal.jsonl", "margin_cp", "bge_raw", "bge_cal"),
        ("ce_minilm_hn_all.jsonl", "ce_minilm_hn_cal.jsonl", "margin_cp", "ce_raw", "ce_cal"),
    ]:
        dfx = merge_cal(raw_fn, cal_fn, col, rname, cname)
        for cc in dfx.columns:
            cands[cc] = dfx[cc].to_numpy(float)

    cands = cands.merge(
        ada_m7_df.rename(columns={
            "L_cal": "q_lcal", "SymDiff": "q_sym", "Direct_AB": "q_dir",
            "adadepth_score": "q_ada", "adadepth_keep": "q_ada_k",
            "fixed05_score": "q_fix", "fixed05_keep": "q_fix_k"
        })[["uid", "q_lcal", "q_sym", "q_dir", "q_ada", "q_ada_k", "q_fix", "q_fix_k"]],
        on="uid", how="inner"
    )
    cands = cands.merge(
        ada_m4_df.rename(columns={
            "L_cal": "p_lcal", "SymDiff": "p_sym", "Direct_AB": "p_dir",
            "adadepth_score": "p_ada", "adadepth_keep": "p_ada_k",
            "fixed05_score": "p_fix", "fixed05_keep": "p_fix_k"
        })[["uid", "p_lcal", "p_sym", "p_dir", "p_ada", "p_ada_k", "p_fix", "p_fix_k"]],
        on="uid", how="inner"
    )

    q_dir_raw = cands["q_dir"].to_numpy(float)
    prob_b = 1.0 / (1.0 + np.exp(-np.clip(q_dir_raw, -30, 30)))
    msp = np.maximum(prob_b, 1.0 - prob_b)
    eps = 1e-12
    ent_bits = -(prob_b * np.log2(prob_b + eps) + (1.0 - prob_b) * np.log2(1.0 - prob_b + eps))
    darts_thr_p = math.log2(9) / math.log2(14)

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
        ("HierHedge", "DARTS Hedging (Qwen)", prob_b - darts_thr_p, prob_b >= darts_thr_p),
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
            "dHEM_vs_BO": round(hem - bo_hem, 4), "p_vs_BO": mcnemar_p(v, v_bo),
            "dHEM_vs_Orig": round(hem - orig_hem, 4), "p_vs_Orig": mcnemar_p(v, v_orig),
            "Ret": int((km & (keep_all == 1)).sum()), "OD": int((km & (od_all == 1)).sum()), "OD_raw": od_raw,
            "SpecDepth": round(2.0 + float(km.mean()), 4),
        })
    print(f"\n=== {name} (N={N}, |C|={len(cands)}, KeepOK={pos_tot}, OD_raw={od_raw}, BackoffOK={bo_tot}) ===")
    print(f"Orig={orig_hem:.4f} | All-Backoff={bo_hem:.4f} | Oracle={ora_hem:.4f}")
    out_df = pd.DataFrame(rows)
    disp = out_df.copy()
    disp["p_vs_BO"] = disp["p_vs_BO"].map(lambda x: f"{x:.4f}")
    disp["p_vs_Orig"] = disp["p_vs_Orig"].map(lambda x: f"{x:.2e}")
    print(disp[["signal", "AllAUC", "InPairAUC", "Ret25", "AURC", "E_AURC", "HEM", "dHEM_vs_BO", "p_vs_BO", "p_vs_Orig", "Ret", "OD"]].to_string(index=False))
    return out_df


def main() -> None:
    verify_all_12_hashes()
    res_gold, dual_ids = build_final_reserve_gold()
    res_dual_gold = res_gold[res_gold["candidate_id"].isin(dual_ids)].copy()
    cp1_gold = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    common_cols = [c for c in cp1_gold.columns if c in res_gold.columns]
    all_gold = pd.concat([cp1_gold[common_cols], res_gold[common_cols]], ignore_index=True)

    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    ada_m7_res = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")
    ada_m4_res = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_reserve_72_PRE_GOLD.csv")
    ada_m7_cp1 = pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv")
    ada_m4_cp1 = pd.read_csv(ADA_DIR / "adadepth_m4b_hn_cp1_150.csv")

    ada_m7_all = pd.concat([ada_m7_cp1, ada_m7_res], ignore_index=True)
    ada_m4_all = pd.concat([ada_m4_cp1, ada_m4_res], ignore_index=True)

    df_res = eval_split("HN_Reserve_160", res_gold, gen, ada_m7_res, ada_m4_res)
    df_d80 = eval_split("HN_Reserve_Dual_80", res_dual_gold, gen, ada_m7_res, ada_m4_res)
    df_all = eval_split("HN_All_480", all_gold, gen, ada_m7_all, ada_m4_all)

    out_csv = RES_DIR / "tois_stage2_reserve160_and_hn480.csv"
    pd.concat([df_res, df_d80, df_all], ignore_index=True).to_csv(out_csv, index=False)
    print("\nSaved final adjudicated Stage-2 Blind + Dual-80 + HN-480 table:", out_csv)


if __name__ == "__main__":
    main()
