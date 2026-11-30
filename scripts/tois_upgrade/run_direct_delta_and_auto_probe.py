"""TOIS Substantive Revision Experiments (Local RTX 5060 Ti, Qwen2.5-7B-Instruct):
  1. Auto-Delta Extraction Probe (Claude #1): Given ONLY standard (parent_desc, child_desc)
     with zero manually authored Delta(e,a), auto-extract a 1-sentence incremental assertion
     Delta_auto(e,a) for every unique card pair across X-Exp, X-Pilot, and HN Stories;
     measure alignment against human-authored Delta(e,a) on HN (14 pairs).
  2. Direct-Delta Main-Assertion Verification Baseline (GPT #2):
     Score all 556 leaf candidates (X-Exp-299, X-Pil-35, HN-CP1-150, HN-Reserve-72) via
     1st-token Yes/No log-odds asking directly whether the post asserts Delta(e,a) as its
     main proposition:
       (a) Direct_Delta (Auto-Delta): across ALL 4 splits (zero manual Delta)
       (b) Direct_Delta (Manual-Delta): across HN-CP1-150 + HN-Reserve-72 (using human rubric)
     Evaluate at both raw tau=0 and matched budget pi_L (inclusive & strict exact-K),
     reporting AllAUC, AURC, HEM, dBO, k1 (KeepOK), k2 (BackoffOK), k3 (UpstreamErr), Net=k1-k2.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(r"d:\工作文件\学术\Event_Linking")
X_SYNC = ROOT / "exp_s1_sync"
HN_BASE = ROOT / "exp_s2_hn_stories"
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
RES_DIR = TOIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = r"D:\models\Qwen2.5-7B-Instruct"

sys.path.insert(0, str(TOIS_DIR))
import run_p0_c2_cross_ablation as c2


def load_jsonl(p: pathlib.Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def aurc_score(keep_ok: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = keep_ok[order].astype(float)
    cum_err = np.cumsum(1.0 - y)
    ks = np.arange(1, len(y) + 1, dtype=float)
    return float(np.mean(cum_err / ks))


def eval_at_budget(scores: np.ndarray, keep_ok: np.ndarray, bo_ok: np.ndarray,
                   N: int, base_non: int, pi_l: float, K_exact: int) -> dict:
    up_err = ((keep_ok == 0) & (bo_ok == 0)).astype(int)
    dec = (keep_ok == 1) | (bo_ok == 1)
    bo_hem = (base_non + int(bo_ok.sum())) / N
    auc = float(roc_auc_score(keep_ok[dec], scores[dec]))
    aurc = aurc_score(keep_ok, scores)

    # Raw tau=0
    km0 = scores >= 0.0
    k1_0 = int((km0 & (keep_ok == 1)).sum())
    k2_0 = int((km0 & (bo_ok == 1)).sum())
    k3_0 = int((km0 & (up_err == 1)).sum())
    hem0 = (base_non + int(bo_ok.sum()) + k1_0 - k2_0) / N

    # Inclusive >= quantile(1 - pi_L)
    km = c2.quantile_keep(scores, pi_l)
    k1_i = int((km & (keep_ok == 1)).sum())
    k2_i = int((km & (bo_ok == 1)).sum())
    k3_i = int((km & (up_err == 1)).sum())
    net_i = k1_i - k2_i
    hem_i = (base_non + int(bo_ok.sum()) + net_i) / N

    # Strict exact-K expected over ties
    order = np.argsort(-scores)
    sorted_s = scores[order]
    if K_exact <= 0:
        k1_s = k2_s = k3_s = 0.0
    elif K_exact >= len(scores):
        k1_s, k2_s, k3_s = float(keep_ok.sum()), float(bo_ok.sum()), float(up_err.sum())
    else:
        thresh = sorted_s[K_exact - 1]
        gt = scores > thresh
        eq = scores == thresh
        frac = (K_exact - int(gt.sum())) / max(int(eq.sum()), 1)
        k1_s = float(keep_ok[gt].sum()) + frac * float(keep_ok[eq].sum())
        k2_s = float(bo_ok[gt].sum()) + frac * float(bo_ok[eq].sum())
        k3_s = float(up_err[gt].sum()) + frac * float(up_err[eq].sum())
    net_s = k1_s - k2_s
    hem_s = (base_non + int(bo_ok.sum()) + net_s) / N

    return {
        "AllAUC": round(auc, 4),
        "AURC": round(aurc, 4),
        "HEM_raw0": round(hem0, 4),
        "dBO_raw0": round(100.0 * (hem0 - bo_hem), 2),
        "k1_raw0": k1_0, "k2_raw0": k2_0, "K_raw0": int(km0.sum()),
        "HEM_inc": round(hem_i, 4),
        "dBO_inc": round(100.0 * (hem_i - bo_hem), 2),
        "K_inc": int(km.sum()), "k1_inc": k1_i, "k2_inc": k2_i, "k3_inc": k3_i, "net_inc": net_i,
        "HEM_str": round(hem_s, 4),
        "dBO_str": round(100.0 * (hem_s - bo_hem), 2),
        "K_exact": K_exact, "k1_str": round(k1_s, 2), "k2_str": round(k2_s, 2), "net_str": round(net_s, 2),
    }


STOP = {"the", "and", "for", "that", "with", "this", "from", "its", "into", "over", "about", "post", "main", "proposition", "specifically", "asserts", "event", "episode", "atomic", "claim", "card", "general", "broad"}


def content_tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", s.lower()) if w not in STOP}


def main() -> None:
    t0 = time.time()
    print("Loading Qwen2.5-7B-Instruct onto RTX 5060 Ti (bf16)...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    print(f"Loaded in {time.time()-t0:.1f}s | Yes={yes_id}, No={no_id}")

    # Load all candidate texts
    x_exp_recs = {str(r["uid"]): r for r in load_jsonl(X_SYNC / "batch_in.jsonl")}
    x_pil_recs = {str(r["uid"]): r for r in load_jsonl(X_SYNC / "pilot_batch_in.jsonl")}
    hn_recs_all = {str(r["uid"]): r for r in load_jsonl(HN_FREEZE / "hns_child_cands.jsonl")}

    # Map HN manual incremental assertions by (parent_desc, child_desc) -> (manual_delta, disqualifying)
    hn_cards = pd.read_csv(HN_BASE / "event_cards_v1_frozen" / "card_incremental_assertion_hn_v1.0_frozen.csv")
    manual_by_child = {}
    for _, row in hn_cards.iterrows():
        manual_by_child[str(row["child_desc"]).strip()] = (
            str(row["incremental_assertion"]).strip(),
            str(row["disqualifying_parent_framing"]).strip(),
            str(row["atomic_event_id"]).strip(),
            str(row["pre_gold_granularity_gap"]).strip(),
        )

    # 1. Collect all unique (parent_desc, child_desc) pairs across all 3 corpora
    unique_pairs: dict[tuple[str, str], str] = {}
    for recs in (x_exp_recs, x_pil_recs, hn_recs_all):
        for r in recs.values():
            key = (str(r["parent_desc"]).strip(), str(r["child_desc"]).strip())
            if key not in unique_pairs:
                unique_pairs[key] = ""
    print(f"Total unique (parent, child) card pairs across all 4 splits: {len(unique_pairs)}")

    # Stage A: Auto-extract Delta_auto(e,a) strictly from raw (parent_desc, child_desc)
    t_ext = time.time()
    for idx, (p_desc, c_desc) in enumerate(list(unique_pairs.keys()), 1):
        prompt = (
            "You are defining an evidence boundary for hierarchical event linking.\n"
            f"Parent Episode: {p_desc}\n"
            f"Child Atomic Event: {c_desc}\n\n"
            "In ONE concise sentence (<= 30 words), state the specific incremental factual claim "
            "that a post must explicitly assert as its main proposition to belong to the Child Atomic Event "
            "rather than only the broader Parent Episode."
        )
        msgs = [{"role": "user", "content": prompt}]
        text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text_in, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=56,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen_txt = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gen_txt = " ".join(gen_txt.split())
        unique_pairs[(p_desc, c_desc)] = gen_txt
    print(f"Auto-extracted {len(unique_pairs)} Delta_auto(e,a) specs in {time.time()-t_ext:.1f}s")

    # Measure Auto-Delta vs Manual-Delta alignment on the 14 HN card pairs
    align_rows = []
    for (p_desc, c_desc), auto_d in unique_pairs.items():
        if c_desc in manual_by_child:
            man_d, disq, aid, gap = manual_by_child[c_desc]
            ta, tm = content_tokens(auto_d), content_tokens(man_d)
            inter = len(ta & tm)
            prec = inter / max(len(ta), 1)
            rec = inter / max(len(tm), 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            align_rows.append({
                "atomic_id": aid, "gap": gap,
                "token_prec": round(prec, 3), "token_rec": round(rec, 3), "token_f1": round(f1, 3),
                "auto_delta": auto_d, "manual_delta": man_d,
            })
    align_df = pd.DataFrame(align_rows)
    align_df.to_csv(RES_DIR / "auto_vs_manual_delta_alignment_hn14.csv", index=False)
    print(f"HN 14-card Auto vs Manual Delta content-token F1 = {align_df['token_f1'].mean():.3f} (Prec {align_df['token_prec'].mean():.3f}, Rec {align_df['token_rec'].mean():.3f})")

    # Helper to score 1st-token Yes/No log-odds for Direct-Delta main-assertion verification
    def score_direct_delta(post_text: str, p_desc: str, c_desc: str, delta_text: str, disq_text: str | None = None) -> float:
        disq_block = f"\nDisqualifying Parent Framing (answer No if the post only expresses this): {disq_text}" if disq_text else ""
        prompt = (
            "Decide whether the following post explicitly asserts the Incremental Claim as its MAIN proposition "
            "(not merely background context or general reaction to the broader Parent Episode).\n\n"
            f"Parent Episode: {p_desc}\n"
            f"Child Atomic Event: {c_desc}\n"
            f"Incremental Claim Delta(e,a): {delta_text}{disq_block}\n\n"
            f"Post: {post_text}\n\n"
            "Does this post assert the Incremental Claim Delta(e,a) as its main proposition? Answer strictly Yes or No."
        )
        msgs = [{"role": "user", "content": prompt}]
        text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text_in, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        return float((logits[yes_id] - logits[no_id]).item())

    # Stage B: Score all 556 leaf candidates across all 4 splits
    t_sc = time.time()
    all_raw_scores = []
    summary_rows = []

    split_specs = [
        ("X_Exp", c2.load_x_exp, x_exp_recs, False),
        ("X_Pil", c2.load_x_pil, x_pil_recs, False),
        ("HN_CP1", lambda: c2.load_hn("CP1"), hn_recs_all, True),
        ("HN_Reserve", lambda: c2.load_hn("Reserve"), hn_recs_all, True),
    ]

    for ds_name, loader, rec_map, has_manual in split_specs:
        N, base_non, cands, aq, ap, deb, bart, bge, ce = loader()
        uids = cands["uid"].astype(str).tolist()
        keep_ok = cands["keep_ok"].to_numpy(int)
        bo_ok = cands["backoff_ok"].to_numpy(int)

        auto_scores = np.zeros(len(uids), dtype=float)
        man_scores = np.zeros(len(uids), dtype=float) if has_manual else None

        for i, uid in enumerate(uids):
            r = rec_map[uid]
            p_desc = str(r["parent_desc"]).strip()
            c_desc = str(r["child_desc"]).strip()
            text = str(r["text"]).strip()
            auto_d = unique_pairs[(p_desc, c_desc)]
            auto_scores[i] = score_direct_delta(text, p_desc, c_desc, auto_d, None)
            if has_manual:
                man_d, disq, _, _ = manual_by_child[c_desc]
                man_scores[i] = score_direct_delta(text, p_desc, c_desc, man_d, disq)
            all_raw_scores.append({
                "dataset": ds_name, "uid": uid,
                "direct_delta_auto": round(float(auto_scores[i]), 5),
                "direct_delta_manual": round(float(man_scores[i]), 5) if has_manual else np.nan,
            })

        # Evaluate using Qwen2.5-7B's unlabeled pi_L budget (and also check AdaDepth & Direct_AB on identical split!)
        m_q = cands[["uid"]].merge(aq, on="uid", how="left")
        pi_L = float(m_q["pi_L"].iloc[0])
        K_exact = int(np.sum(m_q["L_cal"].to_numpy(float) >= 0.0))

        variants = [
            ("Direct_Delta (Auto)", auto_scores),
            ("Direct_AB", m_q["Direct_AB"].to_numpy(float)),
            ("SymDiff", m_q["SymDiff"].to_numpy(float)),
            ("L_cal", m_q["L_cal"].to_numpy(float)),
            ("AdaDepth", m_q["adadepth_score"].to_numpy(float)),
        ]
        if has_manual:
            variants.insert(1, ("Direct_Delta (Manual)", man_scores))

        for vname, sc in variants:
            res = eval_at_budget(sc, keep_ok, bo_ok, N, base_non, pi_L, K_exact)
            summary_rows.append({"dataset": ds_name, "model": "Qwen2.5-7B", "method": vname, **res})
        print(f"Finished {ds_name} ({len(uids)} cands) | elapsed {time.time()-t_sc:.1f}s")

    pd.DataFrame(all_raw_scores).to_csv(RES_DIR / "direct_delta_scores_qwen7b_556.csv", index=False)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RES_DIR / "direct_delta_benchmark_summary_qwen7b.csv", index=False)
    print("\n=== DIRECT-DELTA BENCHMARK SUMMARY (Qwen2.5-7B, MATCHED pi_L BUDGET) ===")
    cols = ["dataset", "method", "AllAUC", "AURC", "dBO_raw0", "HEM_inc", "dBO_inc", "k1_inc", "k2_inc", "k3_inc", "net_inc", "dBO_str", "net_str"]
    print(sum_df[cols].to_string(index=False))

    print("\n=== 4-SPLIT MEAN (Qwen2.5-7B) ===")
    four = sum_df[sum_df["method"] != "Direct_Delta (Manual)"].groupby("method")[["AllAUC", "dBO_raw0", "dBO_inc", "dBO_str"]].mean().sort_values("dBO_str", ascending=False)
    print(four.round(3).to_string())

    print("\n=== HN-ALL-480 (CP1 + Reserve SUMMED, Qwen2.5-7B) ===")
    hn = sum_df[sum_df["dataset"].isin(["HN_CP1", "HN_Reserve"])].groupby("method")[["k1_inc", "k2_inc", "k3_inc", "net_inc", "k1_str", "k2_str", "net_str"]].sum()
    hn["HEM_inc"] = (251 + hn["net_inc"]) / 480.0
    hn["HEM_str"] = (251 + hn["net_str"]) / 480.0
    print(hn.sort_values("HEM_str", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
