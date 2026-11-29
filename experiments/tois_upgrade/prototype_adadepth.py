"""Design & evaluate AdaDepth (Granularity-Gap-Aware, Null-Anchored Adaptive Stopping-Depth Calibration)
STRICTLY ZERO-PARAMETER / ZERO-GOLD-LABEL on all existing frozen datasets:
  - Platform 1: X/Twitter Expansion-497 & Pilot-200
  - Platform 2: HN Stories Blind Full-320 & Audited Dual-160
Also checks correlation of unsupervised card-intrinsic gap proxies (d_lex, 1 - sim_pc) with card gap.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
HN_DUAL = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_audited_dual_160_v1.0.csv"

STOP = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are",
    "was", "were", "be", "been", "being", "its", "it", "this", "that", "and", "or", "but", "not",
    "after", "over", "into", "than", "more", "will", "has", "have", "had", "date", "scope", "covers",
    "rule", "boundary", "fallback", "genericrule", "fallbackpolicy", "parent", "episode", "only",
}


def card_content_words(desc: str) -> set[str]:
    # Strip boilerplate metadata tags like "| Date: ... | Scope: ..." -> keep semantic content before Date/Rule
    # Keep title + scope for parent, claim for child; strip dates/numbers like 2024
    txt = re.sub(r"\|\s*(Date|Rule|Boundary|GenericRule|Fallback|FallbackPolicy):[^|]*", " ", desc or "")
    toks = re.findall(r"[a-z]{3,}", txt.lower())
    return {t for t in toks if t not in STOP}


def lexical_gap(parent_desc: str, child_desc: str) -> float:
    wp = card_content_words(parent_desc)
    wc = card_content_words(child_desc)
    if not wc:
        return 0.5
    # Fraction of child content tokens NOT present in parent card (proxy for |Delta(e,a)|)
    return float(len(wc - wp)) / float(len(wc))


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def robust_z(x: np.ndarray) -> np.ndarray:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < 1e-8:
        scale = float(np.std(x))
    if scale < 1e-8:
        return np.zeros_like(x)
    return (x - med) / scale


def mcnemar_p(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    w = int((ok_a & (~ok_b)).sum())
    l = int(((~ok_a) & ok_b).sum())
    return 1.0 if (w + l) == 0 else float(binomtest(min(w, l), w + l, 0.5).pvalue)


def ret_at_od_frac(df: pd.DataFrame, scores: np.ndarray, q: float) -> tuple[int, int]:
    od_raw = int((df["gold_label"] == "episode_only").sum())
    budget = math.floor(q * od_raw)
    thrs = np.unique(np.concatenate([scores, [np.inf]]))
    best = 0
    for t in thrs:
        k = scores >= t
        if int((k & (df["gold_label"] == "episode_only")).sum()) <= budget:
            r = int((k & (df["keep_ok"] == 1)).sum())
            if r > best:
                best = r
    return best, budget


def load_dataset(name: str, prefix: str) -> tuple[pd.DataFrame, int, int]:
    if name in ("X_Exp", "X_Pil"):
        sp = "exp" if name == "X_Exp" else "pil"
        id_map = pd.read_csv(X_SYNC / ("local_id_map.csv" if sp == "exp" else "pilot_local_id_map.csv"), keep_default_na=False)
        raw_items = load_jsonl(X_SYNC / ("batch_in.jsonl" if sp == "exp" else "pilot_batch_in.jsonl"))
        pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
        id_map = id_map.merge(pmap[pmap["split"] == sp][["uid", "pair_id"]], on="uid", how="left")
        id_map = id_map.merge(raw_items[["uid", "parent_desc", "child_desc"]], on="uid", how="left")

        dir_fn = "t1_direct.jsonl" if (prefix == "m7b" and sp == "exp") else f"{prefix}_{sp}_direct.jsonl"
        d_dir = load_jsonl(X_OUT / dir_fn)
        d_sym = load_jsonl(X_OUT / f"{prefix}_{sp}_sym_nli.jsonl")
        d_lay = load_jsonl(X_OUT / f"{prefix}_{sp}_layer_sim.jsonl")
        c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
        last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
        sim_pc_col = last_col.replace("_margin_cp", "_sim_pc")
        c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
        cal_m = c_lay.groupby("pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

        df = id_map.merge(d_dir[["uid", "margin_b_minus_a"]], on="uid")
        df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
        df = df.merge(d_lay[["uid", last_col, sim_pc_col]].rename(columns={last_col: "L_raw", sim_pc_col: "sim_pc"}), on="uid")
        df = df.merge(cal_m, on="pair_id")
        df["L_cal"] = df["L_raw"] - df["null_m"]
        df["Direct_AB"] = df["margin_b_minus_a"]
        df["SymDiff"] = df["sym_diff_c_minus_p"]
        df["Parent_inv"] = -df["parent_yes_margin"]
        df["d_lex"] = [lexical_gap(p, c) for p, c in zip(df["parent_desc"], df["child_desc"])]
        base_non, tot_n = (113, 497) if sp == "exp" else (127, 200)
        return df, base_non, tot_n
    else:
        gpath = HN_GOLD if name == "HN_320" else HN_DUAL
        gold = pd.read_csv(gpath, dtype=str, keep_default_na=False)
        gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
        raw_items = load_jsonl(HN_FREEZE / "hns_child_cands.jsonl")
        full = gold.merge(gen, on="candidate_id", how="inner")

        def is_exact(r):
            gl, pl = r["assignment_level"].strip().lower(), r["pred_assignment_level"].strip().lower()
            if gl != pl:
                return False
            if gl == "none":
                return True
            if r["storyline_id"].strip() != r["pred_storyline_id"].strip():
                return False
            if gl == "storyline_only":
                return True
            if r["episode_id"].strip() != r["pred_episode_id"].strip():
                return False
            if gl == "episode_only":
                return True
            return r["atomic_event_id"].strip() == r["pred_atomic_id"].strip()

        full["orig_exact"] = full.apply(is_exact, axis=1)
        base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
        cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
        cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
        cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
        cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
        cands = cands.merge(raw_items[["uid", "parent_desc", "child_desc"]], left_on="candidate_id", right_on="uid", how="left")

        d_dir = load_jsonl(HN_FREEZE / f"{prefix}_hns_direct.jsonl")
        d_sym = load_jsonl(HN_FREEZE / f"{prefix}_hns_sym_nli.jsonl")
        d_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_layer_sim.jsonl")
        c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
        last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
        sim_pc_col = last_col.replace("_margin_cp", "_sim_pc")
        c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        cal_m = c_lay.groupby("neutral_pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

        df = cands.merge(d_dir[["uid", "margin_b_minus_a"]], on="uid")
        df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
        df = df.merge(d_lay[["uid", last_col, sim_pc_col]].rename(columns={last_col: "L_raw", sim_pc_col: "sim_pc"}), on="uid")
        df = df.merge(cal_m, on="neutral_pair_id")
        df["L_cal"] = df["L_raw"] - df["null_m"]
        df["Direct_AB"] = df["margin_b_minus_a"]
        df["SymDiff"] = df["sym_diff_c_minus_p"]
        df["Parent_inv"] = -df["parent_yes_margin"]
        df["d_lex"] = [lexical_gap(p, c) for p, c in zip(df["parent_desc"], df["child_desc"])]
        return df, base_non, len(full)


def full_hem_vec(df: pd.DataFrame, keep: np.ndarray, base_non: int, tot_n: int) -> np.ndarray:
    cand_ok = (keep & (df["keep_ok"].to_numpy() == 1)) | ((~keep) & (df["backoff_ok"].to_numpy() == 1))
    other = np.zeros(tot_n - len(df), dtype=bool)
    other[:base_non] = True
    return np.concatenate([other, cand_ok])


def main() -> None:
    for dname in ["X_Exp", "X_Pil", "HN_320", "HN_160"]:
        print(f"\n==================== {dname} ====================")
        for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
            df, base_non, tot_n = load_dataset(dname, prefix)
            dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
            y = df.loc[dec, "keep_ok"].to_numpy(int)
            pos_tot = int(df["keep_ok"].sum())
            od_raw = int((df["gold_label"] == "episode_only").sum())
            bo_hem = (base_non + int(df["backoff_ok"].sum())) / tot_n
            orig_hem = (base_non + pos_tot) / tot_n
            ora_hem = (base_non + pos_tot + int(df["backoff_ok"].sum())) / tot_n
            v_bo = full_hem_vec(df, np.zeros(len(df), dtype=bool), base_non, tot_n)

            # Unsupervised gap weight alpha = d_lex in [0, 1]
            alpha = df["d_lex"].to_numpy(float)
            z_l = robust_z(df["L_cal"].to_numpy(float))
            z_sym = robust_z(df["SymDiff"].to_numpy(float))
            z_dir = robust_z(df["Direct_AB"].to_numpy(float))
            z_prm = 0.5 * (z_sym + z_dir)

            # Prevalence anchor pi_L = fraction of candidates with L_cal >= 0 (strictly 0 labels!)
            keep_l0 = df["L_cal"].to_numpy(float) >= 0.0
            pi_l = float(keep_l0.mean())
            k_keep = int(keep_l0.sum())

            print(f"\n[{mname}] mean(d_lex)={alpha.mean():.3f} | pi_L(L_cal>=0)={pi_l:.3f} ({k_keep}/{len(df)}) | Orig={orig_hem:.4f} | AllBO={bo_hem:.4f} | Oracle={ora_hem:.4f}")
            candidates = [
                ("L_cal (tau=0)", df["L_cal"].to_numpy(float), keep_l0),
                ("SymDiff (tau=0)", df["SymDiff"].to_numpy(float), df["SymDiff"].to_numpy(float) >= 0.0),
                ("Direct_AB (tau=0)", df["Direct_AB"].to_numpy(float), df["Direct_AB"].to_numpy(float) >= 0.0),
                # AdaDepth variants (strictly zero-parameter, quantile anchored to pi_L!)
                ("AdaDepth-Sym (d_lex + pi_L)", (1 - alpha) * z_l + alpha * z_sym, None),
                ("AdaDepth-Dir (d_lex + pi_L)", (1 - alpha) * z_l + alpha * z_dir, None),
                ("AdaDepth-Dual (d_lex + pi_L)", (1 - alpha) * z_l + alpha * z_prm, None),
                ("Equal-Avg (0.5 + pi_L)", 0.5 * z_l + 0.5 * z_prm, None),
            ]
            for cname, sc, keep_mask in candidates:
                auc = roc_auc_score(y, sc[dec])
                r25, _ = ret_at_od_frac(df, sc, 0.25)
                r50, _ = ret_at_od_frac(df, sc, 0.50)
                if keep_mask is None:
                    # Strictly unlabeled quantile anchor matching pi_L
                    if k_keep == 0:
                        keep_mask = np.zeros(len(df), dtype=bool)
                    elif k_keep >= len(df):
                        keep_mask = np.ones(len(df), dtype=bool)
                    else:
                        thr = np.sort(sc)[-k_keep]
                        keep_mask = sc >= thr
                v = full_hem_vec(df, keep_mask, base_non, tot_n)
                hem = float(v.mean())
                p_bo = mcnemar_p(v, v_bo)
                ret = int((keep_mask & (df["keep_ok"] == 1)).sum())
                od = int((keep_mask & (df["gold_label"] == "episode_only")).sum())
                print(f"  {cname:30s} | AUC={auc:.4f} | R@25={r25:3d}/{pos_tot:<3d} | R@50={r50:3d}/{pos_tot:<3d} | HEM={hem:.4f} (vsBO {hem-bo_hem:+.4f}, p={p_bo:.4g}) | Ret={ret:3d}/{pos_tot:<3d} | OD={od:3d}/{od_raw:<3d}")


if __name__ == "__main__":
    main()
