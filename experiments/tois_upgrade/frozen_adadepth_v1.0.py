"""Frozen AdaDepth v1.0 — Granularity-Gap-Aware, Null-Anchored Stopping-Depth Calibration.
Strictly zero-parameter and zero-Gold-label:
  1. Card-Intrinsic Structural Granularity Gap (ontology-only, zero text/Gold access):
       w_gap(e, a) = 0.5 * I[|A_e| >= 2] + 0.5 * d_lex(e, a)  in [0, 1]
     where d_lex(e, a) = |W(c_a) \ W(c_e)| / |W(c_a)| is the child card's lexical novelty beyond parent card e.
  2. Unlabeled Robust Standardization over candidate stream C_leaf:
       z(x) = (x - median(x)) / (1.4826 * MAD(x))
  3. Adaptive Signal Fusion:
       S_AdaDepth(p; e, a) = (1 - w_gap(e, a)) * z(L_cal) + w_gap(e, a) * 0.5 * (z(SymDiff) + z(Direct_AB))
  4. Null-Anchored Prevalence Operating Point (zero labels, zero tuned threshold):
       pi_L = mean_{i in C_leaf} I[L_cal(i) >= 0]
       tau_Ada = Quantile_{1 - pi_L}(S_AdaDepth)   (keep top round(pi_L * |C_leaf|) proposals)

This frozen module generates reproducible prediction CSVs for:
  - X-Expansion (299), X-Pilot (35), HN-CP1 (150), and HN-Reserve-160 (72, STRICTLY PRE-GOLD!).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
OUT_DIR = TOIS_DIR / "adadepth_v1_frozen"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are",
    "was", "were", "be", "been", "being", "its", "it", "this", "that", "and", "or", "but", "not",
    "after", "over", "into", "than", "more", "will", "has", "have", "had", "date", "scope", "covers",
    "rule", "boundary", "fallback", "genericrule", "fallbackpolicy", "parent", "episode", "only",
}


def card_content_words(desc: str) -> set[str]:
    txt = re.sub(r"\|\s*(Date|Rule|Boundary|GenericRule|Fallback|FallbackPolicy):[^|]*", " ", desc or "")
    return {t for t in re.findall(r"[a-z]{3,}", txt.lower()) if t not in STOPWORDS}


def lexical_novelty_gap(parent_desc: str, child_desc: str) -> float:
    wp = card_content_words(parent_desc)
    wc = card_content_words(child_desc)
    return float(len(wc - wp)) / float(len(wc)) if wc else 0.5


def robust_z(x: np.ndarray) -> np.ndarray:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < 1e-8:
        scale = float(np.std(x))
    return np.zeros_like(x) if scale < 1e-8 else (x - med) / scale


def run_adadepth_core(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly zero-parameter AdaDepth to a candidate DataFrame containing:
    uid, parent_desc, child_desc, n_siblings, L_cal, SymDiff, Direct_AB.
    Returns DataFrame with d_lex, w_gap, z_lcal, z_prompt, adadepth_score, pi_L, adadepth_keep.
    """
    out = df.copy()
    out["d_lex"] = [lexical_novelty_gap(p, c) for p, c in zip(out["parent_desc"], out["child_desc"])]
    is_multi = (out["n_siblings"].to_numpy(int) >= 1).astype(float)
    w_gap = 0.5 * is_multi + 0.5 * out["d_lex"].to_numpy(float)
    out["w_gap"] = np.round(w_gap, 6)

    z_l = robust_z(out["L_cal"].to_numpy(float))
    z_sym = robust_z(out["SymDiff"].to_numpy(float))
    z_dir = robust_z(out["Direct_AB"].to_numpy(float))
    z_prm = 0.5 * (z_sym + z_dir)
    score = (1.0 - w_gap) * z_l + w_gap * z_prm
    fixed_score = 0.5 * z_l + 0.5 * z_prm

    out["z_lcal"] = np.round(z_l, 6)
    out["z_prompt"] = np.round(z_prm, 6)
    out["adadepth_score"] = np.round(score, 6)
    out["fixed05_score"] = np.round(fixed_score, 6)

    k_keep = int((out["L_cal"].to_numpy(float) >= 0.0).sum())
    pi_l = k_keep / max(len(out), 1)
    out["pi_L"] = round(pi_l, 6)

    def apply_quantile(sc: np.ndarray) -> np.ndarray:
        if k_keep == 0:
            return np.zeros(len(sc), dtype=int)
        if k_keep >= len(sc):
            return np.ones(len(sc), dtype=int)
        thr = float(np.sort(sc)[-k_keep])
        return (sc >= thr).astype(int)

    out["adadepth_keep"] = apply_quantile(score)
    out["fixed05_keep"] = apply_quantile(fixed_score)
    return out


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_and_freeze_all() -> None:
    manifest = {"version": "AdaDepth_v1.0_frozen", "files": {}}

    # 1. X/Twitter Expansion-299 & Pilot-35
    pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
    for sp, raw_fn, tag in [("exp", "batch_in.jsonl", "x_exp_299"), ("pil", "pilot_batch_in.jsonl", "x_pil_35")]:
        raw = load_jsonl(X_SYNC / raw_fn)[["uid", "parent_desc", "child_desc", "n_siblings"]]
        raw = raw.merge(pmap[pmap["split"] == sp][["uid", "pair_id"]], on="uid", how="left")
        for prefix in ["m7b", "m4b"]:
            dir_fn = "t1_direct.jsonl" if (prefix == "m7b" and sp == "exp") else f"{prefix}_{sp}_direct.jsonl"
            d_dir = load_jsonl(X_OUT / dir_fn)[["uid", "margin_b_minus_a"]].rename(columns={"margin_b_minus_a": "Direct_AB"})
            d_sym = load_jsonl(X_OUT / f"{prefix}_{sp}_sym_nli.jsonl")[["uid", "sym_diff_c_minus_p"]].rename(columns={"sym_diff_c_minus_p": "SymDiff"})
            d_lay = load_jsonl(X_OUT / f"{prefix}_{sp}_layer_sim.jsonl")
            c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
            lcol = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
            c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
            cal_m = c_lay.groupby("pair_id", as_index=False)[lcol].mean().rename(columns={lcol: "null_m"})
            df = raw.merge(d_dir, on="uid").merge(d_sym, on="uid").merge(d_lay[["uid", lcol]].rename(columns={lcol: "L_raw"}), on="uid").merge(cal_m, on="pair_id")
            df["L_cal"] = df["L_raw"] - df["null_m"]
            res = run_adadepth_core(df)[["uid", "n_siblings", "d_lex", "w_gap", "L_cal", "SymDiff", "Direct_AB", "adadepth_score", "fixed05_score", "pi_L", "adadepth_keep", "fixed05_keep"]]
            out_p = OUT_DIR / f"adadepth_{prefix}_{tag}.csv"
            res.to_csv(out_p, index=False, encoding="utf-8-sig")
            manifest["files"][out_p.name] = {"rows": len(res), "sha256": sha256_file(out_p)}

    # 2. HN Stories CP1-150 & Reserve-72 (STRICTLY SEPARATED so Reserve-72 stats never touch CP1-150 & vice versa!)
    master = pd.read_csv(HN_BASE / "private_master" / "hns_locked_queue_480_master.csv", dtype=str, keep_default_na=False)
    cp1_ids = set(master.loc[master["queue_segment"] == "checkpoint1_1_320", "candidate_id"])
    res_ids = set(master.loc[master["queue_segment"] == "reserve_321_480", "candidate_id"])
    hn_raw = load_jsonl(HN_FREEZE / "hns_child_cands.jsonl")[["uid", "pair_id", "parent_desc", "child_desc", "n_siblings"]]

    for prefix in ["m7b", "m4b"]:
        d_dir = load_jsonl(HN_FREEZE / f"{prefix}_hns_direct.jsonl")[["uid", "margin_b_minus_a"]].rename(columns={"margin_b_minus_a": "Direct_AB"})
        d_sym = load_jsonl(HN_FREEZE / f"{prefix}_hns_sym_nli.jsonl")[["uid", "sym_diff_c_minus_p"]].rename(columns={"sym_diff_c_minus_p": "SymDiff"})
        d_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_layer_sim.jsonl")
        c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
        lcol = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
        c_lay["pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        cal_m = c_lay.groupby("pair_id", as_index=False)[lcol].mean().rename(columns={lcol: "null_m"})
        full = hn_raw.merge(d_dir, on="uid").merge(d_sym, on="uid").merge(d_lay[["uid", lcol]].rename(columns={lcol: "L_raw"}), on="uid").merge(cal_m, on="pair_id")
        full["L_cal"] = full["L_raw"] - full["null_m"]

        for seg_tag, id_set in [("hn_cp1_150", cp1_ids), ("hn_reserve_72_PRE_GOLD", res_ids)]:
            sub = full[full["uid"].isin(id_set)].copy().reset_index(drop=True)
            res = run_adadepth_core(sub)[["uid", "n_siblings", "d_lex", "w_gap", "L_cal", "SymDiff", "Direct_AB", "adadepth_score", "fixed05_score", "pi_L", "adadepth_keep", "fixed05_keep"]]
            out_p = OUT_DIR / f"adadepth_{prefix}_{seg_tag}.csv"
            res.to_csv(out_p, index=False, encoding="utf-8-sig")
            manifest["files"][out_p.name] = {"rows": len(res), "sha256": sha256_file(out_p)}

    man_p = OUT_DIR / "ADADEPTH_V1_FREEZE_MANIFEST.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Froze {len(manifest['files'])} AdaDepth prediction files in {OUT_DIR}")
    for k, v in manifest["files"].items():
        print(f"  {k:44s} rows={v['rows']:3d} sha256={v['sha256'][:16]}...")


if __name__ == "__main__":
    build_and_freeze_all()
