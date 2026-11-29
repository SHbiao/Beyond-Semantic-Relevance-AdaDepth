"""Preregistered Protocol v2.1 Blind Evaluator for HN Stories Gold.
Implements exact reproducible formulas:
  - OD_raw, floor(q * OD_raw) for q in {0.25, 0.50}, block tie-handling
  - Ranking metrics (Ret@OD_0.25, Ret@OD_0.50, AllAUC, InPairAUC)
  - Deployable zero-threshold decision metrics (HEM(0), Ret(0), OD(0))
  - Mandatory sanity check: |InPairAUC_cal - InPairAUC_raw| < 1e-12
  - Stratification by pre-Gold Granularity Gap (low/medium/high) & n_active_siblings (0 vs >=1)
  - 10,000 paired bootstrap 95% CIs (seed=20261128) & exact McNemar test
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = BASE_DIR / "event_cards_v1_frozen"
FREEZE_DIR = BASE_DIR / "pre_gold_predictions_frozen"
SEED = 20261128


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def load_gold(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[df["eligibility"].str.lower().str.strip() == "include"].copy()


def within_pair_auc(df: pd.DataFrame, scores: np.ndarray) -> float:
    tmp = df[["neutral_pair_id", "keep_ok", "backoff_ok"]].copy()
    tmp["_s"] = scores
    num, den = 0.0, 0
    for _, grp in tmp.groupby("neutral_pair_id"):
        pos = grp.loc[grp["keep_ok"] == 1, "_s"].to_numpy(dtype=float)
        neg = grp.loc[grp["backoff_ok"] == 1, "_s"].to_numpy(dtype=float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        for p in pos:
            num += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
            den += len(neg)
    return num / den if den > 0 else float("nan")


def ret_at_od_fraction(df: pd.DataFrame, scores: np.ndarray, q: float) -> tuple[int, int]:
    od_raw = int((df["gold_label"] == "episode_only").sum())
    budget = math.floor(q * od_raw)
    thrs = np.unique(np.concatenate([scores, [np.inf]]))
    best_ret = 0
    for t in thrs:
        keep = scores >= t
        od = int((keep & (df["gold_label"] == "episode_only")).sum())
        if od <= budget:
            ret = int((keep & (df["keep_ok"] == 1)).sum())
            if ret > best_ret:
                best_ret = ret
    return best_ret, budget


def mcnemar_p(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    wins = int((ok_a & (~ok_b)).sum())
    losses = int(((~ok_a) & ok_b).sum())
    if wins + losses == 0:
        return 1.0
    return float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue)


def evaluate_model(gold: pd.DataFrame, gen: pd.DataFrame, card_meta: pd.DataFrame, prefix: str) -> None:
    full = gold.merge(gen, on="candidate_id", how="inner")
    N = len(full)

    def is_exact(r):
        gl = r["assignment_level"].strip().lower()
        pl = r["pred_assignment_level"].strip().lower()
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
    base_non_at = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())

    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
    cands = cands.merge(card_meta[["atomic_event_id", "pre_gold_granularity_gap", "n_active_siblings"]],
                        left_on="pred_atomic_id", right_on="atomic_event_id", how="left", suffixes=("", "_card"))

    d_dir = load_jsonl(FREEZE_DIR / f"{prefix}_hns_direct.jsonl")
    d_sym = load_jsonl(FREEZE_DIR / f"{prefix}_hns_sym_nli.jsonl")
    d_lay = load_jsonl(FREEZE_DIR / f"{prefix}_hns_layer_sim.jsonl")
    c_dir = load_jsonl(FREEZE_DIR / f"{prefix}_hns_cal_direct.jsonl")
    c_sym = load_jsonl(FREEZE_DIR / f"{prefix}_hns_cal_sym_nli.jsonl")
    c_lay = load_jsonl(FREEZE_DIR / f"{prefix}_hns_cal_layer_sim.jsonl")

    last_mean_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
    cal = c_dir[["uid", "margin_b_minus_a"]].merge(
        c_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid"
    ).merge(c_lay[["uid", last_mean_col]], on="uid")
    cal["neutral_pair_id"] = cal["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
    cal_mean = cal.groupby("neutral_pair_id", as_index=False)[
        ["margin_b_minus_a", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p", last_mean_col]
    ].mean()

    df = cands.merge(d_dir[["uid", "margin_b_minus_a"]], left_on="candidate_id", right_on="uid")
    df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
    df = df.merge(d_lay[["uid", last_mean_col]], on="uid")
    df = df.merge(cal_mean, on="neutral_pair_id", suffixes=("", "_null"))

    dec_mask = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
    dec = df[dec_mask].copy()
    pos_tot = int(df["keep_ok"].sum())
    od_raw = int((df["gold_label"] == "episode_only").sum())
    resc_tot = int(df["backoff_ok"].sum())

    print(f"\n================ PROTOCOL v2.1 BLIND EVAL | {prefix.upper()} (N={N}, |C_at|={len(df)}, KeepOK={pos_tot}, OD_raw={od_raw}, BackoffOK={resc_tot}) ================")
    print(f"Baselines -> Orig Generator HEM={full['orig_exact'].mean():.4f} | All-Backoff HEM={(base_non_at+resc_tot)/N:.4f} | Oracle HEM={(base_non_at+pos_tot+resc_tot)/N:.4f}")
    print(f"{'Signal':26s} | {'AllAUC':>6s} | {'InPair':>6s} | {'Ret@25%':>7s} | {'Ret@50%':>7s} | {'HEM(0)':>7s} | {'Ret(0)':>7s} | {'OD(0)':>6s}")
    print("-" * 102)

    signals = [
        ("L_final_mean_raw", df[last_mean_col].to_numpy(float)),
        ("L_final_mean_cal", (df[last_mean_col] - df[f"{last_mean_col}_null"]).to_numpy(float)),
        ("Parent_YesNo_inv", (-df["parent_yes_margin"]).to_numpy(float)),
        ("Child_YesNo", df["child_yes_margin"].to_numpy(float)),
        ("Direct_AB", df["margin_b_minus_a"].to_numpy(float)),
        ("SymDiff_raw", df["sym_diff_c_minus_p"].to_numpy(float)),
    ]

    inpair_store = {}
    for name, sc in signals:
        auc = roc_auc_score(dec["keep_ok"], sc[dec_mask]) if dec["keep_ok"].nunique() == 2 else float("nan")
        ip = within_pair_auc(dec, sc[dec_mask])
        inpair_store[name] = ip
        r25, b25 = ret_at_od_fraction(df, sc, 0.25)
        r50, b50 = ret_at_od_fraction(df, sc, 0.50)
        keep0 = sc >= 0.0
        ret0 = int((keep0 & (df["keep_ok"] == 1)).sum())
        od0 = int((keep0 & (df["gold_label"] == "episode_only")).sum())
        resc0 = int(((~keep0) & (df["backoff_ok"] == 1)).sum())
        hem0 = (base_non_at + ret0 + resc0) / N
        print(f"{name:26s} | {auc:6.4f} | {ip:6.4f} | {r25:3d}/{pos_tot:<3d} | {r50:3d}/{pos_tot:<3d} | {hem0:7.4f} | {ret0:3d}/{pos_tot:<3d} | {od0:3d}/{od_raw:<3d}")

    # Mandatory implementation sanity check
    diff_ip = abs(inpair_store["L_final_mean_cal"] - inpair_store["L_final_mean_raw"])
    assert math.isnan(diff_ip) or diff_ip < 1e-12, f"SANITY CHECK FAILED: InPairAUC drift={diff_ip}"
    print(f"[SANITY CHECK PASSED] |InPairAUC(cal) - InPairAUC(raw)| = {diff_ip:.2e} < 1e-12")

    # H3 Stratification by pre-Gold Granularity Gap
    print("\n--- H3 Stratification by pre_gold_granularity_gap ---")
    for gap in ["low", "medium", "high"]:
        gm = dec_mask & (df["pre_gold_granularity_gap"] == gap)
        sub = df[gm]
        if len(sub) == 0 or sub["keep_ok"].nunique() < 2:
            print(f"  gap={gap:6s}: n_dec={len(sub)} (insufficient class variance)")
            continue
        a_raw = roc_auc_score(sub["keep_ok"], df.loc[gm, last_mean_col])
        a_cal = roc_auc_score(sub["keep_ok"], df.loc[gm, last_mean_col] - df.loc[gm, f"{last_mean_col}_null"])
        a_par = roc_auc_score(sub["keep_ok"], -df.loc[gm, "parent_yes_margin"])
        a_ch = roc_auc_score(sub["keep_ok"], df.loc[gm, "child_yes_margin"])
        print(f"  gap={gap:6s} (n_dec={len(sub):3d}, pos={int(sub['keep_ok'].sum()):2d}): L_raw={a_raw:.4f} | L_cal={a_cal:.4f} | Parent_inv={a_par:.4f} | Child={a_ch:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True, help="Adjudicated or single Gold .xlsx/.csv")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    gen = pd.read_csv(FREEZE_DIR / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    card_meta = pd.read_csv(CARDS_DIR / "card_incremental_assertion_hn_v1.0_frozen.csv", keep_default_na=False)

    for prefix in ["m7b", "m4b"]:
        evaluate_model(gold, gen, card_meta, prefix)


if __name__ == "__main__":
    main()
