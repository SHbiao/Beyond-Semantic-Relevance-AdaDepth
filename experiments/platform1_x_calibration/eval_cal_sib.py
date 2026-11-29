"""Evaluate per-card-pair null-text contextual calibration and causal sibling ablation."""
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


def within_pair_auc(df: pd.DataFrame, score_col: str) -> tuple[float, int]:
    """Compute weighted concordance across all same-(parent,child)-card-pair positive-negative pairs."""
    num, den = 0.0, 0
    for pid, grp in df.groupby("pair_id"):
        pos = grp.loc[grp["keep_ok"] == 1, score_col].to_numpy(dtype=float)
        neg = grp.loc[grp["backoff_ok"] == 1, score_col].to_numpy(dtype=float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        for p in pos:
            num += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
            den += len(neg)
    return (num / den if den > 0 else float("nan")), den


def ret_at_od_budget(df: pd.DataFrame, scores: np.ndarray, budget: int) -> int:
    """Max retained correct Atomic links with remaining over-descending errors <= budget."""
    thrs = np.unique(np.concatenate([[-1e9], scores, [1e9]]))
    best = 0
    for t in thrs:
        keep = scores >= t
        od = int((keep & (df["gold_label"] == "episode_only")).sum())
        if od <= budget:
            ret = int((keep & (df["keep_ok"] == 1)).sum())
            if ret > best:
                best = ret
    return best


def eval_calibration(model_prefix: str, exp_dir_file: str) -> None:
    cal_dir = OUT_DIR / f"{model_prefix}_cal_direct.jsonl"
    cal_sym = OUT_DIR / f"{model_prefix}_cal_sym_nli.jsonl"
    cal_lay = OUT_DIR / f"{model_prefix}_cal_layer_sim.jsonl"
    if not (cal_dir.exists() and cal_sym.exists()):
        print(f"[skip cal] {model_prefix} not ready")
        return

    pmap = pd.DataFrame(json.loads((SYNC_DIR / "local_pair_map.json").read_text(encoding="utf-8")))
    cd = load_jsonl(cal_dir)
    cs = load_jsonl(cal_sym)
    cl = load_jsonl(cal_lay)
    last_mean_col = [c for c in cl.columns if c.endswith("_mean_margin_cp")][-1]

    cal = cd[["uid", "margin_b_minus_a"]].merge(
        cs[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid"
    ).merge(cl[["uid", last_mean_col]], on="uid")
    cal["pair_id"] = cal["uid"].apply(lambda u: u.split("__")[0])
    cal["null_tag"] = cal["uid"].apply(lambda u: u.split("__")[1])

    # Average across the 3 content-free null prompts per card pair (and also save empty-only)
    cal_mean = cal.groupby("pair_id", as_index=False)[
        ["margin_b_minus_a", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p", last_mean_col]
    ].mean()

    for split, map_file, base_non, tot_n, dir_fn, sym_fn, lay_fn, budget in [
        ("exp", SYNC_DIR / "local_id_map.csv", 113, 497, exp_dir_file, f"{model_prefix}_exp_sym_nli.jsonl", f"{model_prefix}_exp_layer_sim.jsonl", 35),
        ("pil", SYNC_DIR / "pilot_local_id_map.csv", 127, 200, f"{model_prefix}_pil_direct.jsonl", f"{model_prefix}_pil_sym_nli.jsonl", f"{model_prefix}_pil_layer_sim.jsonl", 3),
    ]:
        id_map = pd.read_csv(map_file, keep_default_na=False)
        id_map = id_map.merge(pmap[pmap["split"] == split][["uid", "pair_id"]], on="uid", how="left")
        df = id_map.merge(load_jsonl(OUT_DIR / dir_fn)[["uid", "margin_b_minus_a"]], on="uid")
        df = df.merge(load_jsonl(OUT_DIR / sym_fn)[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
        df = df.merge(load_jsonl(OUT_DIR / lay_fn)[["uid", last_mean_col]], on="uid")
        df = df.merge(cal_mean, on="pair_id", suffixes=("", "_null"))

        dec = df[(df["keep_ok"] == 1) | (df["backoff_ok"] == 1)].copy()
        pos_tot = int(df["keep_ok"].sum())
        od_tot = int((df["gold_label"] == "episode_only").sum())
        print(f"\n================ PER-CARD-PAIR NULL CALIBRATION | {model_prefix} | {split.upper()} (budget OD<={budget}) ================")
        print(f"{'Signal':28s} | {'AllAUC':>6s} | {'InPair':>6s} | {'0-Thr HEM':>9s} | {'RetAt':>7s} | {'RemOD':>7s} | {'Ret@Bdg':>7s} | {'PeakHEM':>7s}")
        print("-" * 104)

        for col, short in [
            ("margin_b_minus_a", "Direct A/B"),
            ("child_yes_margin", "Child Yes/No"),
            ("parent_yes_margin", "Parent Yes/No (inv)"),
            ("sym_diff_c_minus_p", "SymDiff (C - P)"),
            (last_mean_col, "L_final_mean (C - P)"),
        ]:
            sign = -1.0 if col == "parent_yes_margin" else 1.0
            for mode in ["raw", "null_cal"]:
                if mode == "raw":
                    sc_all = sign * df[col].to_numpy(dtype=float)
                    label = f"{short} [raw]"
                else:
                    sc_all = sign * (df[col].to_numpy(dtype=float) - df[f"{col}_null"].to_numpy(dtype=float))
                    label = f"{short} [cal]"
                df["_tmp"] = sc_all
                dec["_tmp"] = df.loc[dec.index, "_tmp"]
                auc = roc_auc_score(dec["keep_ok"], dec["_tmp"])
                wp_auc, wp_n = within_pair_auc(dec, "_tmp")
                keep0 = sc_all >= 0.0
                ret0 = int((keep0 & (df["keep_ok"] == 1)).sum())
                resc0 = int(((~keep0) & (df["backoff_ok"] == 1)).sum())
                od0 = int((keep0 & (df["gold_label"] == "episode_only")).sum())
                hem0 = (base_non + ret0 + resc0) / tot_n
                ret_b = ret_at_od_budget(df, sc_all, budget)
                # Peak HEM
                thrs = np.unique(np.concatenate([[-1e9], sc_all, [1e9]]))
                peak_hem = max(
                    (base_non + int(((sc_all >= t) & (df["keep_ok"] == 1)).sum()) + int(((sc_all < t) & (df["backoff_ok"] == 1)).sum())) / tot_n
                    for t in thrs
                )
                print(f"{label:28s} | {auc:6.4f} | {wp_auc:6.4f} | {hem0:9.4f} | {ret0:3d}/{pos_tot:<3d} | {od0:3d}/{od_tot:<3d} | {ret_b:3d}/{pos_tot:<3d} | {peak_hem:7.4f}")

        # Topology rule with calibrated sym_diff on multi-child and calibrated L_final on single-child
        for name, sc_s, sc_m in [
            ("Topo [raw L_final + raw Direct]", df[last_mean_col], df["margin_b_minus_a"]),
            ("Topo [raw L_final + cal SymDiff]", df[last_mean_col], df["sym_diff_c_minus_p"] - df["sym_diff_c_minus_p_null"]),
            ("Topo [cal L_final + cal SymDiff]", df[last_mean_col] - df[f"{last_mean_col}_null"], df["sym_diff_c_minus_p"] - df["sym_diff_c_minus_p_null"]),
            ("Topo [raw L_final + cal ChildOnly]", df[last_mean_col], df["child_yes_margin"] - df["child_yes_margin_null"]),
        ]:
            keep = np.where(df["n_siblings"] == 0, sc_s >= 0.0, sc_m >= 0.0)
            ret = int((keep & (df["keep_ok"] == 1)).sum())
            resc = int(((~keep) & (df["backoff_ok"] == 1)).sum())
            od = int((keep & (df["gold_label"] == "episode_only")).sum())
            print(f"  >> {name:36s}: HEM={(base_non+ret+resc)/tot_n:.4f} | RetAt={ret}/{pos_tot} | RescEp={resc} | RemOD={od}/{od_tot}")


def eval_sibling_ablation(model_prefix: str) -> None:
    p = OUT_DIR / f"{model_prefix}_sib_direct.jsonl"
    if not p.exists():
        print(f"[skip sib] {model_prefix} not ready")
        return
    res = load_jsonl(p)
    res["orig_uid"] = res["uid"].apply(lambda u: u.split("__")[0])
    res["cond"] = res["uid"].apply(lambda u: u.split("__")[1])

    for split, map_file in [("exp", SYNC_DIR / "local_id_map.csv"), ("pil", SYNC_DIR / "pilot_local_id_map.csv")]:
        id_map = pd.read_csv(map_file, keep_default_na=False)
        sub = res.merge(id_map, left_on="orig_uid", right_on="uid", how="inner")
        dec = sub[(sub["keep_ok"] == 1) | (sub["backoff_ok"] == 1)]
        print(f"\n================ CAUSAL SIBLING ABLATION (Direct A/B) | {model_prefix} | {split.upper()} (multi-child n={len(sub)//3}, dec={len(dec)//3}) ================")
        for cond in ["real", "hidden", "unrelated"]:
            c_all = sub[sub["cond"] == cond]
            c_dec = dec[dec["cond"] == cond]
            auc = roc_auc_score(c_dec["keep_ok"], c_dec["margin_b_minus_a"])
            keep = c_all["margin_b_minus_a"] >= 0.0
            ret = int((keep & (c_all["keep_ok"] == 1)).sum())
            resc = int(((~keep) & (c_all["backoff_ok"] == 1)).sum())
            od = int((keep & (c_all["gold_label"] == "episode_only")).sum())
            mean_m = float(c_all["margin_b_minus_a"].mean())
            print(f"  cond={cond:10s}: AUC={auc:.4f} | mean_margin={mean_m:+.3f} | zero_thr keep={int(keep.sum()):2d}/{len(c_all)} | RetAt={ret}/{int(c_all['keep_ok'].sum())} | RescEp={resc}/{int(c_all['backoff_ok'].sum())} | RemOD={od}")


def main() -> None:
    eval_calibration("m4b", "m4b_exp_direct.jsonl")
    eval_sibling_ablation("m4b")
    eval_calibration("m7b", "t1_direct.jsonl")
    eval_sibling_ablation("m7b")


if __name__ == "__main__":
    main()
