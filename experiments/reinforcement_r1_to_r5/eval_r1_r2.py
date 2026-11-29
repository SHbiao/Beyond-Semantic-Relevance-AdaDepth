"""Evaluate Reinforcement Experiments R1 (Counterfactual Evidence-Span Masking Faithfulness)
and R2 (HN Stories Cross-Platform Causal Sibling Ablation) for both Qwen2.5-7B and Phi-4-mini.
Computes paired Wilcoxon signed-rank p-values and 10,000 paired bootstrap 95% CIs (seed=20261128).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

SEED = 20261128
N_BOOT = 10000
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
REINF_DIR = HN_BASE / "reinforcement"
REM_OUT = REINF_DIR / "remote_out"


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def paired_boot_ci(diffs: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    idx = rng.integers(0, len(diffs), size=(N_BOOT, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def eval_r1(rng: np.random.Generator) -> None:
    cf_map = pd.read_csv(REINF_DIR / "reinf_cf_map.csv", keep_default_na=False)
    rows = []
    print("\n================ R1: COUNTERFACTUAL EVIDENCE-SPAN MASKING FAITHFULNESS ================")
    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        d_dir = load_jsonl(REM_OUT / f"{prefix}_reinf_cf_direct.jsonl")
        d_sym = load_jsonl(REM_OUT / f"{prefix}_reinf_cf_sym_nli.jsonl")
        d_lay = load_jsonl(REM_OUT / f"{prefix}_reinf_cf_layer_sim.jsonl")
        c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
        last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
        c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        cal_m = c_lay.groupby("neutral_pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

        df = cf_map.merge(d_dir[["uid", "margin_b_minus_a"]], on="uid")
        df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
        df = df.merge(d_lay[["uid", last_col]].rename(columns={last_col: "L_raw"}), on="uid")
        df = df.merge(cal_m, on="neutral_pair_id", how="left")
        df["null_m"] = df["null_m"].fillna(0.0)
        df["L_cal"] = df["L_raw"] - df["null_m"]
        df["Direct_AB"] = df["margin_b_minus_a"]
        df["SymDiff"] = df["sym_diff_c_minus_p"]
        df["Child"] = df["child_yes_margin"]
        df["Parent_inv"] = -df["parent_yes_margin"]

        for subset_name, sub_df in [
            ("All_Gold_Atomic (n=21)", df),
            ("Frozen_KeepOK (n=16)", df[df["keep_ok"] == 1]),
        ]:
            print(f"\n--- {mname} | {subset_name} ---")
            print(f"{'Signal':12s} | {'Orig':>7s} | {'CtrlM':>7s} | {'DeltaM':>7s} | {'Drop(O-D)':>9s} | {'Drop(O-C)':>9s} | {'Net(C-D)':>9s} | {'CI95(C-D)':>18s} | {'Wilc p':>8s}")
            print("-" * 102)
            for sig in ["Direct_AB", "SymDiff", "Child", "Parent_inv", "L_cal"]:
                piv = sub_df[sub_df["cond"].isin(["orig", "delta_masked", "ctrl_masked"])].pivot(index="cf_id", columns="cond", values=sig).dropna()
                v_o = piv["orig"].to_numpy(float)
                v_d = piv["delta_masked"].to_numpy(float)
                v_c = piv["ctrl_masked"].to_numpy(float)
                drop_d = v_o - v_d
                drop_c = v_o - v_c
                net_cd = v_c - v_d  # positive means delta masking reduces score MORE than matched control masking
                m_net, lo, hi = paired_boot_ci(net_cd, rng)
                try:
                    w_p = float(wilcoxon(v_c, v_d, alternative="greater").pvalue)
                except ValueError:
                    w_p = 1.0
                # Also test drop_d > 0
                try:
                    wd_p = float(wilcoxon(v_o, v_d, alternative="greater").pvalue)
                except ValueError:
                    wd_p = 1.0
                print(f"{sig:12s} | {v_o.mean():+7.3f} | {v_c.mean():+7.3f} | {v_d.mean():+7.3f} | {drop_d.mean():+9.3f} | {drop_c.mean():+9.3f} | {m_net:+9.3f} | [{lo:+7.3f}, {hi:+7.3f}] | {w_p:8.4g}")
                rows.append({
                    "model": mname, "subset": subset_name, "n": len(piv), "signal": sig,
                    "mean_orig": round(float(v_o.mean()), 4),
                    "mean_ctrl": round(float(v_c.mean()), 4),
                    "mean_delta": round(float(v_d.mean()), 4),
                    "drop_delta": round(float(drop_d.mean()), 4),
                    "drop_ctrl": round(float(drop_c.mean()), 4),
                    "net_ctrl_minus_delta": round(m_net, 4),
                    "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                    "wilcoxon_ctrl_gt_delta_p": w_p,
                    "wilcoxon_orig_gt_delta_p": wd_p,
                    "frac_delta_lt_ctrl": round(float((v_d < v_c).mean()), 4),
                    "frac_delta_lt_orig": round(float((v_d < v_o).mean()), 4),
                })

        # Also check partial-span exact verbatim full_span_masked vs outside_span_masked
        part = df[(df["is_partial"] == 1) & df["cond"].isin(["orig", "full_span_masked", "outside_span_masked"])]
        if len(part) > 0:
            print(f"\n--- {mname} | Partial-Span Exact Verbatim Masking (n={part['cf_id'].nunique()}) ---")
            for sig in ["Direct_AB", "SymDiff", "Child", "Parent_inv", "L_cal"]:
                piv = part.pivot(index="cf_id", columns="cond", values=sig).dropna()
                v_o = piv["orig"].to_numpy(float)
                v_fs = piv["full_span_masked"].to_numpy(float)
                v_os = piv["outside_span_masked"].to_numpy(float)
                net = v_os - v_fs
                m_net, lo, hi = paired_boot_ci(net, rng)
                try:
                    w_p = float(wilcoxon(v_os, v_fs, alternative="greater").pvalue)
                except ValueError:
                    w_p = 1.0
                print(f"  {sig:12s} | Orig={v_o.mean():+6.3f} | OutMask={v_os.mean():+6.3f} | FullSpanMask={v_fs.mean():+6.3f} | Net(Out-Span)={m_net:+6.3f} [{lo:+6.3f},{hi:+6.3f}] p={w_p:.4g}")

    pd.DataFrame(rows).to_csv(REINF_DIR / "r1_counterfactual_faithfulness.csv", index=False, encoding="utf-8-sig")


def eval_r2(rng: np.random.Generator) -> None:
    sib_map = pd.read_csv(REINF_DIR / "reinf_hns_sib_map.csv", keep_default_na=False)
    gold = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    fg = gold.merge(gen, on="candidate_id", how="inner")
    fg["gold_label"] = fg["assignment_level"].str.strip().str.lower()
    fg["keep_ok"] = ((fg["gold_label"] == "atomic_exact") & (fg["pred_atomic_id"] == fg["atomic_event_id"])).astype(int)
    fg["backoff_ok"] = ((fg["gold_label"] == "episode_only") & (fg["pred_episode_id"] == fg["episode_id"])).astype(int)

    rows = []
    print("\n================ R2: HN STORIES CAUSAL SIBLING ABLATION (Direct A/B) ================")
    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        res = load_jsonl(REM_OUT / f"{prefix}_reinf_hsib_direct.jsonl")
        df = sib_map.merge(res[["uid", "margin_b_minus_a"]], on="uid").merge(
            fg[["candidate_id", "gold_label", "keep_ok", "backoff_ok"]], on="candidate_id", how="inner"
        )
        dec = df[(df["keep_ok"] == 1) | (df["backoff_ok"] == 1)]
        print(f"\n--- {mname} | HN Stories Multi-Child (n={len(df)//3}, dec={len(dec)//3}) ---")
        for cond in ["real", "hidden", "unrelated"]:
            c_all = df[df["cond"] == cond]
            c_dec = dec[dec["cond"] == cond]
            auc = roc_auc_score(c_dec["keep_ok"], c_dec["margin_b_minus_a"])
            keep = c_all["margin_b_minus_a"] >= 0.0
            ret = int((keep & (c_all["keep_ok"] == 1)).sum())
            resc = int(((~keep) & (c_all["backoff_ok"] == 1)).sum())
            od = int((keep & (c_all["gold_label"] == "episode_only")).sum())
            mean_m = float(c_all["margin_b_minus_a"].mean())
            print(f"  cond={cond:10s}: AUC={auc:.4f} | mean_margin={mean_m:+.3f} | keep={int(keep.sum()):3d}/{len(c_all)} | RetAt={ret}/{int(c_all['keep_ok'].sum())} | RescEp={resc}/{int(c_all['backoff_ok'].sum())} | RemOD={od}")
            rows.append({
                "platform": "HN_Stories320", "model": mname, "cond": cond,
                "n_all": len(c_all), "n_dec": len(c_dec), "pos": int(c_dec["keep_ok"].sum()),
                "AUC": round(float(auc), 4), "mean_margin": round(mean_m, 4),
                "zero_thr_keep": int(keep.sum()), "RetAt": ret, "RescEp": resc, "RemOD": od,
            })

    pd.DataFrame(rows).to_csv(REINF_DIR / "r2_hn_sibling_ablation.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    rng = np.random.default_rng(SEED)
    eval_r1(rng)
    eval_r2(rng)


if __name__ == "__main__":
    main()
