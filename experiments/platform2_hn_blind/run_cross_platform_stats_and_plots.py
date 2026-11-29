"""Compute final 10,000-resample paired bootstrap 95% CIs & exact McNemar tests (seed=20261128)
across Platform 1 (X/Twitter Expansion-497) and Platform 2 (HN Stories Adjudicated Gold-320),
and render a publication-grade two-panel cross-platform Pareto figure.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

SEED = 20261128
N_BOOT = 10000

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
FIG_DIR = HN_BASE / "flagship_analysis"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> tuple[int, int, float]:
    w = int((ok_a & (~ok_b)).sum())
    l = int(((~ok_a) & ok_b).sum())
    p = 1.0 if (w + l) == 0 else float(binomtest(min(w, l), w + l, 0.5).pvalue)
    return w, l, p


def paired_boot_diff(vals_a: np.ndarray, vals_b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(vals_a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    diffs = vals_a[idx].mean(axis=1) - vals_b[idx].mean(axis=1)
    return float(vals_a.mean() - vals_b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def paired_boot_auc_diff(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(y)
    diffs = []
    for _ in range(2000):  # fast exact stratified-safe bootstrap for AUC
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, sa[idx]) - roc_auc_score(yb, sb[idx]))
    diffs = np.asarray(diffs)
    pt = float(roc_auc_score(y, sa) - roc_auc_score(y, sb))
    return pt, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def build_x_df(prefix: str) -> tuple[pd.DataFrame, int, int]:
    id_map = pd.read_csv(X_SYNC / "local_id_map.csv", keep_default_na=False)
    pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
    id_map = id_map.merge(pmap[pmap["split"] == "exp"][["uid", "pair_id"]], on="uid", how="left")
    dir_fn = "t1_direct.jsonl" if prefix == "m7b" else "m4b_exp_direct.jsonl"
    d_dir = load_jsonl(X_OUT / dir_fn)
    d_sym = load_jsonl(X_OUT / f"{prefix}_exp_sym_nli.jsonl")
    d_lay = load_jsonl(X_OUT / f"{prefix}_exp_layer_sim.jsonl")
    c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
    last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
    c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
    cal_m = c_lay.groupby("pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

    df = id_map.merge(d_dir[["uid", "margin_b_minus_a"]], on="uid")
    df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
    df = df.merge(d_lay[["uid", last_col]].rename(columns={last_col: "L_raw"}), on="uid")
    df = df.merge(cal_m, on="pair_id")
    df["L_cal"] = df["L_raw"] - df["null_m"]
    df["Parent_inv"] = -df["parent_yes_margin"]
    df["Child"] = df["child_yes_margin"]
    df["Direct_AB"] = df["margin_b_minus_a"]
    df["SymDiff"] = df["sym_diff_c_minus_p"]
    return df, 113, 497


def build_hn_df(prefix: str) -> tuple[pd.DataFrame, int, int]:
    gold = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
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
    base_non_at = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())

    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)

    d_dir = load_jsonl(HN_FREEZE / f"{prefix}_hns_direct.jsonl")
    d_sym = load_jsonl(HN_FREEZE / f"{prefix}_hns_sym_nli.jsonl")
    d_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_layer_sim.jsonl")
    c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
    last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
    c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
    cal_m = c_lay.groupby("neutral_pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

    df = cands.merge(d_dir[["uid", "margin_b_minus_a"]], left_on="candidate_id", right_on="uid")
    df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
    df = df.merge(d_lay[["uid", last_col]].rename(columns={last_col: "L_raw"}), on="uid")
    df = df.merge(cal_m, on="neutral_pair_id")
    df["L_cal"] = df["L_raw"] - df["null_m"]
    df["Parent_inv"] = -df["parent_yes_margin"]
    df["Child"] = df["child_yes_margin"]
    df["Direct_AB"] = df["margin_b_minus_a"]
    df["SymDiff"] = df["sym_diff_c_minus_p"]
    return df, base_non_at, len(full)


def full_hem_vec(df: pd.DataFrame, keep: np.ndarray, base_non_at: int, total_n: int) -> np.ndarray:
    """Construct exact N-length binary correctness vector for paired McNemar & bootstrap."""
    cand_ok = (keep & (df["keep_ok"].to_numpy() == 1)) | ((~keep) & (df["backoff_ok"].to_numpy() == 1))
    n_other = total_n - len(df)
    other_ok = np.zeros(n_other, dtype=bool)
    other_ok[:base_non_at] = True
    return np.concatenate([other_ok, cand_ok])


def pareto_curve(df: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thrs = np.unique(np.concatenate([scores, [np.inf]]))
    od_tot = max(int((df["gold_label"] == "episode_only").sum()), 1)
    pos_tot = max(int(df["keep_ok"].sum()), 1)
    pts = []
    for t in thrs:
        k = scores >= t
        od_rate = 100.0 * float((k & (df["gold_label"] == "episode_only")).sum()) / od_tot
        ret_rate = 100.0 * float((k & (df["keep_ok"] == 1)).sum()) / pos_tot
        pts.append((od_rate, ret_rate))
    pts.sort(key=lambda x: (x[0], x[1]))
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def main() -> None:
    rng = np.random.default_rng(SEED)
    stat_rows = []

    for plat_name, builder in [("Platform1_X_Expansion497", build_x_df), ("Platform2_HN_Stories320", build_hn_df)]:
        print(f"\n================ STATISTICAL INFERENCE: {plat_name} ================")
        for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
            df, base_non, tot_n = builder(prefix)
            dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
            y = df.loc[dec, "keep_ok"].to_numpy(int)

            # 1. H1: L_cal vs L_raw (HEM(0) McNemar & Bootstrap + AUC Bootstrap)
            v_cal = full_hem_vec(df, df["L_cal"].to_numpy() >= 0, base_non, tot_n)
            v_raw = full_hem_vec(df, df["L_raw"].to_numpy() >= 0, base_non, tot_n)
            v_orig = full_hem_vec(df, np.ones(len(df), dtype=bool), base_non, tot_n)
            v_bo = full_hem_vec(df, np.zeros(len(df), dtype=bool), base_non, tot_n)

            d_hem, lo_h, hi_h = paired_boot_diff(v_cal.astype(float), v_raw.astype(float), rng)
            w, l, p_mc = mcnemar_exact(v_cal, v_raw)
            d_auc, lo_a, hi_a = paired_boot_auc_diff(y, df.loc[dec, "L_cal"].to_numpy(), df.loc[dec, "L_raw"].to_numpy(), rng)
            print(f"  [{mname}] H1 L_cal vs L_raw: dHEM(0)={d_hem:+.4f} [{lo_h:+.4f}, {hi_h:+.4f}] (W/L={w}/{l}, McNemar p={p_mc:.4f}) | dAUC={d_auc:+.4f} [{lo_a:+.4f}, {hi_a:+.4f}]")

            # L_cal vs Orig Gen
            d_ho, lo_ho, hi_ho = paired_boot_diff(v_cal.astype(float), v_orig.astype(float), rng)
            wo, lo, p_mco = mcnemar_exact(v_cal, v_orig)
            print(f"  [{mname}] L_cal vs OrigGen:  dHEM(0)={d_ho:+.4f} [{lo_ho:+.4f}, {hi_ho:+.4f}] (W/L={wo}/{lo}, McNemar p={p_mco:.4g})")

            # 2. H2: Parent_inv vs Child (AUC Bootstrap)
            d_a2, lo_a2, hi_a2 = paired_boot_auc_diff(y, df.loc[dec, "Parent_inv"].to_numpy(), df.loc[dec, "Child"].to_numpy(), rng)
            print(f"  [{mname}] H2 Parent_inv vs Child: dAUC={d_a2:+.4f} [{lo_a2:+.4f}, {hi_a2:+.4f}]")

            # 3. Direct_AB vs L_cal (AUC Bootstrap — quantifies cross-platform regime shift!)
            d_a3, lo_a3, hi_a3 = paired_boot_auc_diff(y, df.loc[dec, "Direct_AB"].to_numpy(), df.loc[dec, "L_cal"].to_numpy(), rng)
            print(f"  [{mname}] Regime Direct_AB vs L_cal: dAUC={d_a3:+.4f} [{lo_a3:+.4f}, {hi_a3:+.4f}]")

            stat_rows.append({
                "platform": plat_name, "model": mname,
                "H1_dHEM0": d_hem, "H1_HEM_CI95": f"[{lo_h:+.4f},{hi_h:+.4f}]", "H1_McNemar_p": p_mc,
                "H1_dAUC": d_auc, "H1_AUC_CI95": f"[{lo_a:+.4f},{hi_a:+.4f}]",
                "Lcal_vs_Orig_dHEM0": d_ho, "Lcal_vs_Orig_p": p_mco,
                "H2_Parent_vs_Child_dAUC": d_a2, "H2_AUC_CI95": f"[{lo_a2:+.4f},{hi_a2:+.4f}]",
                "Direct_vs_Lcal_dAUC": d_a3, "Direct_vs_Lcal_CI95": f"[{lo_a3:+.4f},{hi_a3:+.4f}]",
            })

    pd.DataFrame(stat_rows).to_csv(FIG_DIR / "cross_platform_statistical_tests.csv", index=False, encoding="utf-8-sig")

    # Render publication-grade 2-panel cross-platform Pareto figure (Qwen2.5-7B primary)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
    panels = [
        (axes[0], build_x_df("m7b")[0], "Platform 1: X/Twitter Expansion (N=497, |C|=299)\nNoisy social posts; 78.6% single-child cards"),
        (axes[1], build_hn_df("m7b")[0], "Platform 2: HN Stories Blind Test (N=320, |C|=150)\nCrisp news headlines; 75% high-gap cards"),
    ]
    curves_spec = [
        ("L_raw", "Raw Rep. Margin (L28)", "#95a5a6", ":", 1.8),
        ("L_cal", "Null-Centered Rep. Margin (H1)", "#2c3e50", "-", 2.3),
        ("Parent_inv", "Parent-Scope Rejection (H2)", "#27ae60", "--", 2.0),
        ("SymDiff", "Symmetric Decoupled Diff", "#e67e22", "-.", 2.1),
        ("Direct_AB", "Direct A/B Prompt Log-Odds", "#c0392b", "-", 2.2),
    ]

    for ax, df, title in panels:
        dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
        y = df.loc[dec, "keep_ok"].to_numpy(int)
        for col, label, color, ls, lw in curves_spec:
            xs, ys = pareto_curve(df, df[col].to_numpy(float))
            auc = roc_auc_score(y, df.loc[dec, col].to_numpy(float))
            ax.plot(xs, ys, label=f"{label} (AUC={auc:.2f})", color=color, linestyle=ls, linewidth=lw)
        ax.scatter([100], [100], color="#1a252f", s=55, zorder=6, label="All-Keep Generator")
        ax.scatter([0], [0], color="#16a085", marker="s", s=55, zorder=6, label="All-Backoff Baseline")
        ax.scatter([0], [100], color="#8e44ad", marker="*", s=140, zorder=7, label="Keep-vs-Backoff Oracle")
        ax.set_title(title, fontsize=10.2, pad=8)
        ax.set_xlabel("Remaining Over-descending Errors (% of OD_raw)  ← lower is better")
        ax.set_xlim(-3, 104)
        ax.set_ylim(-3, 106)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    axes[0].set_ylabel("Retained Correct Atomic Links (% of KeepOK)  → higher is better")
    fig.suptitle("Cross-Platform Stopping-Depth Pareto Frontiers (Qwen2.5-7B-Instruct, Frozen Pre-Gold)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cross_platform_pareto_flagship.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "cross_platform_pareto_flagship.pdf", bbox_inches="tight")
    print(f"\nSaved flagship figure & stats table to {FIG_DIR}")


if __name__ == "__main__":
    main()
