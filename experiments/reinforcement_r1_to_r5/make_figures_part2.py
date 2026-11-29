"""Generate Publication-Grade Vector Figures (Part 2: After R1/R2 remote run completes):
  - fig04_causal_and_calibration.pdf/.png : 2-panel Diagnostic
      (a) Causal Sibling Ablation (real vs hidden vs length-matched unrelated) across ALL 3 datasets
          (X-Expansion, X-Pilot, HN-Stories) x BOTH models (Qwen2.5-7B, Phi-4-mini) -> proves sibling prompt hypothesis is falsified!
      (b) Null-Text Contextual Calibration Divergence: Prompt Logits collapse vs L_cal (Representation Margin) consistently wins!
  - fig05_gap_and_faithfulness.pdf/.png : 2-panel Mechanism & Faithfulness
      (a) Granularity-Gap Regime Shift (low/medium/high) on X/Twitter Expansion + HN Stories high-gap regime
      (b) Counterfactual Evidence-Span Masking Faithfulness (matched-k delta_masked vs ctrl_masked drops across Qwen2.5-7B & Phi-4-mini)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
REINF_DIR = HN_BASE / "reinforcement"
FIG_DIR = HN_BASE / "flagship_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def make_fig04_causal_and_calibration() -> None:
    r2 = pd.read_csv(REINF_DIR / "r2_hn_sibling_ablation.csv")
    hn_q = {r["cond"]: r["AUC"] for _, r in r2[r2["model"] == "Qwen2.5-7B"].iterrows()}
    hn_p = {r["cond"]: r["AUC"] for _, r in r2[r2["model"] == "Phi-4-mini"].iterrows()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Causal Sibling Ablation across ALL 3 datasets x 2 models (6 groups, 3 bars each)
    groups = [
        "X-Exp\nQwen-7B", "X-Pilot\nQwen-7B", "HN-Stories\nQwen-7B",
        "X-Exp\nPhi-4", "X-Pilot\nPhi-4", "HN-Stories\nPhi-4",
    ]
    real_v = [0.7500, 0.6440, hn_q["real"], 0.5844, 0.5815, hn_p["real"]]
    hid_v  = [0.7596, 0.6332, hn_q["hidden"], 0.5598, 0.6304, hn_p["hidden"]]
    unr_v  = [0.7222, 0.6033, hn_q["unrelated"], 0.5662, 0.5598, hn_p["unrelated"]]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax1.bar(x - w, real_v, width=w, label="Real siblings", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6)
    b2 = ax1.bar(x,     hid_v,  width=w, label="Hidden (0 siblings)", color="#10B981", edgecolor="#065F46", linewidth=0.6)
    b3 = ax1.bar(x + w, unr_v,  width=w, label="Length-matched unrelated", color="#94A3B8", edgecolor="#334155", linewidth=0.6)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=0, color="#1E293B")

    ax1.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.0)
    ax1.set_ylim(0.42, 1.04)
    ax1.set_ylabel("ROC-AUC (Direct A/B, Multi-Child Subset)", fontsize=9.0)
    ax1.set_title("(a) Causal Sibling Ablation Across 3 Datasets (Falsified)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92, ncol=3)

    # Panel B: Null-Text Calibration Delta AUC (Calibrated minus Raw) across Prompt Logits vs Rep. Margin
    # Exact verified numbers from eval_cal_sib.py (X-Expansion) and evaluate_hns_blind_v2.1.py (HN-Stories)
    labels_b = [
        "Direct A/B\n(X, Qwen)",
        "Parent_inv\n(X, Qwen)",
        "SymDiff\n(X, Qwen)",
        "SymDiff\n(X, Phi-4)",
        "L_cal Rep.\n(X, Qwen)",
        "L_cal Rep.\n(X, Phi-4)",
        "L_cal Rep.\n(HN, Qwen)",
        "L_cal Rep.\n(HN, Phi-4)",
    ]
    deltas = [
        0.4428 - 0.5676,  # -0.1248
        0.4209 - 0.6338,  # -0.2129
        0.4969 - 0.6747,  # -0.1778
        0.5449 - 0.5894,  # -0.0445
        0.6810 - 0.6322,  # +0.0488
        0.6281 - 0.6101,  # +0.0180
        0.5765 - 0.5657,  # +0.0108
        0.4860 - 0.4418,  # +0.0442
    ]
    colors_b = ["#DC2626" if d < 0 else "#1D4ED8" for d in deltas]
    y_b = np.arange(len(labels_b))[::-1]
    bars_b = ax2.barh(y_b, deltas, height=0.62, color=colors_b, edgecolor="#1E293B", linewidth=0.6)
    ax2.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax2.axhline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9)

    for bar, d in zip(bars_b, deltas):
        xpos = d - 0.008 if d < 0 else d + 0.008
        ha = "right" if d < 0 else "left"
        ax2.text(xpos, bar.get_y() + bar.get_height() / 2, f"{d:+.3f}", va="center", ha=ha,
                 fontsize=7.8, fontweight="bold", color="#991B1B" if d < 0 else "#1E3A8A")

    ax2.text(-0.262, 3.85, "Prompt Logits:\nOOD Collapse", fontsize=7.6, color="#991B1B", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.7))
    ax2.text(-0.262, 1.05, "Representation\nMargin: Consistent\nGain (4/4)", fontsize=7.6, color="#1E3A8A", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.7))

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=7.8)
    ax2.set_xlim(-0.275, 0.115)
    ax2.set_xlabel("AllAUC Change after 3-Null Calibration ($\\Delta$AUC = Cal $-$ Raw)", fontsize=8.8)
    ax2.set_title("(b) Null-Text Calibration Divergence: Prompt vs. Representation", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig04_causal_and_calibration.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig04_causal_and_calibration.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig05_gap_and_faithfulness() -> None:
    gap_df = pd.read_csv(REINF_DIR / "r5_x_granularity_gap.csv")
    cf_df = pd.read_csv(REINF_DIR / "r1_counterfactual_faithfulness.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.12]})

    # Panel A: Granularity-Gap Regime Shift (Qwen2.5-7B on X low/med/high -> HN high-gap)
    qx = gap_df[gap_df["model"] == "Qwen2.5-7B"].set_index("stratum")
    stages = ["X: Low Gap\n(n=136)", "X: Med Gap\n(n=31)", "X: High Gap\n(n=65)", "HN: High Gap\n(n=59)"]
    x_pos = np.arange(len(stages))
    # HN high-gap AUCs for Qwen2.5-7B from evaluate_hns_blind_v2.1.py (and Direct_AB / SymDiff computed directly if needed)
    # Wait: let's compute HN high-gap exact Direct_AB and SymDiff on the fly so zero numbers are estimated!
    import json
    gold = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    gen = pd.read_csv(HN_BASE / "pre_gold_predictions_frozen" / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    cm = pd.read_csv(HN_BASE / "event_cards_v1_frozen" / "card_incremental_assertion_hn_v1.0_frozen.csv", keep_default_na=False)
    full = gold.merge(gen, on="candidate_id")
    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
    cands = cands.merge(cm[["atomic_event_id", "pre_gold_granularity_gap"]], left_on="pred_atomic_id", right_on="atomic_event_id", how="left", suffixes=("", "_c"))
    d_dir = pd.DataFrame([json.loads(l) for l in (HN_BASE / "pre_gold_predictions_frozen" / "m7b_hns_direct.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    d_sym = pd.DataFrame([json.loads(l) for l in (HN_BASE / "pre_gold_predictions_frozen" / "m7b_hns_sym_nli.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    d_lay = pd.DataFrame([json.loads(l) for l in (HN_BASE / "pre_gold_predictions_frozen" / "m7b_hns_layer_sim.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    c_lay = pd.DataFrame([json.loads(l) for l in (HN_BASE / "pre_gold_predictions_frozen" / "m7b_hns_cal_layer_sim.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    lcol = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
    c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
    cm_null = c_lay.groupby("neutral_pair_id", as_index=False)[lcol].mean().rename(columns={lcol: "null_m"})
    hd = cands.merge(d_dir[["uid", "margin_b_minus_a"]], left_on="candidate_id", right_on="uid").merge(
        d_sym[["uid", "sym_diff_c_minus_p", "child_yes_margin", "parent_yes_margin"]], on="uid"
    ).merge(d_lay[["uid", lcol]].rename(columns={lcol: "L_raw"}), on="uid").merge(cm_null, on="neutral_pair_id")
    hd["L_cal"] = hd["L_raw"] - hd["null_m"]
    from sklearn.metrics import roc_auc_score
    hhi = hd[((hd["keep_ok"] == 1) | (hd["backoff_ok"] == 1)) & (hd["pre_gold_granularity_gap"] == "high")]
    hn_hi_lcal = float(roc_auc_score(hhi["keep_ok"], hhi["L_cal"]))
    hn_hi_dir = float(roc_auc_score(hhi["keep_ok"], hhi["margin_b_minus_a"]))
    hn_hi_sym = float(roc_auc_score(hhi["keep_ok"], hhi["sym_diff_c_minus_p"]))
    hn_hi_ch = float(roc_auc_score(hhi["keep_ok"], hhi["child_yes_margin"]))

    y_lcal = [qx.loc["gap=low", "L_cal"], qx.loc["gap=medium", "L_cal"], qx.loc["gap=high", "L_cal"], hn_hi_lcal]
    y_dir  = [qx.loc["gap=low", "Direct_AB"], qx.loc["gap=medium", "Direct_AB"], qx.loc["gap=high", "Direct_AB"], hn_hi_dir]
    y_sym  = [qx.loc["gap=low", "SymDiff"], qx.loc["gap=medium", "SymDiff"], qx.loc["gap=high", "SymDiff"], hn_hi_sym]
    y_ch   = [qx.loc["gap=low", "Child"], qx.loc["gap=medium", "Child"], qx.loc["gap=high", "Child"], hn_hi_ch]

    ax1.plot(x_pos, y_lcal, marker="o", linewidth=2.3, markersize=7, color="#1E3A8A", label="$L_{\\mathrm{cal}}$ (Rep. Margin)")
    ax1.plot(x_pos, y_dir,  marker="D", linewidth=2.3, markersize=6.5, color="#DC2626", label="Direct A/B Prompt")
    ax1.plot(x_pos, y_sym,  marker="s", linewidth=2.1, markersize=6.2, linestyle="-.", color="#D97706", label="SymDiff ($C - P$)")
    ax1.plot(x_pos, y_ch,   marker="^", linewidth=1.8, markersize=6.2, linestyle="--", color="#059669", label="Child Yes/No")

    ax1.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(stages, fontsize=8.2)
    ax1.set_ylim(0.28, 0.99)
    ax1.set_ylabel("Decisive ROC-AUC (Qwen2.5-7B)", fontsize=9.0)
    ax1.set_title("(a) Granularity-Gap Regime Shift Unifies Both Platforms", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94, ncol=2)

    # Panel B: Counterfactual Evidence-Span Masking Faithfulness (Matched-k Delta vs Control Masking, All n=21)
    sub_cf = cf_df[cf_df["subset"] == "All_Gold_Atomic (n=21)"].copy()
    sigs = ["Direct_AB", "SymDiff", "Child", "Parent_inv"]
    sig_labels = ["Direct A/B", "SymDiff", "Child Y/N", "Parent_inv"]
    x_c = np.arange(len(sigs))
    w_c = 0.20

    q_cf = sub_cf[sub_cf["model"] == "Qwen2.5-7B"].set_index("signal")
    p_cf = sub_cf[sub_cf["model"] == "Phi-4-mini"].set_index("signal")

    q_drop_d = [q_cf.loc[s, "drop_delta"] for s in sigs]
    q_drop_c = [q_cf.loc[s, "drop_ctrl"] for s in sigs]
    p_drop_d = [p_cf.loc[s, "drop_delta"] for s in sigs]
    p_drop_c = [p_cf.loc[s, "drop_ctrl"] for s in sigs]

    ax2.bar(x_c - 1.5 * w_c, q_drop_d, width=w_c, label="Qwen-7B: $\\Delta$-Span Masked", color="#DC2626", edgecolor="#7F1D1D", linewidth=0.6)
    ax2.bar(x_c - 0.5 * w_c, q_drop_c, width=w_c, label="Qwen-7B: Matched-$k$ Control", color="#FCA5A5", edgecolor="#991B1B", linewidth=0.6, hatch="//")
    ax2.bar(x_c + 0.5 * w_c, p_drop_d, width=w_c, label="Phi-4: $\\Delta$-Span Masked", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.6)
    ax2.bar(x_c + 1.5 * w_c, p_drop_c, width=w_c, label="Phi-4: Matched-$k$ Control", color="#93C5FD", edgecolor="#1E40AF", linewidth=0.6, hatch="//")

    ax2.axhline(0.0, color="#0F172A", linewidth=0.9)
    # Significance stars above Qwen / Phi-4 pairs where Wilcoxon p < 0.05
    for i, s in enumerate(sigs):
        pq = q_cf.loc[s, "wilcoxon_ctrl_gt_delta_p"]
        pp = p_cf.loc[s, "wilcoxon_ctrl_gt_delta_p"]
        st_q = "***" if pq < 0.001 else ("**" if pq < 0.01 else ("*" if pq < 0.05 else ""))
        st_p = "***" if pp < 0.001 else ("**" if pp < 0.01 else ("*" if pp < 0.05 else ""))
        if st_q:
            ax2.text(x_c[i] - w_c, max(q_drop_d[i], q_drop_c[i], 0) + 0.12, st_q, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#991B1B")
        if st_p:
            ax2.text(x_c[i] + w_c, max(p_drop_d[i], p_drop_c[i], 0) + 0.12, st_p, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(x_c)
    ax2.set_xticklabels(sig_labels, fontsize=8.4)
    ax2.set_ylim(-0.75, 8.8)
    ax2.set_ylabel("Mean Log-Odds Drop from Original ($s_{\\mathrm{orig}} - s_{\\mathrm{masked}}$)", fontsize=8.8)
    ax2.set_title("(b) Counterfactual $\\Delta$-Span Masking Faithfulness (HN, n=21)", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94, ncol=2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig05_gap_and_faithfulness.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig05_gap_and_faithfulness.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig04_causal_and_calibration()
    make_fig05_gap_and_faithfulness()
    print(f"Generated fig04 and fig05 in {FIG_DIR}")
