"""Generate Publication-Grade Vector Figures (Part 1: Independent of R1/R2 remote run):
  - fig01_task_and_stopping_depth.pdf/.png : Open-Set Hierarchical Event Linking + Incremental Assertion Delta(e,a) + Stopping-Depth Funnel (NO Visio!)
  - fig02_gahel_funnel_and_errors.pdf/.png : 2-panel Flagship Diagnostic (A: Scope-Gate Transfer Pilot vs Expansion + Hard-source; B: 277 GA-HEL-G Error Partition highlighting 66.4% Over-descending)
  - fig03_cross_platform_pareto_2x2.pdf/.png : 2x2 Cross-Platform Stopping-Depth Pareto Frontiers (Qwen2.5-7B & Phi-4-mini x X/Twitter Expansion-497 & HN Stories Blind-320)
All figures use unified colorblind-safe academic styling (Okabe-Ito / Nature-clean palette), crisp vector PDF output, and 300-DPI PNG copies for visual QA.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_auc_score

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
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


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def build_x_df(prefix: str) -> pd.DataFrame:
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
    df["Direct_AB"] = df["margin_b_minus_a"]
    df["SymDiff"] = df["sym_diff_c_minus_p"]
    return df


def build_hn_df(prefix: str) -> pd.DataFrame:
    gold = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    full = gold.merge(gen, on="candidate_id", how="inner")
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
    df["Direct_AB"] = df["margin_b_minus_a"]
    df["SymDiff"] = df["sym_diff_c_minus_p"]
    return df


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


def draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.2, fontsize=8.3, bold_first=True, text_color="#0F172A"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h * 0.75, lines[0], ha="center", va="center", fontsize=fontsize + 0.2, fontweight="bold", color=text_color)
        ax.text(x + w / 2, y + h * 0.34, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.5, color="#334155", linespacing=1.24)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold_first else "normal", color=text_color, linespacing=1.25)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, ls="-", rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                          color=color, linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arr)


def make_fig01() -> None:
    """Clean, vector publication-grade task + incremental assertion + stopping-depth schematic."""
    fig, ax = plt.subplots(figsize=(11.8, 5.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Section headers
    ax.text(0.165, 0.965, "(a) Frozen Event Hierarchy & Incremental Assertion", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.text(0.665, 0.965, "(b) Open-Set Linking & Evidence-Supported Stopping-Depth Funnel", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.plot([0.335, 0.335], [0.03, 0.93], color="#CBD5E1", linestyle="--", linewidth=1.1)

    # Left panel: Event Hierarchy
    draw_box(ax, 0.020, 0.77, 0.290, 0.135, "Storyline ($s$)\ne.g., Boeing Starliner CFT (SL24)", fc="#EFF6FF", ec="#1D4ED8")
    draw_box(ax, 0.020, 0.53, 0.290, 0.155, "Episode ($e$),  $\\pi_E(e) = s$\ne.g., NASA uncrewed-return decision\n& SpaceX Crew-9 reassignment", fc="#ECFDF5", ec="#047857")
    draw_box(ax, 0.015, 0.25, 0.138, 0.165, "Atomic ($a_1$)\nNASA formal\nCrew-9 decision", fc="#FFF7ED", ec="#C2410C", fontsize=7.6)
    draw_box(ax, 0.177, 0.25, 0.138, 0.165, "Atomic ($a_2$)\nUncrewed landing\nin New Mexico", fc="#FFF7ED", ec="#C2410C", fontsize=7.6)
    draw_arrow(ax, 0.165, 0.762, 0.165, 0.692, color="#1D4ED8")
    draw_arrow(ax, 0.125, 0.522, 0.084, 0.422, color="#047857")
    draw_arrow(ax, 0.205, 0.522, 0.246, 0.422, color="#047857")

    # Delta callout at bottom left
    draw_box(ax, 0.015, 0.035, 0.300, 0.155, "Incremental Assertion  $\\Delta(e, a)$\nNecessary non-background claim beyond Parent $e$.\nGrounded by verbatim span $S_{\\mathrm{inc}}(p)$ in post $p$.", fc="#FEFCE8", ec="#A16207", fontsize=7.7, text_color="#713F12")

    # Right panel: Funnel
    draw_box(ax, 0.355, 0.72, 0.155, 0.185, "Incoming Post $p$\n(text, timestamp,\nmedia flag)", fc="#F1F5F9", ec="#334155")
    draw_box(ax, 0.545, 0.72, 0.185, 0.185, "Stage 1: Scope Gate\nStoryline & Episode cards\nonly (Atomics hidden)", fc="#E0F2FE", ec="#0369A1")
    draw_arrow(ax, 0.517, 0.812, 0.538, 0.812, color="#334155")

    draw_box(ax, 0.790, 0.75, 0.195, 0.145, "Reject: NONE\n($s=e=a=\\mathrm{NONE}$)", fc="#FEF2F2", ec="#B91C1C", text_color="#991B1B")
    draw_arrow(ax, 0.737, 0.822, 0.783, 0.822, color="#B91C1C")
    ax.text(0.760, 0.855, "Out", fontsize=7.5, color="#B91C1C", ha="center", fontweight="bold")

    draw_box(ax, 0.545, 0.46, 0.185, 0.175, "Stage 2: Path Decoding\nGlobal (GA-HEL-G) or\nLocal (GA-HEL-S) leaf cands", fc="#EDE9FE", ec="#6D28D9")
    draw_arrow(ax, 0.637, 0.712, 0.637, 0.642, color="#0369A1")
    ax.text(0.648, 0.677, "In-Scope", fontsize=7.4, color="#0369A1", ha="left", fontweight="bold")

    draw_box(ax, 0.790, 0.48, 0.195, 0.145, "Coarse Stop\nstoryline_only or\nepisode_only", fc="#ECFDF5", ec="#047857", text_color="#065F46")
    draw_arrow(ax, 0.737, 0.552, 0.783, 0.552, color="#047857")

    draw_box(ax, 0.355, 0.17, 0.375, 0.215, "Stage 3: Evidence-Supported Stopping-Depth Calibration\nScores leaf proposals $\\mathcal{C}_{\\mathrm{leaf}} = \\{(p, e, a)\\}$ via zero-parameter signals:\n• Null-Centered Rep. Margin:  $L_{\\mathrm{cal}} = m(p;e,a) - \\mathbb{E}_{\\mathrm{null}}[m(u;e,a)]$\n• Decoupled Prompt Log-Odds:  SymDiff, Parent$_{inv}$, Direct A/B", fc="#FFFBEB", ec="#B45309", lw=1.6, fontsize=7.6, text_color="#92400E")
    draw_arrow(ax, 0.637, 0.452, 0.637, 0.392, color="#6D28D9")
    ax.text(0.648, 0.422, "Leaf cand $(e, a)$", fontsize=7.4, color="#6D28D9", ha="left", fontweight="bold")

    draw_box(ax, 0.790, 0.245, 0.195, 0.155, "KEEP $\\rightarrow$ atomic_exact\n$(s, e, a)$ if $\\Delta(e,a)$\nsupported by $S_{\\mathrm{inc}}(p)$", fc="#FFF7ED", ec="#C2410C", text_color="#9A3412", fontsize=7.5)
    draw_box(ax, 0.790, 0.035, 0.195, 0.155, "BACKOFF $\\rightarrow$ episode_only\n$(s, e, \\varnothing)$ if parent-level\nframing or no $\\Delta(e,a)$", fc="#ECFDF5", ec="#047857", text_color="#065F46", fontsize=7.5)
    draw_arrow(ax, 0.737, 0.310, 0.783, 0.322, color="#C2410C")
    draw_arrow(ax, 0.737, 0.220, 0.783, 0.125, color="#047857")
    ax.text(0.760, 0.355, "$s \\geq \\tau$", fontsize=7.5, color="#C2410C", ha="center", fontweight="bold")
    ax.text(0.757, 0.118, "$s < \\tau$", fontsize=7.5, color="#047857", ha="center", fontweight="bold")

    draw_box(ax, 0.355, 0.035, 0.375, 0.080, "Deterministic Legal-Path Validator $V_{\\mathcal{H}}$ :  0 post-validation violations", fc="#F1F5F9", ec="#475569", fontsize=7.8, bold_first=True)
    draw_arrow(ax, 0.542, 0.162, 0.542, 0.122, color="#475569", ls=":")

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig01_task_and_stopping_depth.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig01_task_and_stopping_depth.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig02_flagship_diagnostics() -> None:
    """Clean 2-panel vector replacement for GA-HEL's Visio diagnostic figures (for 0.旗舰版):
      Panel A: Scope-Gate Transfer (Pilot vs Expansion overall HEM & Hard-source HEM) + All-Backoff Paradox
      Panel B: 277 GA-HEL-G Expansion Errors Partition showing Over-descending (66.4%) dominates
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    cats = ["Pilot\nOverall", "Pilot\nHard-Pool", "Expansion\nOverall", "Expansion\nHard-Source"]
    full_vals = [0.640, 0.420, 0.441, 0.514]
    gahel_vals = [0.750, 0.820, 0.443, 0.541]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax1.bar(x - w, full_vals, width=w, label="Full Cards LLM", color="#64748B", edgecolor="#1E293B", linewidth=0.6)
    b2 = ax1.bar(x, gahel_vals, width=w, label="GA-HEL-G (Scope-Gated)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6)
    bo_x = [0 + w, 2 + w]
    bo_y = [0.675, 0.479]
    b3 = ax1.bar(bo_x, bo_y, width=w, label="GA-HEL-G + All-Backoff", color="#D97706", edgecolor="#92400E", linewidth=0.6, hatch="//")

    for i, bar in enumerate(b1):
        h = bar.get_height()
        dx = -0.04 if i == 2 else 0.0
        ax1.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#334155")
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.03, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#92400E")

    ax1.annotate("All-Backoff Paradox\n(+3.62 pp over GA-HEL-G)", xy=(2 + w, 0.515), xytext=(2.02, 0.71),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3),
                 fontsize=7.6, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.8))
    ax1.annotate("Scope-gate transfer\n+11.0 pp $\\rightarrow$ +0.2 pp", xy=(0, 0.795), xytext=(0.10, 0.945),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
                 fontsize=7.6, color="#1E3A8A",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#3B82F6", lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylim(0, 1.07)
    ax1.set_ylabel("Hierarchical Exact Match (HEM)", fontsize=9.2)
    ax1.set_title("(a) Scope-Gate Transfer & All-Backoff Paradox", fontsize=10.0, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel B: Horizontal bar chart of 277 GA-HEL-G errors on Expansion
    err_labels = [
        "Over-descending\n(Episode -> Atomic)",
        "Missed rejection\n(NONE -> Linkable)",
        "Sibling-path error\n(Right depth, wrong node)",
        "Under-descending\n(Atomic -> Episode)",
        "False rejection\n(Linkable -> NONE)",
    ]
    err_counts = [184, 41, 31, 16, 5]
    err_pcts = [100.0 * c / 277.0 for c in err_counts]
    err_colors = ["#DC2626", "#64748B", "#0284C7", "#D97706", "#94A3B8"]

    y_pos = np.arange(len(err_labels))[::-1]
    bars = ax2.barh(y_pos, err_counts, height=0.62, color=err_colors, edgecolor="#1E293B", linewidth=0.6)
    for bar, c, p in zip(bars, err_counts, err_pcts):
        ax2.text(c + 3.5, bar.get_y() + bar.get_height() / 2, f"{c} ({p:.1f}%)", va="center", ha="left",
                 fontsize=8.3, fontweight="bold" if c == 184 else "normal", color="#991B1B" if c == 184 else "#1E293B")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(err_labels, fontsize=8.3)
    ax2.set_xlim(0, 238)
    ax2.set_xlabel("Error Count out of 277 GA-HEL-G Expansion Errors", fontsize=9.0)
    ax2.set_title("(b) Mutually Exclusive Expansion Error Partition (N=277)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig02_gahel_funnel_and_errors.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig02_gahel_funnel_and_errors.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig03_pareto_2x2() -> None:
    """2x2 Cross-Platform Stopping-Depth Pareto Frontiers (Qwen2.5-7B & Phi-4-mini x X/Twitter & HN Stories)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True, sharey=True, dpi=300)

    specs = [
        (0, 0, "m7b", build_x_df("m7b"), "Platform 1: X/Twitter Expansion (N=497, |C|=299)\nQwen2.5-7B — Noisy posts, 58.6% low-gap cards"),
        (0, 1, "m7b", build_hn_df("m7b"), "Platform 2: HN Stories Blind (N=320, |C|=150)\nQwen2.5-7B — Crisp headlines, 79.7% high-gap cards"),
        (1, 0, "m4b", build_x_df("m4b"), "Platform 1: X/Twitter Expansion (N=497, |C|=299)\nPhi-4-mini — Noisy posts, 58.6% low-gap cards"),
        (1, 1, "m4b", build_hn_df("m4b"), "Platform 2: HN Stories Blind (N=320, |C|=150)\nPhi-4-mini — Crisp headlines, 79.7% high-gap cards"),
    ]
    curves_spec = [
        ("L_raw", "Raw Rep. Margin (L_final)", "#94A3B8", ":", 1.8),
        ("L_cal", "Null-Centered Rep. (L_cal, H1)", "#1E3A8A", "-", 2.3),
        ("Parent_inv", "Parent-Scope Rej. (Parent_inv, H2)", "#047857", "--", 1.9),
        ("SymDiff", "Decoupled SymDiff (C - P)", "#D97706", "-.", 2.1),
        ("Direct_AB", "Direct A/B Prompt Log-Odds", "#DC2626", "-", 2.2),
    ]

    for r, c, prefix, df, title in specs:
        ax = axes[r, c]
        dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
        y = df.loc[dec, "keep_ok"].to_numpy(int)
        for col, label, color, ls, lw in curves_spec:
            xs, ys = pareto_curve(df, df[col].to_numpy(float))
            auc = roc_auc_score(y, df.loc[dec, col].to_numpy(float))
            ax.plot(xs, ys, label=f"{label} ({auc:.2f})", color=color, linestyle=ls, linewidth=lw)

        # Zero-threshold operating points for L_cal & Direct_AB
        od_tot = max(int((df["gold_label"] == "episode_only").sum()), 1)
        pos_tot = max(int(df["keep_ok"].sum()), 1)
        for col, mk, clr, tag in [("L_cal", "o", "#1E3A8A", "L_cal(0)"), ("Direct_AB", "D", "#DC2626", "Direct(0)")]:
            k0 = df[col].to_numpy(float) >= 0.0
            ox = 100.0 * float((k0 & (df["gold_label"] == "episode_only")).sum()) / od_tot
            ry = 100.0 * float((k0 & (df["keep_ok"] == 1)).sum()) / pos_tot
            ax.scatter([ox], [ry], color=clr, marker=mk, s=48, edgecolor="white", linewidth=0.9, zorder=8)

        ax.scatter([100], [100], color="#0F172A", s=45, zorder=6, label="All-Keep Generator")
        ax.scatter([0], [0], color="#0D9488", marker="s", s=45, zorder=6, label="All-Backoff Baseline")
        ax.scatter([0], [100], color="#7C3AED", marker="*", s=130, zorder=7, label="Keep-vs-Backoff Oracle")
        ax.axvline(25, color="#CBD5E1", linestyle="--", linewidth=0.9)
        ax.axvline(50, color="#CBD5E1", linestyle="--", linewidth=0.9)
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=6)
        ax.set_xlim(-4, 105)
        ax.set_ylim(-4, 106)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.2, handlelength=2.2)

    axes[1, 0].set_xlabel("Remaining Over-descending Errors (% of OD_raw)  [lower is better]", fontsize=9.2)
    axes[1, 1].set_xlabel("Remaining Over-descending Errors (% of OD_raw)  [lower is better]", fontsize=9.2)
    axes[0, 0].set_ylabel("Retained Correct Atomic Links (% of KeepOK)", fontsize=9.2)
    axes[1, 0].set_ylabel("Retained Correct Atomic Links (% of KeepOK)", fontsize=9.2)
    fig.suptitle("Cross-Platform & Cross-Model Stopping-Depth Pareto Frontiers (Circles/Diamonds = Zero-Threshold Points)",
                 fontsize=10.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(FIG_DIR / "fig03_cross_platform_pareto_2x2.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig03_cross_platform_pareto_2x2.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig01()
    make_fig02_flagship_diagnostics()
    make_fig03_pareto_2x2()
    print(f"Generated fig01, fig02, fig03 in {FIG_DIR}")
