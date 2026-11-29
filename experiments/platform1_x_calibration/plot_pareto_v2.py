"""Generate upgraded publication-grade Pareto trade-off curve comparing:
  - Similarity Margin (L28 mean, Child - Parent)
  - Direct Prompt Log-Odds (T1)
  - Free-form Evidence Audit (T2)
  - Symmetric Decoupled Verification (sym_diff = Child_Yes - Parent_Yes)
  - Cross-Model Phi-4-mini (when synced)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SYNC_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
OUT_DIR = SYNC_DIR / "remote_out"
BASE_NON_ATOMIC_HEM = 220 - 107


def load_jsonl(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def compute_curve(df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    thrs = np.unique(np.concatenate([[-1e9], scores, [1e9]]))
    rows = []
    for t in thrs:
        keep = scores >= t
        ret_at = int((keep & (df["keep_ok"] == 1)).sum())
        rem_od = int((keep & (df["gold_label"] == "episode_only")).sum())
        resc = int(((~keep) & (df["backoff_ok"] == 1)).sum())
        rows.append({
            "thr": float(t),
            "retained_atomic": ret_at,
            "rem_overdesc": rem_od,
            "hem": (BASE_NON_ATOMIC_HEM + ret_at + resc) / 497.0,
        })
    return pd.DataFrame(rows).sort_values("rem_overdesc")


def main() -> None:
    id_map = pd.read_csv(SYNC_DIR / "local_id_map.csv", keep_default_na=False)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    specs = [
        ("t2_evid_cmp.jsonl", "margin_b_minus_a", "T2: Free-form Evidence Audit (Qwen2.5-7B)", "#d62728", ":"),
        ("t1_direct.jsonl", "margin_b_minus_a", "T1: Direct A/B Prompt (Qwen2.5-7B)", "#1f77b4", "-."),
        ("t3_sim_margin.jsonl", "margin_child_minus_parent", "T3: Rep. Margin C-P (Qwen2.5-7B)", "#7f7f7f", "--"),
        ("m7b_exp_sym_nli.jsonl", "sym_diff_c_minus_p", "Ours: Symmetric Decoupled Diff (Qwen2.5-7B)", "#e67e22", "-"),
        ("m4b_exp_sym_nli.jsonl", "sym_diff_c_minus_p", "Ours: Symmetric Decoupled Diff (Phi-4-mini)", "#16a085", "-"),
    ]
    for fname, col, label, color, ls in specs:
        p = OUT_DIR / fname
        if not p.exists():
            continue
        df = id_map.merge(load_jsonl(p), on="uid", how="inner")
        c = compute_curve(df, df[col].to_numpy(dtype=float))
        best = c.loc[c["hem"].idxmax()]
        ax.plot(c["rem_overdesc"], c["retained_atomic"],
                label=f"{label} (peak HEM={best['hem']:.3f})",
                color=color, linestyle=ls, linewidth=2.2)

    # Also plot Zero-Parameter Topology-Aware point (m7b)
    if (OUT_DIR / "t1_direct.jsonl").exists() and (OUT_DIR / "t3_sim_margin.jsonl").exists():
        d1 = id_map.merge(load_jsonl(OUT_DIR / "t1_direct.jsonl")[["uid", "margin_b_minus_a"]], on="uid")
        d1 = d1.merge(load_jsonl(OUT_DIR / "t3_sim_margin.jsonl")[["uid", "margin_child_minus_parent"]], on="uid")
        keep_topo = np.where(d1["n_siblings"] == 0, d1["margin_child_minus_parent"] >= 0, d1["margin_b_minus_a"] >= 0)
        ret_t = int((keep_topo & (d1["keep_ok"] == 1)).sum())
        od_t = int((keep_topo & (d1["gold_label"] == "episode_only")).sum())
        hem_t = (BASE_NON_ATOMIC_HEM + ret_t + int(((~keep_topo) & (d1["backoff_ok"] == 1)).sum())) / 497.0
        ax.scatter([od_t], [ret_t], color="#e74c3c", marker="D", s=85, zorder=6,
                   label=f"Zero-Param Topology Rule (HEM {hem_t:.3f})")

    ax.scatter([138], [107], color="#2c3e50", s=70, zorder=5, label="Original GA-HEL-G (HEM 0.443)")
    ax.scatter([0], [0], color="#27ae60", marker="s", s=70, zorder=5, label="All-Backoff to Episode (HEM 0.479)")
    ax.scatter([0], [107], color="#8e44ad", marker="*", s=150, zorder=6, label="Keep-vs-Backoff Oracle (HEM 0.694)")

    ax.set_xlabel("Remaining Over-descending Errors (Episode Gold predicted as Atomic)  ← lower is better")
    ax.set_ylabel("Retained Correct Atomic Links (out of 107)  → higher is better")
    ax.set_title("Stopping-Depth Pareto Frontier: Symmetric Verification & Cross-Model Check (N = 299)")
    ax.set_xlim(-4, 145)
    ax.set_ylim(-4, 114)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(SYNC_DIR / "pareto_stopping_depth_v2.png")
    fig.savefig(SYNC_DIR / "pareto_stopping_depth_v2.pdf")
    print("Saved pareto_stopping_depth_v2.png / .pdf")


if __name__ == "__main__":
    main()
