"""Generate publication-grade Pareto trade-off curve (Retained Correct Atomic vs Remaining Over-descending)
from synced remote_out/*.jsonl and local_id_map.csv.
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


def compute_curve(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    scores = df[score_col].to_numpy(dtype=float)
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

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    specs = [
        ("t3_sim_margin.jsonl", "margin_child_minus_parent", "Similarity Margin (Child - Parent)", "#7f8c8d", "--"),
        ("t1_direct.jsonl", "margin_b_minus_a", "Direct Prompt Log-Odds (Qwen2.5-7B)", "#2980b9", "-."),
        ("t2_evid_cmp.jsonl", "margin_b_minus_a", "Dual-Channel Evidence Audit (Ours)", "#c0392b", "-"),
    ]
    for fname, col, label, color, ls in specs:
        p = OUT_DIR / fname
        if not p.exists():
            continue
        df = id_map.merge(load_jsonl(p), on="uid", how="inner")
        c = compute_curve(df, col)
        ax.plot(c["rem_overdesc"], c["retained_atomic"], label=label, color=color, linestyle=ls, linewidth=2.2)

    # Reference operating points
    ax.scatter([138], [107], color="#2c3e50", s=70, zorder=5, label="Original GA-HEL-G (HEM 0.443)")
    ax.scatter([0], [0], color="#27ae60", marker="s", s=70, zorder=5, label="All-Backoff to Episode (HEM 0.479)")
    ax.scatter([0], [107], color="#8e44ad", marker="*", s=140, zorder=6, label="Keep-vs-Backoff Oracle (HEM 0.694)")

    ax.set_xlabel("Remaining Over-descending Errors (Episode Gold predicted as Atomic)  ← lower is better")
    ax.set_ylabel("Retained Correct Atomic Links (out of 107)  → higher is better")
    ax.set_title("Stopping-Depth Pareto Frontier on Fixed GA-HEL-G Candidates (N = 299)")
    ax.set_xlim(-4, 145)
    ax.set_ylim(-4, 114)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    out_png = SYNC_DIR / "pareto_stopping_depth.png"
    out_pdf = SYNC_DIR / "pareto_stopping_depth.pdf"
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    print(f"Saved plots to {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
