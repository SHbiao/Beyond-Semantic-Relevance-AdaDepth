"""Local-only LOSO evaluator for fixed-candidate stopping-depth experiments.
Joins remote neutral outputs with local_id_map.csv to compute:
  - Retention vs Over-descending Pareto curves (overall & LOSO)
  - HEM gains vs GA-HEL-G (0.443) and All-Backoff (0.479)
  - Per-storyline & Single-Child vs Multi-Child breakdown
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SYNC_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
OUT_DIR = SYNC_DIR / "remote_out"
BASE_NON_ATOMIC_HEM = 220 - 107  # 113 correct predictions outside the 299 atomic predictions


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def sweep_curve(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    scores = df[score_col].to_numpy(dtype=float)
    thrs = np.unique(np.concatenate([[-1e9], scores, [1e9]]))
    pts = []
    for t in thrs:
        keep = scores >= t
        ret_atomic = int((keep & (df["keep_ok"] == 1)).sum())
        rem_overdesc = int((keep & (df["gold_label"] == "episode_only")).sum())
        rescued_ep = int(((~keep) & (df["backoff_ok"] == 1)).sum())
        hem_n = BASE_NON_ATOMIC_HEM + ret_atomic + rescued_ep
        pts.append({
            "thr": float(t),
            "kept_n": int(keep.sum()),
            "retained_atomic": ret_atomic,
            "rem_overdesc": rem_overdesc,
            "rescued_ep": rescued_ep,
            "hem": hem_n / 497.0,
        })
    return pd.DataFrame(pts)


def loso_eval(df: pd.DataFrame, score_col: str) -> dict[str, float]:
    """Strict Leave-One-Storyline-Out threshold selection maximizing train HEM."""
    keep_pred = np.zeros(len(df), dtype=bool)
    groups = df["pool_storyline_id"].unique()
    for g in groups:
        tr = df[df["pool_storyline_id"] != g]
        te_idx = df["pool_storyline_id"] == g
        curve = sweep_curve(tr, score_col)
        best_thr = curve.loc[curve["hem"].idxmax(), "thr"]
        keep_pred[te_idx] = df.loc[te_idx, score_col].to_numpy(dtype=float) >= best_thr
    ret_at = int((keep_pred & (df["keep_ok"] == 1)).sum())
    rem_od = int((keep_pred & (df["gold_label"] == "episode_only")).sum())
    resc_ep = int(((~keep_pred) & (df["backoff_ok"] == 1)).sum())
    return {
        "loso_hem": (BASE_NON_ATOMIC_HEM + ret_at + resc_ep) / 497.0,
        "loso_retained_atomic": ret_at,
        "loso_rem_overdesc": rem_od,
        "loso_rescued_ep": resc_ep,
    }


def main() -> None:
    id_map = pd.read_csv(SYNC_DIR / "local_id_map.csv", keep_default_na=False)
    print(f"Loaded local_id_map: {len(id_map)} items | keep_ok={id_map['keep_ok'].sum()} | backoff_ok={id_map['backoff_ok'].sum()}")

    for fname, score_col, label in [
        ("t1_direct.jsonl", "margin_b_minus_a", "T1_Direct_LogOdds"),
        ("t2_evid_cmp.jsonl", "margin_b_minus_a", "T2_EvidenceCmp_LogOdds"),
        ("t3_sim_margin.jsonl", "margin_child_minus_parent", "T3_SimMargin_C_minus_P"),
    ]:
        p = OUT_DIR / fname
        if not p.exists():
            print(f"[skip] {fname} not yet synced")
            continue
        res = load_jsonl(p)
        df = id_map.merge(res, on="uid", how="inner")
        curve = sweep_curve(df, score_col)
        best = curve.loc[curve["hem"].idxmax()]
        loso = loso_eval(df, score_col)
        # Also evaluate zero-threshold operating point (prob_b >= 0.5 <=> margin >= 0)
        keep0 = df[score_col].to_numpy(dtype=float) >= 0.0
        ret0 = int((keep0 & (df["keep_ok"] == 1)).sum())
        od0 = int((keep0 & (df["gold_label"] == "episode_only")).sum())
        hem0 = (BASE_NON_ATOMIC_HEM + ret0 + int(((~keep0) & (df["backoff_ok"] == 1)).sum())) / 497.0
        print(f"\n=== {label} (n={len(df)}/299) ===")
        print(f"  Zero-thr (margin>=0): HEM={hem0:.4f} | retained_atomic={ret0}/107 | rem_overdesc={od0}/138")
        print(f"  Best-curve (oracle thr): HEM={best['hem']:.4f} | retained_atomic={int(best['retained_atomic'])}/107 | rem_overdesc={int(best['rem_overdesc'])}/138")
        print(f"  Strict LOSO transfer:    HEM={loso['loso_hem']:.4f} | retained_atomic={loso['loso_retained_atomic']}/107 | rem_overdesc={loso['loso_rem_overdesc']}/138")


if __name__ == "__main__":
    main()
