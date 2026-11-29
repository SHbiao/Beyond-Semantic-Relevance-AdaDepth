"""Batch-size sensitivity experiment for AdaDepth transductive calibration (GPT P0/P1 & Qwen #5):
Evaluates random unlabeled batches B in {16, 32, 64, 128, Full} (100 seeds each) on X-Expansion-497
(M=299) and HN-All-480 (M=222) across both Qwen2.5-7B and Phi-4-mini, reporting mean +/- std HEM
and All-Backoff delta to quantify transductive stability and minimum recommended batch size.
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\工作文件\学术\Event_Linking")
HN_BASE = ROOT / "exp_s2_hn_stories"
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
ADA_DIR = HN_BASE / "tois_upgrade" / "adadepth_v1_frozen"
RES_DIR = HN_BASE / "tois_upgrade" / "results"
X_SYNC = ROOT / "exp_s1_sync"


def mad_z(x: np.ndarray) -> np.ndarray:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < 1e-9:
        scale = float(np.std(x))
    return (x - med) / (scale + 1e-6)


def eval_chunked_batch(df: pd.DataFrame, B: int, N: int, base_non: int, n_seeds: int = 100) -> tuple[float, float, float]:
    """Partition M leaf candidates randomly into disjoint batches of size B (last batch merged if < B/2),
    run zero-parameter AdaDepth independently inside each batch, and measure full-dataset HEM."""
    M = len(df)
    lcal = df["L_cal"].to_numpy(float)
    sym = df["SymDiff"].to_numpy(float)
    dab = df["Direct_AB"].to_numpy(float)
    wgap = df["w_gap"].to_numpy(float)
    kok = df["keep_ok"].to_numpy(int)
    bok = df["backoff_ok"].to_numpy(int)

    if B >= M:
        z_l, z_s, z_d = mad_z(lcal), mad_z(sym), mad_z(dab)
        sc = (1.0 - wgap) * z_l + wgap * 0.5 * (z_s + z_d)
        pi_l = float((lcal >= 0).mean())
        km = sc >= float(np.quantile(sc, 1.0 - pi_l)) if 0 < pi_l < 1 else (np.ones(M, bool) if pi_l >= 1 else np.zeros(M, bool))
        hem = (base_non + int((km & (kok == 1)).sum()) + int(((~km) & (bok == 1)).sum())) / N
        return hem, 0.0, float(km.mean())

    rng = np.random.default_rng(20261129)
    hems, krs = [], []
    for _ in range(n_seeds):
        perm = rng.permutation(M)
        km = np.zeros(M, dtype=bool)
        starts = list(range(0, M, B))
        if len(starts) > 1 and (M - starts[-1]) < B // 2:
            starts.pop()
        for idx_i, st in enumerate(starts):
            en = M if idx_i == len(starts) - 1 else starts[idx_i + 1]
            sub = perm[st:en]
            z_l, z_s, z_d = mad_z(lcal[sub]), mad_z(sym[sub]), mad_z(dab[sub])
            sc = (1.0 - wgap[sub]) * z_l + wgap[sub] * 0.5 * (z_s + z_d)
            pi_l = float((lcal[sub] >= 0).mean())
            if pi_l <= 0.0:
                km[sub] = False
            elif pi_l >= 1.0:
                km[sub] = True
            else:
                km[sub] = sc >= float(np.quantile(sc, 1.0 - pi_l))
        hem = (base_non + int((km & (kok == 1)).sum()) + int(((~km) & (bok == 1)).sum())) / N
        hems.append(hem)
        krs.append(float(km.mean()))
    return float(np.mean(hems)), float(np.std(hems)), float(np.mean(krs))


def main() -> None:
    # X-Expansion-497
    x_m = pd.read_csv(X_SYNC / "local_id_map.csv")[["uid", "keep_ok", "backoff_ok"]]
    x_q = x_m.merge(pd.read_csv(ADA_DIR / "adadepth_m7b_x_exp_299.csv"), on="uid")
    x_p = x_m.merge(pd.read_csv(ADA_DIR / "adadepth_m4b_x_exp_299.csv"), on="uid")

    # HN-All-480
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    g1 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    g2 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_reserve_gold_160_v1.0.csv", dtype=str, keep_default_na=False)
    cc = [c for c in g1.columns if c in g2.columns]
    gall = pd.concat([g1[cc], g2[cc]], ignore_index=True)
    full = gall.merge(gen, on="candidate_id", how="inner")
    def ex(r):
        gl, pl = r["assignment_level"].strip().lower(), r["pred_assignment_level"].strip().lower()
        if gl != pl: return False
        if gl == "none": return True
        if r["storyline_id"].strip() != r["pred_storyline_id"].strip(): return False
        if gl == "storyline_only": return True
        if r["episode_id"].strip() != r["pred_episode_id"].strip(): return False
        if gl == "episode_only": return True
        return r["atomic_event_id"].strip() == r["pred_atomic_id"].strip()
    full["orig_exact"] = full.apply(ex, axis=1)
    hn_base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    hc = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    gl = hc["assignment_level"].str.strip().str.lower()
    hn_m = pd.DataFrame({
        "uid": hc["candidate_id"].astype(str),
        "keep_ok": ((gl == "atomic_exact") & (hc["pred_atomic_id"] == hc["atomic_event_id"])).astype(int),
        "backoff_ok": ((gl == "episode_only") & (hc["pred_episode_id"] == hc["episode_id"])).astype(int),
    })
    hn_q = hn_m.merge(pd.concat([pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv"), pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv")], ignore_index=True), on="uid")
    hn_p = hn_m.merge(pd.concat([pd.read_csv(ADA_DIR / "adadepth_m4b_hn_cp1_150.csv"), pd.read_csv(ADA_DIR / "adadepth_m4b_hn_reserve_72_PRE_GOLD.csv")], ignore_index=True), on="uid")

    rows = []
    for dname, N, base_non, bo_hem, df_q, df_p in [
        ("X-Exp-497", 497, 113, 238/497, x_q, x_p),
        ("HN-All-480", 480, hn_base_non, (hn_base_non + int(hn_m["backoff_ok"].sum()))/480, hn_q, hn_p),
    ]:
        for B in [16, 32, 64, 128, 999]:
            blbl = "Full" if B == 999 else str(B)
            mq, sq, _ = eval_chunked_batch(df_q, B, N, base_non)
            mp, sp, _ = eval_chunked_batch(df_p, B, N, base_non)
            rows.append({
                "dataset": dname, "batch_B": blbl, "All_BO": round(bo_hem, 4),
                "Qwen_mean": round(mq, 4), "Qwen_std": round(sq, 4),
                "Phi4_mean": round(mp, 4), "Phi4_std": round(sp, 4),
            })
    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "p1_batch_size_sensitivity.csv", index=False)
    print("=== BATCH-SIZE SENSITIVITY (100 random partitions per B) ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
