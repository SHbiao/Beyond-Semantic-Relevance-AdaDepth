"""Finish P1-B (w_gap vs expert Granularity Gap g(e,a) correlation on both HN and X-Expansion)
and P1-C (sensitivity envelope of w_gap = alpha*I[|A_e|>=2] + (1-alpha)*d_lex across alpha in {0, 0.25, 0.5, 0.75, 1.0}).
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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


def quantile_keep(scores: np.ndarray, pi_l: float) -> np.ndarray:
    if pi_l <= 0.0:
        return np.zeros(len(scores), dtype=bool)
    if pi_l >= 1.0:
        return np.ones(len(scores), dtype=bool)
    return scores >= float(np.quantile(scores, 1.0 - pi_l))


def main() -> None:
    # 1. Inspect HN card gap column name and compute Spearman rho
    hn_cards = pd.read_csv(HN_BASE / "event_cards_v1_frozen" / "card_incremental_assertion_hn_v1.0_frozen.csv")
    print("HN card columns:", hn_cards.columns.tolist())
    gap_col = next(c for c in hn_cards.columns if "gap" in c.lower())
    ada_hn = pd.concat([
        pd.read_csv(ADA_DIR / "adadepth_m7b_hn_cp1_150.csv"),
        pd.read_csv(ADA_DIR / "adadepth_m7b_hn_reserve_72_PRE_GOLD.csv"),
    ], ignore_index=True)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    hm = ada_hn.merge(gen[["candidate_id", "pred_atomic_id"]], left_on="uid", right_on="candidate_id").merge(
        hn_cards[["atomic_event_id", gap_col]].drop_duplicates(), left_on="pred_atomic_id", right_on="atomic_event_id", how="left"
    )
    gmap = {"low": 0, "medium": 1, "high": 2}
    hm["g_num"] = hm[gap_col].astype(str).str.lower().str.strip().map(gmap)
    hm_v = hm.dropna(subset=["g_num"])
    rho_hn, p_hn = spearmanr(hm_v["w_gap"], hm_v["g_num"])
    print(f"\n=== P1-B (HN-480, n={len(hm_v)}): Spearman rho(w_gap, expert g) = {rho_hn:.4f} (p={p_hn:.3e}) ===")
    print(hm_v.groupby(gap_col)[["w_gap", "d_lex", "n_siblings"]].agg(["count", "mean"]).round(4))

    # Also check card-level (14 unique HN cards) and combined with X-Expansion
    card_lvl = hm_v.groupby(["pred_atomic_id", gap_col, "g_num"])[["w_gap", "d_lex", "n_siblings"]].mean().reset_index()
    rho_c, p_c = spearmanr(card_lvl["w_gap"], card_lvl["g_num"])
    print(f"HN card-level (n={len(card_lvl)} unique active leaves): Spearman rho = {rho_c:.4f} (p={p_c:.4f})")

    # 2. P1-C: Alpha sensitivity envelope for w_gap(alpha) = alpha*I[sib>=1] + (1-alpha)*d_lex
    print("\n=== P1-C: SENSITIVITY ENVELOPE OVER alpha in {0.0, 0.25, 0.50 (AdaDepth), 0.75, 1.0} ===")
    g1 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
    g2 = pd.read_csv(HN_BASE / "gold_v1.0_frozen" / "hn_stories_reserve_gold_160_v1.0.csv", dtype=str, keep_default_na=False)

    def hn_meta(gold_df):
        full = gold_df.merge(gen, on="candidate_id", how="inner")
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
        base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
        c = full[full["pred_assignment_level"] == "atomic_exact"].copy()
        gl = c["assignment_level"].str.strip().str.lower()
        return len(full), base_non, pd.DataFrame({
            "uid": c["candidate_id"].astype(str),
            "keep_ok": ((gl == "atomic_exact") & (c["pred_atomic_id"] == c["atomic_event_id"])).astype(int),
            "backoff_ok": ((gl == "episode_only") & (c["pred_episode_id"] == c["episode_id"])).astype(int),
        })

    x_exp_m = pd.read_csv(X_SYNC / "local_id_map.csv")[["uid", "keep_ok", "backoff_ok"]]
    x_pil_m = pd.read_csv(X_SYNC / "pilot_local_id_map.csv")[["uid", "keep_ok", "backoff_ok"]]
    n_cp1, bn_cp1, hn1_m = hn_meta(g1)
    n_res, bn_res, hn2_m = hn_meta(g2)

    datasets = [
        ("X_Exp", 497, 113, x_exp_m, "x_exp_299"),
        ("X_Pil", 200, 127, x_pil_m, "x_pil_35"),
        ("HN_CP1", n_cp1, bn_cp1, hn1_m, "hn_cp1_150"),
        ("HN_Res", n_res, bn_res, hn2_m, "hn_reserve_72_PRE_GOLD"),
    ]

    sens_rows = []
    for alpha in [0.0, 0.25, 0.50, 0.75, 1.0]:
        dbos = []
        wins = 0
        rec = {"alpha": alpha}
        for dname, N, base_non, cm, ftag in datasets:
            bo_hem = (base_non + int(cm["backoff_ok"].sum())) / N
            for pref, mtag in [("m7b", "Q"), ("m4b", "P")]:
                ada = pd.read_csv(ADA_DIR / f"adadepth_{pref}_{ftag}.csv")
                m = cm.merge(ada, on="uid", how="left")
                has_sib = (m["n_siblings"].to_numpy(float) >= 1).astype(float)
                d_lex = m["d_lex"].to_numpy(float)
                w = alpha * has_sib + (1.0 - alpha) * d_lex
                z_l = mad_z(m["L_cal"].to_numpy(float))
                z_s = mad_z(m["SymDiff"].to_numpy(float))
                z_d = mad_z(m["Direct_AB"].to_numpy(float))
                sc = (1.0 - w) * z_l + w * 0.5 * (z_s + z_d)
                km = quantile_keep(sc, float(m["pi_L"].iloc[0]))
                hem = (base_non + int((km & (m["keep_ok"].to_numpy() == 1)).sum()) + int(((~km) & (m["backoff_ok"].to_numpy() == 1)).sum())) / N
                dbo = (hem - bo_hem) * 100.0
                dbos.append(dbo)
                if dbo > 0:
                    wins += 1
                rec[f"{dname}_{mtag}"] = round(hem, 4)
        rec["Mean_dBO_pp"] = round(float(np.mean(dbos)), 2)
        rec["Wins_of_8"] = wins
        sens_rows.append(rec)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(RES_DIR / "p1_alpha_sensitivity_envelope.csv", index=False)
    print(df_sens.to_string(index=False))


if __name__ == "__main__":
    main()
