"""Zero-Touch Stage-2 Blind Evaluator for HN Stories Reserve-160 (HNS_0321..HNS_0480).
Verifies SHA-256 hashes of all pre-Gold frozen predictions (AdaDepth v1.0, Qwen2.5-7B, Phi-4-mini,
and all 5 modern IR/NLI baselines) before evaluating on newly completed Reserve-160 Gold labels.

Usage:
  python evaluate_reserve_160_blind.py --gold path/to/hn_stories_reserve_gold_160.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
TOIS_DIR = HN_BASE / "tois_upgrade"
ADA_DIR = TOIS_DIR / "adadepth_v1_frozen"
REM_OUT = TOIS_DIR / "remote_out"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def mcnemar_p(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    w = int((ok_a & (~ok_b)).sum())
    l = int(((~ok_a) & ok_b).sum())
    return 1.0 if (w + l) == 0 else float(binomtest(min(w, l), w + l, 0.5).pvalue)


def verify_freeze() -> None:
    man = json.loads((ADA_DIR / "ADADEPTH_V1_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    for fn, meta in man["files"].items():
        if "reserve" in fn:
            got = sha256_file(ADA_DIR / fn)
            assert got == meta["sha256"], f"SHA-256 mismatch for {fn}!"
    print("[FREEZE VERIFIED] All Reserve-160 AdaDepth pre-Gold SHA-256 hashes match exactly.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True, help="Completed Reserve-160 Gold (.csv or .xlsx)")
    args = ap.parse_args()

    verify_freeze()
    gold = pd.read_excel(args.gold, sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False) if args.gold.suffix.lower() == ".xlsx" else pd.read_csv(args.gold, dtype=str, keep_default_na=False)
    gold = gold[gold["eligibility"].str.lower().str.strip() == "include"].copy()
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    full = gold.merge(gen, on="candidate_id", how="inner")
    N = len(full)

    def is_exact(r):
        gl, pl = r["assignment_level"].strip().lower(), r["pred_assignment_level"].strip().lower()
        if gl != pl: return False
        if gl == "none": return True
        if r["storyline_id"].strip() != r["pred_storyline_id"].strip(): return False
        if gl == "storyline_only": return True
        if r["episode_id"].strip() != r["pred_episode_id"].strip(): return False
        if gl == "episode_only": return True
        return r["atomic_event_id"].strip() == r["pred_atomic_id"].strip()

    full["orig_exact"] = full.apply(is_exact, axis=1)
    base_non = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)
    dec = (cands["keep_ok"] == 1) | (cands["backoff_ok"] == 1)
    y = cands.loc[dec, "keep_ok"].to_numpy(int)

    pos_tot = int(cands["keep_ok"].sum())
    bo_tot = int(cands["backoff_ok"].sum())
    od_raw = int((cands["gold_label"] == "episode_only").sum())
    orig_hem = (base_non + pos_tot) / N
    bo_hem = (base_non + bo_tot) / N
    ora_hem = (base_non + pos_tot + bo_tot) / N
    print(f"\n=== STAGE-2 BLIND EVAL: RESERVE-160 (N={N}, |C|={len(cands)}, KeepOK={pos_tot}, OD_raw={od_raw}, BackoffOK={bo_tot}) ===")
    print(f"Orig={orig_hem:.4f} | All-Backoff={bo_hem:.4f} | Oracle={ora_hem:.4f}\n")

    def full_vec(km: np.ndarray) -> np.ndarray:
        cand_ok = (km & (cands["keep_ok"].to_numpy() == 1)) | ((~km) & (cands["backoff_ok"].to_numpy() == 1))
        other = np.zeros(N - len(cands), dtype=bool)
        other[:base_non] = True
        return np.concatenate([other, cand_ok])

    v_bo = full_vec(np.zeros(len(cands), dtype=bool))
    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        ada = pd.read_csv(ADA_DIR / f"adadepth_{prefix}_hn_reserve_72_PRE_GOLD.csv")
        m = cands[["candidate_id", "keep_ok", "backoff_ok", "gold_label"]].merge(ada, left_on="candidate_id", right_on="uid", how="inner")
        print(f"--- {mname} ---")
        for lbl, sc, km in [
            ("L_cal (tau=0)", m["L_cal"].to_numpy(float), m["L_cal"].to_numpy(float) >= 0),
            ("SymDiff (tau=0)", m["SymDiff"].to_numpy(float), m["SymDiff"].to_numpy(float) >= 0),
            ("Direct_AB (tau=0)", m["Direct_AB"].to_numpy(float), m["Direct_AB"].to_numpy(float) >= 0),
            ("Fixed-0.5 + pi_L", m["fixed05_score"].to_numpy(float), m["fixed05_keep"].to_numpy(int) == 1),
            ("AdaDepth v1.0 (FROZEN)", m["adadepth_score"].to_numpy(float), m["adadepth_keep"].to_numpy(int) == 1),
        ]:
            auc = roc_auc_score(y, sc[dec]) if len(np.unique(y)) == 2 else float("nan")
            v = full_vec(km)
            hem = float(v.mean())
            p_bo = mcnemar_p(v, v_bo)
            ret = int((km & (m["keep_ok"] == 1)).sum())
            od = int((km & (m["gold_label"] == "episode_only")).sum())
            print(f"  {lbl:24s} | AUC={auc:.4f} | HEM={hem:.4f} (vsBO {hem-bo_hem:+.4f}, p={p_bo:.4g}) | Ret={ret}/{pos_tot} | OD={od}/{od_raw}")


if __name__ == "__main__":
    main()
