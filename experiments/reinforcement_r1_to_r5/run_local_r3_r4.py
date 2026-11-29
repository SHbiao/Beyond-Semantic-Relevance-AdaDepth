"""Local Reinforcement Experiments R3 (Layer-Depth & Pooling Ablation) & R4 (BM25 Baseline)
across Platform 1 (X/Twitter Expansion-497, Pilot-200) and Platform 2 (HN Stories Blind-320).
Saves structured CSVs under exp_s2_hn_stories/reinforcement/.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
OUT_DIR = HN_BASE / "reinforcement"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOK_RE = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    return TOK_RE.findall((s or "").lower())


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def within_pair_auc(df: pd.DataFrame, pair_col: str, scores: np.ndarray) -> float:
    tmp = df[[pair_col, "keep_ok", "backoff_ok"]].copy()
    tmp["_s"] = scores
    num, den = 0.0, 0
    for _, grp in tmp.groupby(pair_col):
        pos = grp.loc[grp["keep_ok"] == 1, "_s"].to_numpy(float)
        neg = grp.loc[grp["backoff_ok"] == 1, "_s"].to_numpy(float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        for p in pos:
            num += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
            den += len(neg)
    return num / den if den > 0 else float("nan")


def ret_at_od_frac(df: pd.DataFrame, scores: np.ndarray, q: float) -> tuple[int, int]:
    od_raw = int((df["gold_label"] == "episode_only").sum())
    budget = math.floor(q * od_raw)
    thrs = np.unique(np.concatenate([scores, [np.inf]]))
    best = 0
    for t in thrs:
        k = scores >= t
        if int((k & (df["gold_label"] == "episode_only")).sum()) <= budget:
            r = int((k & (df["keep_ok"] == 1)).sum())
            if r > best:
                best = r
    return best, budget


def run_r3_layer_pooling() -> None:
    """Aggregate 50%/75%/100% layers x mean/last pooling (raw & 3-null calibrated) across both models & platforms."""
    rows = []

    # Platform 1: X/Twitter Expansion & Pilot
    pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
        c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
        mcols = [c for c in c_lay.columns if c.endswith("_margin_cp")]
        cal_mean = c_lay.groupby("pair_id", as_index=False)[mcols].mean()

        for split, map_fn, base_non, tot_n in [
            ("X_Expansion497", "local_id_map.csv", 113, 497),
            ("X_Pilot200", "pilot_local_id_map.csv", 127, 200),
        ]:
            sp_key = "exp" if "Exp" in split else "pil"
            id_map = pd.read_csv(X_SYNC / map_fn, keep_default_na=False)
            id_map = id_map.merge(pmap[pmap["split"] == sp_key][["uid", "pair_id"]], on="uid", how="left")
            d_lay = load_jsonl(X_OUT / f"{prefix}_{sp_key}_layer_sim.jsonl")
            df = id_map.merge(d_lay[["uid"] + mcols], on="uid").merge(cal_mean, on="pair_id", suffixes=("", "_null"))
            dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
            layer_nums = sorted({int(c.split("_")[0][1:]) for c in mcols})
            depth_map = {layer_nums[0]: "50%", layer_nums[1]: "75%", layer_nums[2]: "100%"}

            for col in mcols:
                lnum = int(col.split("_")[0][1:])
                pool = col.split("_")[1]
                for mode in ["raw", "cal"]:
                    sc = df[col].to_numpy(float) if mode == "raw" else (df[col] - df[f"{col}_null"]).to_numpy(float)
                    auc = roc_auc_score(df.loc[dec, "keep_ok"], sc[dec])
                    ip = within_pair_auc(df[dec], "pair_id", sc[dec])
                    keep0 = sc >= 0.0
                    hem0 = (base_non + int((keep0 & (df["keep_ok"] == 1)).sum()) + int(((~keep0) & (df["backoff_ok"] == 1)).sum())) / tot_n
                    r25, _ = ret_at_od_frac(df, sc, 0.25)
                    rows.append({
                        "platform": split, "model": mname, "layer": f"L{lnum}", "depth": depth_map[lnum],
                        "pooling": pool, "mode": mode, "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
                        "HEM0": round(hem0, 4), "Ret25": r25, "KeepOK": int(df["keep_ok"].sum()),
                    })

    # Platform 2: HN Stories Blind-320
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
    base_non_hn = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)

    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        c_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_cal_layer_sim.jsonl")
        c_lay["neutral_pair_id"] = c_lay["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        mcols = [c for c in c_lay.columns if c.endswith("_margin_cp")]
        cal_mean = c_lay.groupby("neutral_pair_id", as_index=False)[mcols].mean()
        d_lay = load_jsonl(HN_FREEZE / f"{prefix}_hns_layer_sim.jsonl")
        df = cands.merge(d_lay[["uid"] + mcols], left_on="candidate_id", right_on="uid").merge(cal_mean, on="neutral_pair_id", suffixes=("", "_null"))
        dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
        layer_nums = sorted({int(c.split("_")[0][1:]) for c in mcols})
        depth_map = {layer_nums[0]: "50%", layer_nums[1]: "75%", layer_nums[2]: "100%"}

        for col in mcols:
            lnum = int(col.split("_")[0][1:])
            pool = col.split("_")[1]
            for mode in ["raw", "cal"]:
                sc = df[col].to_numpy(float) if mode == "raw" else (df[col] - df[f"{col}_null"]).to_numpy(float)
                auc = roc_auc_score(df.loc[dec, "keep_ok"], sc[dec])
                ip = within_pair_auc(df[dec], "neutral_pair_id", sc[dec])
                keep0 = sc >= 0.0
                hem0 = (base_non_hn + int((keep0 & (df["keep_ok"] == 1)).sum()) + int(((~keep0) & (df["backoff_ok"] == 1)).sum())) / len(full)
                r25, _ = ret_at_od_frac(df, sc, 0.25)
                rows.append({
                    "platform": "HN_Stories320", "model": mname, "layer": f"L{lnum}", "depth": depth_map[lnum],
                    "pooling": pool, "mode": mode, "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
                    "HEM0": round(hem0, 4), "Ret25": r25, "KeepOK": int(df["keep_ok"].sum()),
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "r3_layer_pooling_ablation.csv", index=False, encoding="utf-8-sig")
    print("=== R3 LAYER-DEPTH & POOLING ABLATION (cal mode) ===")
    print(res_df[res_df["mode"] == "cal"].to_string(index=False))


def bm25_pair_margins(items: list[dict], k1: float = 1.5, b: float = 0.75) -> dict[str, tuple[float, float, float]]:
    """Compute Okapi BM25(query=text, doc=child) - BM25(query=text, doc=parent) over the unique card corpus."""
    docs: dict[str, list[str]] = {}
    for it in items:
        docs[it["parent_desc"]] = tokenize(it["parent_desc"])
        docs[it["child_desc"]] = tokenize(it["child_desc"])
    N = len(docs)
    avgdl = sum(len(v) for v in docs.values()) / max(N, 1)
    df_cnt: Counter[str] = Counter()
    for toks in docs.values():
        for t in set(toks):
            df_cnt[t] += 1

    def bm25(q_toks: list[str], d_toks: list[str]) -> float:
        tf = Counter(d_toks)
        dl = len(d_toks)
        sc = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            idf = math.log((N - df_cnt[t] + 0.5) / (df_cnt[t] + 0.5) + 1.0)
            f = tf[t]
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6)))
        return sc

    out = {}
    for it in items:
        qt = tokenize(it["text"])
        sp = bm25(qt, docs[it["parent_desc"]])
        sc = bm25(qt, docs[it["child_desc"]])
        out[it["uid"]] = (sc - sp, sc, sp)
    return out


def run_r4_bm25_baseline() -> None:
    """Evaluate zero-parameter lexical BM25(child) - BM25(parent) margin on X-Expansion, X-Pilot, and HN-Stories."""
    rows = []
    # X/Twitter
    pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
    for split, batch_fn, map_fn, base_non, tot_n in [
        ("X_Expansion497", "batch_in.jsonl", "local_id_map.csv", 113, 497),
        ("X_Pilot200", "pilot_batch_in.jsonl", "pilot_local_id_map.csv", 127, 200),
    ]:
        items = [json.loads(l) for l in (X_SYNC / batch_fn).read_text(encoding="utf-8").splitlines() if l.strip()]
        scores_map = bm25_pair_margins(items)
        sp_key = "exp" if "Exp" in split else "pil"
        df = pd.read_csv(X_SYNC / map_fn, keep_default_na=False).merge(
            pmap[pmap["split"] == sp_key][["uid", "pair_id"]], on="uid", how="left"
        )
        df["bm25_margin"] = df["uid"].map(lambda u: scores_map[u][0])
        dec = (df["keep_ok"] == 1) | (df["backoff_ok"] == 1)
        sc = df["bm25_margin"].to_numpy(float)
        auc = roc_auc_score(df.loc[dec, "keep_ok"], sc[dec])
        ip = within_pair_auc(df[dec], "pair_id", sc[dec])
        r25, b25 = ret_at_od_frac(df, sc, 0.25)
        r50, b50 = ret_at_od_frac(df, sc, 0.50)
        keep0 = sc >= 0.0
        hem0 = (base_non + int((keep0 & (df["keep_ok"] == 1)).sum()) + int(((~keep0) & (df["backoff_ok"] == 1)).sum())) / tot_n
        od0 = int((keep0 & (df["gold_label"] == "episode_only")).sum())
        rows.append({
            "platform": split, "signal": "BM25_margin_cp", "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
            "Ret25": f"{r25}/{int(df['keep_ok'].sum())}", "Ret50": f"{r50}/{int(df['keep_ok'].sum())}",
            "HEM0": round(hem0, 4), "OD0": f"{od0}/{int((df['gold_label']=='episode_only').sum())}",
        })

    # HN Stories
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
    base_non_hn = int(full.loc[full["pred_assignment_level"] != "atomic_exact", "orig_exact"].sum())
    cands = full[full["pred_assignment_level"] == "atomic_exact"].copy()
    cands["gold_label"] = cands["assignment_level"].str.strip().str.lower()
    cands["keep_ok"] = ((cands["gold_label"] == "atomic_exact") & (cands["pred_atomic_id"] == cands["atomic_event_id"])).astype(int)
    cands["backoff_ok"] = ((cands["gold_label"] == "episode_only") & (cands["pred_episode_id"] == cands["episode_id"])).astype(int)

    hn_items = [json.loads(l) for l in (HN_FREEZE / "hns_child_cands.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scores_map = bm25_pair_margins(hn_items)
    cands["bm25_margin"] = cands["candidate_id"].map(lambda u: scores_map[u][0])
    dec = (cands["keep_ok"] == 1) | (cands["backoff_ok"] == 1)
    sc = cands["bm25_margin"].to_numpy(float)
    auc = roc_auc_score(cands.loc[dec, "keep_ok"], sc[dec])
    ip = within_pair_auc(cands[dec], "neutral_pair_id", sc[dec])
    r25, _ = ret_at_od_frac(cands, sc, 0.25)
    r50, _ = ret_at_od_frac(cands, sc, 0.50)
    keep0 = sc >= 0.0
    hem0 = (base_non_hn + int((keep0 & (cands["keep_ok"] == 1)).sum()) + int(((~keep0) & (cands["backoff_ok"] == 1)).sum())) / len(full)
    od0 = int((keep0 & (cands["gold_label"] == "episode_only")).sum())
    rows.append({
        "platform": "HN_Stories320", "signal": "BM25_margin_cp", "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
        "Ret25": f"{r25}/{int(cands['keep_ok'].sum())}", "Ret50": f"{r50}/{int(cands['keep_ok'].sum())}",
        "HEM0": round(hem0, 4), "OD0": f"{od0}/{int((cands['gold_label']=='episode_only').sum())}",
    })

    bm_df = pd.DataFrame(rows)
    bm_df.to_csv(OUT_DIR / "r4_bm25_baseline.csv", index=False, encoding="utf-8-sig")
    print("\n=== R4 BM25 LEXICAL BASELINE ===")
    print(bm_df.to_string(index=False))


if __name__ == "__main__":
    run_r3_layer_pooling()
    run_r4_bm25_baseline()
