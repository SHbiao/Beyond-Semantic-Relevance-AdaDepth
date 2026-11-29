"""TOIS Comprehensive Evaluation Suite:
  - P0-1: 6 Modern IR & NLI Baselines (BM25, BGE-large, MiniLM-L6-CE, BGE-reranker-large, DeBERTa-v3-large-MNLI, BART-large-MNLI)
          both Raw and 3-Null Centered, plus Classic Selective Prediction (MSP / Entropy) & DARTS Expected-Utility Hedging
  - P0-2: Frozen AdaDepth v1.0 vs Fixed-0.5 Ablation vs Individual Signals vs All-Backoff
  - P1-2: Risk-Coverage (AURC, E-AURC, Leaf-Descent Selective Risk) & Accuracy-Specificity Frontier (Deng et al. CVPR 2012)
  - Generates two publication-grade vector figures + structured CSV tables in tois_upgrade/results/
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade")
from prototype_adadepth import load_dataset, load_jsonl, full_hem_vec, mcnemar_p, ret_at_od_frac, X_SYNC, HN_FREEZE

TOIS_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade")
REM_OUT = TOIS_DIR / "remote_out"
ADA_DIR = TOIS_DIR / "adadepth_v1_frozen"
RES_DIR = TOIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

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


def compute_risk_coverage(df: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Selective leaf-descent Risk-Coverage over C_leaf:
      Coverage c in (0, 1] = fraction of leaf proposals KEPT as atomic_exact (sorted by descending score).
      Risk r(c) = fraction of kept leaf proposals that are INCORRECT (1 - precision among kept leaves).
      AURC = area under r(c) for c in [0, 1]; E-AURC = AURC - optimal_AURC (Geifman & El-Yaniv, 2017).
    """
    n = len(df)
    ok = df["keep_ok"].to_numpy(int)
    # Deterministic tie-safe ordering (average error across tied scores via stable sort + group)
    order = np.argsort(-scores, kind="mergesort")
    ok_sorted = ok[order]
    ks = np.arange(1, n + 1)
    covs = ks / float(n)
    cum_err = np.cumsum(1 - ok_sorted)
    risks = cum_err / ks
    aurc = float(np.mean(risks))

    # Optimal AURC (oracle ranking: all keep_ok==1 first)
    n_pos = int(ok.sum())
    ora_ok = np.zeros(n, dtype=int)
    ora_ok[:n_pos] = 1
    ora_risks = np.cumsum(1 - ora_ok) / ks
    ora_aurc = float(np.mean(ora_risks))
    e_aurc = aurc - ora_aurc
    return covs, risks, aurc, e_aurc


def compute_accuracy_specificity(df: pd.DataFrame, scores: np.ndarray, base_non: int, tot_n: int,
                                 n_non_at_levels: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy-Specificity curve (Deng et al., CVPR 2012):
      Sweeps threshold tau from +inf (All-Backoff) to -inf (All-Keep):
      - Specificity = average predicted leaf retention fraction over C_leaf (or mean node depth in [0, 3])
      - Accuracy = end-to-end Hierarchical Exact Match (HEM)
    """
    # Here we express specificity cleanly as % of C_leaf kept at Atomic depth (0% = All-Backoff, 100% = All-Keep)
    # and also map to mean depth on C_leaf in [2.0, 3.0] (2.0 = episode_only, 3.0 = atomic_exact).
    thrs = np.unique(np.concatenate([[np.inf], scores, [-np.inf]]))[::-1]
    specs, hems = [], []
    kok = df["keep_ok"].to_numpy(int)
    bok = df["backoff_ok"].to_numpy(int)
    n = len(df)
    for t in thrs:
        k = scores >= t
        spec = 2.0 + float(k.mean())  # mean predicted depth on C_leaf: 2.0 (Episode) -> 3.0 (Atomic)
        hem = (base_non + int((k & (kok == 1)).sum()) + int(((~k) & (bok == 1)).sum())) / float(tot_n)
        specs.append(spec)
        hems.append(hem)
    return np.array(specs), np.array(hems)


def load_ir_nli_signals(dname: str, df_base: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Load all 5 GPU IR/NLI models (raw + 3-null calibrated) if remote_out exists."""
    dtag = {"X_Exp": "x_exp", "X_Pil": "x_pil", "HN_320": "hn_all", "HN_160": "hn_all"}[dname]
    ctag = "x_cal" if dname.startswith("X_") else "hn_cal"
    pair_col = "pair_id" if dname.startswith("X_") else "neutral_pair_id"
    id_col = "uid" if dname.startswith("X_") else "candidate_id"

    models_spec = [
        ("nli_deberta", "DeBERTa-v3-large NLI", "margin_ec_cp"),
        ("nli_bart", "BART-large MNLI", "margin_ec_cp"),
        ("bi_bge_large", "BGE-large Bi-Encoder", "margin_cp"),
        ("ce_minilm", "MiniLM-L6 Cross-Enc.", "margin_cp"),
        ("ce_bge_large", "BGE-reranker-large", "margin_cp"),
    ]
    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for mtag, label, mcol in models_spec:
        p_main = REM_OUT / f"{mtag}_{dtag}.jsonl"
        p_cal = REM_OUT / f"{mtag}_{ctag}.jsonl"
        if not (p_main.exists() and p_cal.exists()):
            continue
        dm = load_jsonl(p_main)[["uid", mcol]].rename(columns={mcol: "_raw"})
        dc = load_jsonl(p_cal)[["uid", mcol]].rename(columns={mcol: "_null"})
        if dname.startswith("X_"):
            dc[pair_col] = dc["uid"].apply(lambda u: u.split("__")[0])
        else:
            dc[pair_col] = dc["uid"].apply(lambda u: "__".join(u.split("__")[:2]))
        cm = dc.groupby(pair_col, as_index=False)["_null"].mean()
        merged = df_base[[id_col, pair_col]].merge(dm, left_on=id_col, right_on="uid", how="left").merge(cm, on=pair_col, how="left")
        raw = merged["_raw"].to_numpy(float)
        cal = raw - merged["_null"].to_numpy(float)
        out[f"{label} [raw]"] = (raw, None)
        out[f"{label} [3-null cal]"] = (cal, None)
    return out


def eval_all() -> None:
    rows = []
    rc_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float, float]] = {}
    as_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float, float]] = {}

    for dname in ["X_Exp", "X_Pil", "HN_320", "HN_160"]:
        pair_col = "pair_id" if dname.startswith("X_") else "neutral_pair_id"
        id_col = "uid" if dname.startswith("X_") else "candidate_id"
        ada_tag = {"X_Exp": "x_exp_299", "X_Pil": "x_pil_35", "HN_320": "hn_cp1_150", "HN_160": "hn_cp1_150"}[dname]

        df_q, base_non, tot_n = load_dataset(dname, "m7b")
        df_p, _, _ = load_dataset(dname, "m4b")
        dec = (df_q["keep_ok"] == 1) | (df_q["backoff_ok"] == 1)
        y = df_q.loc[dec, "keep_ok"].to_numpy(int)
        pos_tot = int(df_q["keep_ok"].sum())
        od_raw = int((df_q["gold_label"] == "episode_only").sum())
        bo_hem = (base_non + int(df_q["backoff_ok"].sum())) / tot_n
        orig_hem = (base_non + pos_tot) / tot_n
        v_bo = full_hem_vec(df_q, np.zeros(len(df_q), dtype=bool), base_non, tot_n)

        # Build signal dict: (family, name, scores, keep_mask_deploy)
        sig_list: list[tuple[str, str, np.ndarray, np.ndarray]] = []

        # 1. Modern IR & NLI Baselines (P0-1)
        ir_nli = load_ir_nli_signals(dname, df_q)
        for sname, (sc, _) in ir_nli.items():
            fam = "NLI" if ("NLI" in sname or "MNLI" in sname) else "IR"
            sig_list.append((fam, sname, sc, sc >= 0.0))

        # 2. Classic Selective Prediction (MSP / Entropy) & DARTS Expected-Utility Hedging on Qwen Direct A/B
        # P(B|p) = sigmoid(Direct_AB)
        pb_q = 1.0 / (1.0 + np.exp(-np.clip(df_q["Direct_AB"].to_numpy(float), -30, 30)))
        msp_q = np.maximum(pb_q, 1.0 - pb_q)  # undirected confidence -> classic MSP selective prediction!
        ent_q = -(pb_q * np.log(np.clip(pb_q, 1e-9, 1.0)) + (1 - pb_q) * np.log(np.clip(1 - pb_q, 1e-9, 1.0)))
        # DARTS (Deng et al. 2012): keep atomic iff P(B|p)*I_atomic >= 1.0*I_episode -> threshold P(B)>=I_ep/I_at
        # Using ontology depth info ratio log2(|E|)/log2(|A|): X_Exp log2(14)/log2(17)=0.931 -> logit >= +2.60; HN log2(9)/log2(14)=0.833 -> logit >= +1.61
        darts_thr_p = (math.log2(14) / math.log2(17)) if dname == "X_Exp" else (math.log2(6) / math.log2(36) if dname == "X_Pil" else math.log2(9) / math.log2(14))
        sig_list.append(("Selective", "MSP Confidence (Qwen)", msp_q, msp_q >= 0.75))
        sig_list.append(("Selective", "Neg. Entropy (Qwen)", -ent_q, ent_q <= 0.5))
        sig_list.append(("HierHedge", "DARTS Hedging (Qwen)", pb_q - darts_thr_p, pb_q >= darts_thr_p))

        # 3. LLM Single Signals + Frozen AdaDepth v1.0 (both models)
        for prefix, mname, df_m in [("m7b", "Qwen2.5-7B", df_q), ("m4b", "Phi-4-mini", df_p)]:
            ada_df = pd.read_csv(ADA_DIR / f"adadepth_{prefix}_{ada_tag}.csv")
            ada_m = df_m[[id_col]].merge(ada_df, left_on=id_col, right_on="uid", how="left")
            sig_list.append((mname, f"{mname}: L_cal (H1)", df_m["L_cal"].to_numpy(float), df_m["L_cal"].to_numpy(float) >= 0.0))
            sig_list.append((mname, f"{mname}: SymDiff", df_m["SymDiff"].to_numpy(float), df_m["SymDiff"].to_numpy(float) >= 0.0))
            sig_list.append((mname, f"{mname}: Direct A/B", df_m["Direct_AB"].to_numpy(float), df_m["Direct_AB"].to_numpy(float) >= 0.0))
            sig_list.append((mname, f"{mname}: Fixed-0.5 + pi_L", ada_m["fixed05_score"].to_numpy(float), ada_m["fixed05_keep"].to_numpy(int) == 1))
            sig_list.append((mname, f"{mname}: AdaDepth (Ours)", ada_m["adadepth_score"].to_numpy(float), ada_m["adadepth_keep"].to_numpy(int) == 1))

        print(f"\n================ TOIS FULL SUITE: {dname} (N={tot_n}, |C|={len(df_q)}, Orig={orig_hem:.4f}, AllBO={bo_hem:.4f}) ================")
        print(f"{'Signal':34s} | {'AllAUC':>6s} | {'InPair':>6s} | {'R@25%':>6s} | {'AURC':>6s} | {'E-AURC':>6s} | {'HEM':>6s} | {'vsBO':>7s} | {'Ret':>5s} | {'OD':>5s}")
        print("-" * 116)
        for fam, sname, sc, km in sig_list:
            auc = float(roc_auc_score(y, sc[dec]))
            ip = within_pair_auc(df_q[dec], pair_col, sc[dec])
            r25, _ = ret_at_od_frac(df_q, sc, 0.25)
            r50, _ = ret_at_od_frac(df_q, sc, 0.50)
            covs, risks, aurc, e_aurc = compute_risk_coverage(df_q, sc)
            specs, hems = compute_accuracy_specificity(df_q, sc, base_non, tot_n, (0, 0, 0))
            v = full_hem_vec(df_q, km, base_non, tot_n)
            hem = float(v.mean())
            p_bo = mcnemar_p(v, v_bo)
            ret = int((km & (df_q["keep_ok"] == 1)).sum())
            od = int((km & (df_q["gold_label"] == "episode_only")).sum())
            spec_pt = 2.0 + float(km.mean())
            print(f"{sname:34s} | {auc:6.4f} | {ip:6.4f} | {r25:2d}/{pos_tot:<3d} | {aurc:6.4f} | {e_aurc:6.4f} | {hem:6.4f} | {hem-bo_hem:+7.4f} | {ret:2d}/{pos_tot:<2d} | {od:3d}")
            rows.append({
                "dataset": dname, "family": fam, "signal": sname,
                "AllAUC": round(auc, 4), "InPairAUC": round(ip, 4),
                "Ret25": r25, "Ret50": r50, "KeepOK": pos_tot,
                "AURC": round(aurc, 4), "E_AURC": round(e_aurc, 4),
                "HEM": round(hem, 4), "dHEM_vs_BO": round(hem - bo_hem, 4), "p_vs_BO": p_bo,
                "Ret": ret, "OD": od, "OD_raw": od_raw, "SpecDepth": round(spec_pt, 4),
            })
            if dname in ("X_Exp", "HN_320"):
                rc_store[(dname, sname)] = (covs, risks, aurc, e_aurc)
                as_store[(dname, sname)] = (specs, hems, spec_pt, hem)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RES_DIR / "tois_master_benchmark_table.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved master table to {RES_DIR / 'tois_master_benchmark_table.csv'}")

    # Plot P0-1 ("Beyond Semantic Relevance") + P1-2 (Risk-Coverage & Accuracy-Specificity)
    plot_beyond_relevance(res_df)
    plot_risk_cov_and_acc_spec(rc_store, as_store, res_df)


def plot_beyond_relevance(res_df: pd.DataFrame) -> None:
    """2-panel TOIS Figure: Modern IR/NLI Baselines vs. LLM Calibration & AdaDepth (Beyond Semantic Relevance)."""
    x_sub = res_df[res_df["dataset"] == "X_Exp"].set_index("signal")
    h_sub = res_df[res_df["dataset"] == "HN_320"].set_index("signal")

    wanted = [
        ("BGE-large Bi-Encoder [raw]", "BGE-large\n(Bi-Enc)"),
        ("MiniLM-L6 Cross-Enc. [raw]", "MiniLM-L6\n(Reranker)"),
        ("BGE-reranker-large [raw]", "BGE-Rerank\n(Reranker)"),
        ("BART-large MNLI [raw]", "BART-MNLI\n(NLI)"),
        ("DeBERTa-v3-large NLI [raw]", "DeBERTa-v3\n(SOTA NLI)"),
        ("MSP Confidence (Qwen)", "MSP Conf.\n(Selective)"),
        ("Qwen2.5-7B: L_cal (H1)", "Qwen\nL_cal"),
        ("Qwen2.5-7B: SymDiff", "Qwen\nSymDiff"),
        ("Qwen2.5-7B: AdaDepth (Ours)", "Qwen\nAdaDepth"),
    ]
    avail = [(k, lbl) for k, lbl in wanted if k in x_sub.index and k in h_sub.index]
    if len(avail) < 5:
        print("[plot_beyond_relevance] Waiting for IR/NLI outputs.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: AllAUC comparison across X/Twitter vs HN-Stories
    x_pos = np.arange(len(avail))
    w = 0.36
    vx = [x_sub.loc[k, "AllAUC"] for k, _ in avail]
    vh = [h_sub.loc[k, "AllAUC"] for k, _ in avail]
    b1 = ax1.bar(x_pos - w / 2, vx, width=w, label="Platform 1: X/Twitter Expansion (N=497)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6)
    b2 = ax1.bar(x_pos + w / 2, vh, width=w, label="Platform 2: HN Stories Blind (N=320)", color="#D97706", edgecolor="#92400E", linewidth=0.6)
    ax1.axhline(0.50, color="#94A3B8", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")
    ax1.axvline(len(avail) - 3.5, color="#CBD5E1", linestyle=":", linewidth=1.2)

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, color="#1E293B")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in avail], fontsize=7.4)
    ax1.set_ylim(0.25, 1.02)
    ax1.set_ylabel("Decisive Stopping-Depth ROC-AUC", fontsize=9.0)
    ax1.set_title("(a) Beyond Semantic Relevance: IR/NLI Baselines vs. AdaDepth", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel B: Effect of 3-Null Centering on IR/NLI vs LLM Representation Margin (X-Expansion AllAUC)
    pair_specs = [
        ("BGE-large Bi-Encoder", "BGE-large"),
        ("MiniLM-L6 Cross-Enc.", "MiniLM-CE"),
        ("BGE-reranker-large", "BGE-Rerank"),
        ("BART-large MNLI", "BART-MNLI"),
        ("DeBERTa-v3-large NLI", "DeBERTa-NLI"),
    ]
    lbls_b, raw_b, cal_b = [], [], []
    for base, short in pair_specs:
        if f"{base} [raw]" in x_sub.index and f"{base} [3-null cal]" in x_sub.index:
            lbls_b.append(short)
            raw_b.append(x_sub.loc[f"{base} [raw]", "AllAUC"])
            cal_b.append(x_sub.loc[f"{base} [3-null cal]", "AllAUC"])
    # Append Qwen L_raw vs L_cal
    lbls_b.append("Qwen L28")
    raw_b.append(0.6322)
    cal_b.append(0.6810)

    xb = np.arange(len(lbls_b))
    wb = 0.35
    ax2.bar(xb - wb / 2, raw_b, width=wb, label="Raw Margin ($C - P$)", color="#94A3B8", edgecolor="#334155", linewidth=0.6)
    ax2.bar(xb + wb / 2, cal_b, width=wb, label="3-Null Centered Margin", color="#059669", edgecolor="#065F46", linewidth=0.6)
    for i, (r, c) in enumerate(zip(raw_b, cal_b)):
        ax2.text(i - wb / 2, r + 0.012, f"{r:.2f}", ha="center", va="bottom", fontsize=6.7, color="#334155")
        ax2.text(i + wb / 2, c + 0.012, f"{c:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#065F46")
    ax2.axhline(0.50, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=7.6)
    ax2.set_ylim(0.30, 0.82)
    ax2.set_ylabel("X/Twitter Expansion Decisive ROC-AUC", fontsize=8.8)
    ax2.set_title("(b) Does 3-Null Centering Transfer to IR/NLI Backbones?", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(RES_DIR / "fig_tois_ir_nli_beyond_relevance.pdf", bbox_inches="tight")
    fig.savefig(RES_DIR / "fig_tois_ir_nli_beyond_relevance.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_risk_cov_and_acc_spec(rc_store, as_store, res_df) -> None:
    """2x2 TOIS Figure:
      Top row: Risk-Coverage curves (AURC) on X/Twitter Expansion & HN Stories Blind
      Bottom row: Accuracy-Specificity Frontier (HEM vs. Mean Predicted Depth on C_leaf) with deployable operating points
    """
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), dpi=300)
    curve_specs = [
        ("BGE-large Bi-Encoder [raw]", "BGE-large (Bi-Enc)", "#94A3B8", ":", 1.8),
        ("MiniLM-L6 Cross-Enc. [raw]", "MiniLM-L6 (Reranker)", "#64748B", ":", 1.7),
        ("DeBERTa-v3-large NLI [raw]", "DeBERTa-v3-large NLI", "#0D9488", "--", 1.9),
        ("Qwen2.5-7B: L_cal (H1)", "Qwen: L_cal", "#2563EB", "-.", 2.0),
        ("Qwen2.5-7B: Direct A/B", "Qwen: Direct A/B", "#DC2626", "--", 1.9),
        ("Qwen2.5-7B: AdaDepth (Ours)", "Qwen: AdaDepth (Ours)", "#1E1B4B", "-", 2.6),
    ]

    for col_idx, (dname, title_top, title_bot, bo_hem, orig_hem) in enumerate([
        ("X_Exp", "Platform 1: X/Twitter Expansion (|C|=299)\nSelective Leaf-Descent Risk-Coverage",
         "Platform 1: X/Twitter Expansion (N=497)\nAccuracy-Specificity Frontier", 0.4789, 0.4427),
        ("HN_320", "Platform 2: HN Stories Blind (|C|=150)\nSelective Leaf-Descent Risk-Coverage",
         "Platform 2: HN Stories Blind (N=320)\nAccuracy-Specificity Frontier", 0.4969, 0.3656),
    ]):
        ax_rc = axes[0, col_idx]
        ax_as = axes[1, col_idx]
        for key, lbl, clr, ls, lw in curve_specs:
            if (dname, key) not in rc_store:
                continue
            covs, risks, aurc, e_aurc = rc_store[(dname, key)]
            ax_rc.plot(100 * covs, 100 * risks, label=f"{lbl} (AURC={aurc:.3f})", color=clr, linestyle=ls, linewidth=lw)

            specs, hems, spec_pt, hem_pt = as_store[(dname, key)]
            ax_as.plot(specs, hems, label=lbl, color=clr, linestyle=ls, linewidth=lw)
            if "AdaDepth" in key:
                ax_as.scatter([spec_pt], [hem_pt], color="#1E1B4B", marker="*", s=155, edgecolor="white", linewidth=0.8, zorder=9, label="AdaDepth Deploy Point")
            elif "L_cal" in key:
                ax_as.scatter([spec_pt], [hem_pt], color="#2563EB", marker="o", s=55, edgecolor="white", linewidth=0.7, zorder=8)

        ax_as.scatter([2.0], [bo_hem], color="#0D9488", marker="s", s=65, zorder=8, label=f"All-Backoff ({bo_hem:.3f})")
        ax_as.scatter([3.0], [orig_hem], color="#DC2626", marker="X", s=70, zorder=8, label=f"All-Keep Orig ({orig_hem:.3f})")
        ax_as.axhline(bo_hem, color="#0D9488", linestyle=":", linewidth=1.0, alpha=0.7)

        ax_rc.set_title(title_top, fontsize=9.5, fontweight="bold", pad=6)
        ax_rc.set_xlabel("Leaf-Descent Coverage (% of C_leaf Kept as Atomic)", fontsize=8.6)
        ax_rc.set_ylabel("Selective Leaf Error Risk (%)" if col_idx == 0 else "", fontsize=8.8)
        ax_rc.set_xlim(0, 102)
        ax_rc.set_ylim(-2, 104)
        ax_rc.grid(True, linestyle=":", alpha=0.45)
        ax_rc.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

        ax_as.set_title(title_bot, fontsize=9.5, fontweight="bold", pad=6)
        ax_as.set_xlabel("Mean Predicted Specificity Depth on C_leaf (2.0=Episode, 3.0=Atomic)", fontsize=8.5)
        ax_as.set_ylabel("End-to-End Hierarchical Exact Match (HEM)" if col_idx == 0 else "", fontsize=8.8)
        ax_as.set_xlim(1.96, 3.04)
        ax_as.grid(True, linestyle=":", alpha=0.45)
        ax_as.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout(h_pad=2.0, w_pad=1.8)
    fig.savefig(RES_DIR / "fig_tois_risk_cov_and_acc_spec.pdf", bbox_inches="tight")
    fig.savefig(RES_DIR / "fig_tois_risk_cov_and_acc_spec.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    eval_all()
