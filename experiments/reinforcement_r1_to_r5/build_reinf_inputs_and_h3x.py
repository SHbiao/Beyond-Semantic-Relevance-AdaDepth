"""Build Reinforcement Experiment inputs & run local H3_X (Platform 1 Granularity-Gap Stratification):
  1. H3_X: Stratify Platform 1 (X/Twitter Expansion-497) by card-definition Granularity Gap (low/medium/high)
     and structural parent-child similarity, saving r5_x_granularity_gap.csv.
  2. R1 (Counterfactual Evidence-Span Masking Faithfulness):
     Deterministic matched-k token masking on all 21 HN Stories Gold atomic_exact headlines:
       - orig: intact headline
       - delta_masked: mask k incremental-evidence tokens inside incremental_evidence_span not in parent card
       - ctrl_masked: mask exact same k non-incremental / shared-context tokens (exact token-count control!)
       - (plus full_span_masked & outside_span_masked on strict partial-span headlines)
  3. R2 (HN Stories Causal Sibling Ablation):
     135 multi-child CP1 leaf candidates x {real, hidden, length-matched unrelated} = 405 sanitized rows.
All remote JSONL files use strictly neutral IDs (cf_*, hsib_*) with zero gold labels or paper metadata.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
X_OUT = X_SYNC / "remote_out"
HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
HN_FREEZE = HN_BASE / "pre_gold_predictions_frozen"
HN_CARDS = HN_BASE / "event_cards_v1_frozen"
HN_GOLD = HN_BASE / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv"
OUT_DIR = HN_BASE / "reinforcement"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are",
    "was", "were", "be", "been", "being", "its", "it", "this", "that", "and", "or", "but", "not",
    "after", "over", "into", "than", "more", "will", "says", "said", "has", "have", "had",
}

# Pre-defined card-scope Granularity Gap for X/Twitter Expansion v3.2 (purely from parent_desc vs child_desc)
X_CARD_GAP = {
    # low: child essentially restates the parent episode scope
    "AE31_03_AIRLINE_DELAYS_CANCELLATIONS": "low",
    "AE32_03_FIRST_DAY_US_LAUNCH": "low",
    "AE34_01_TRILOGUE_POLITICAL_DEAL": "low",
    "AE34_02_PARLIAMENT_APPROVAL_VOTE": "low",
    "AE34_03_COUNCIL_FINAL_ADOPTION": "low",
    # medium: child isolates one of two tightly paired facets in parent scope
    "AE31_01_FALCON_UPDATE_RELEASED": "medium",
    "AE31_02_WINDOWS_HOSTS_BSOD_LOOP": "medium",
    "AE33_01_IFT1_LIFTOFF": "medium",
    "AE33_02_IFT1_VEHICLE_LOSS": "medium",
    # high: child demands narrow technical/price/SDK/stage/artifact assertion under broad parent
    "AE31_05B_MICROSOFT_RECOVERY_GUIDANCE": "high",
    "AE31_07_ROOT_CAUSE_PUBLISHED": "high",
    "AE32_01A_VISION_PRO_PRICE_ANNOUNCED": "high",
    "AE32_02A_VISIONOS_SDK_AVAILABLE": "high",
    "AE33_03_IFT2_HOT_STAGING": "high",
    "AE33_04A_IFT2_SUPER_HEAVY_LOSS": "high",
    "AE33_04B_IFT2_SHIP_LOSS": "high",
    "AE33_06_IFT3_REENTRY_LOSS": "high",
}


def load_jsonl(p: Path) -> pd.DataFrame:
    with p.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def run_h3_x() -> None:
    id_map = pd.read_csv(X_SYNC / "local_id_map.csv", keep_default_na=False)
    pmap = pd.DataFrame(json.loads((X_SYNC / "local_pair_map.json").read_text(encoding="utf-8")))
    id_map = id_map.merge(pmap[pmap["split"] == "exp"][["uid", "pair_id"]], on="uid", how="left")
    id_map["card_gap"] = id_map["pred_atomic_id"].map(X_CARD_GAP)
    assert id_map["card_gap"].notna().all(), "Missing card gap mapping!"

    rows = []
    for prefix, mname in [("m7b", "Qwen2.5-7B"), ("m4b", "Phi-4-mini")]:
        dir_fn = "t1_direct.jsonl" if prefix == "m7b" else "m4b_exp_direct.jsonl"
        d_dir = load_jsonl(X_OUT / dir_fn)
        d_sym = load_jsonl(X_OUT / f"{prefix}_exp_sym_nli.jsonl")
        d_lay = load_jsonl(X_OUT / f"{prefix}_exp_layer_sim.jsonl")
        c_lay = load_jsonl(X_OUT / f"{prefix}_cal_layer_sim.jsonl")
        last_col = [c for c in d_lay.columns if c.endswith("_mean_margin_cp")][-1]
        sim_pc_col = last_col.replace("_margin_cp", "_sim_pc")
        c_lay["pair_id"] = c_lay["uid"].apply(lambda u: u.split("__")[0])
        cal_m = c_lay.groupby("pair_id", as_index=False)[last_col].mean().rename(columns={last_col: "null_m"})

        df = id_map.merge(d_dir[["uid", "margin_b_minus_a"]], on="uid")
        df = df.merge(d_sym[["uid", "child_yes_margin", "parent_yes_margin", "sym_diff_c_minus_p"]], on="uid")
        df = df.merge(d_lay[["uid", last_col, sim_pc_col]].rename(columns={last_col: "L_raw", sim_pc_col: "sim_pc"}), on="uid")
        df = df.merge(cal_m, on="pair_id")
        df["L_cal"] = df["L_raw"] - df["null_m"]
        df["Parent_inv"] = -df["parent_yes_margin"]
        df["Child"] = df["child_yes_margin"]
        df["Direct_AB"] = df["margin_b_minus_a"]
        df["SymDiff"] = df["sym_diff_c_minus_p"]

        dec = df[(df["keep_ok"] == 1) | (df["backoff_ok"] == 1)]
        for grp_name, mask_fn in [
            ("gap=low", lambda d: d["card_gap"] == "low"),
            ("gap=medium", lambda d: d["card_gap"] == "medium"),
            ("gap=high", lambda d: d["card_gap"] == "high"),
            ("single_child (sib=0)", lambda d: d["n_siblings"] == 0),
            ("multi_child (sib>=1)", lambda d: d["n_siblings"] >= 1),
        ]:
            sub = dec[mask_fn(dec)]
            rows.append({
                "model": mname, "stratum": grp_name,
                "n_dec": len(sub), "pos": int(sub["keep_ok"].sum()),
                "mean_sim_pc": round(float(sub["sim_pc"].mean()), 4),
                "L_raw": round(float(roc_auc_score(sub["keep_ok"], sub["L_raw"])), 4),
                "L_cal": round(float(roc_auc_score(sub["keep_ok"], sub["L_cal"])), 4),
                "Parent_inv": round(float(roc_auc_score(sub["keep_ok"], sub["Parent_inv"])), 4),
                "Child": round(float(roc_auc_score(sub["keep_ok"], sub["Child"])), 4),
                "SymDiff": round(float(roc_auc_score(sub["keep_ok"], sub["SymDiff"])), 4),
                "Direct_AB": round(float(roc_auc_score(sub["keep_ok"], sub["Direct_AB"])), 4),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "r5_x_granularity_gap.csv", index=False, encoding="utf-8-sig")
    print("=== H3_X: PLATFORM 1 (X/TWITTER EXPANSION) GRANULARITY-GAP & TOPOLOGY STRATIFICATION ===")
    print(out_df.to_string(index=False))


def tokenize_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[A-Za-z0-9']+|[–—\-]|[^\sA-Za-z0-9']+", text)]


def mask_token_indices(text: str, tok_spans: list[tuple[int, int, str]], idxs: set[int]) -> str:
    parts = []
    pos = 0
    for i, (s, e, tok) in enumerate(tok_spans):
        if s > pos:
            parts.append(text[pos:s])
        parts.append("[...]" if i in idxs else tok)
        pos = e
    if pos < len(text):
        parts.append(text[pos:])
    # Collapse adjacent [...] [...] separated only by whitespace/comma
    res = "".join(parts)
    res = re.sub(r"(?:\[\.\.\.\](?:[\s,;]+)?)+", "[...] ", res).strip()
    return re.sub(r"\s+", " ", res)


def build_r1_counterfactual() -> None:
    gold = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
    gen = pd.read_csv(HN_FREEZE / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
    cands_list = [json.loads(l) for l in (HN_FREEZE / "hns_child_cands.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cands_map = {c["uid"]: c for c in cands_list}

    # Also build exact card lookup from neutral catalog + bridge so even the 5 wrong-leaf Gold atomic_exact get their true Gold card!
    cards_ep = pd.read_csv(HN_CARDS / "episodes_hn_v1.0_frozen.csv", dtype=str, keep_default_na=False).set_index("episode_id")
    cards_ae = pd.read_csv(HN_CARDS / "atomic_events_hn_v1.0_frozen.csv", dtype=str, keep_default_na=False).set_index("atomic_event_id")
    cards_sl = pd.read_csv(HN_CARDS / "storylines_hn_v1.0_frozen.csv", dtype=str, keep_default_na=False).set_index("storyline_id")

    # Map canonical atomic_event_id -> exact formatted (grp_desc, parent_desc, child_desc, siblings) as used in hns_child_cands
    gen_map = gen.set_index("candidate_id")
    card_desc_by_aid: dict[str, dict] = {}
    for c in cands_list:
        uid = c["uid"]
        if uid in gen_map.index:
            pa = gen_map.loc[uid, "pred_atomic_id"]
            if pa and pa not in card_desc_by_aid:
                card_desc_by_aid[pa] = {
                    "grp_desc": c["grp_desc"],
                    "parent_desc": c["parent_desc"],
                    "child_desc": c["child_desc"],
                    "siblings": c["siblings"],
                    "n_siblings": c["n_siblings"],
                    "pair_id": c["pair_id"],
                }

    m = gold.merge(gen, on="candidate_id", how="inner")
    ae = m[m["assignment_level"] == "atomic_exact"].copy().reset_index(drop=True)

    cf_rows = []
    map_rows = []
    print("\n=== R1 COUNTERFACTUAL EVIDENCE-SPAN MASKING CONSTRUCTIONS (n=21) ===")
    for idx, r in ae.iterrows():
        cid = r["candidate_id"]
        aid = r["atomic_event_id"]
        eid = r["episode_id"]
        kok = int(r["pred_atomic_id"] == aid)
        txt = r["text_clean"]
        span = r["incremental_evidence_span"].strip()

        # Use the exact frozen card format if this atomic card appeared in hns_child_cands; else reconstruct identically
        if kok == 1:
            meta = {k: cands_map[cid][k] for k in ["grp_desc", "parent_desc", "child_desc", "siblings", "n_siblings", "pair_id", "ts", "has_media"]}
        else:
            if aid in card_desc_by_aid:
                meta = dict(card_desc_by_aid[aid])
            else:
                sl_row = cards_sl.loc[r["storyline_id"]]
                ep_row = cards_ep.loc[eid]
                ae_row = cards_ae.loc[aid]
                sib_aids = [a for a in cards_ae.index if cards_ae.loc[a, "episode_id"] == eid and a != aid]
                meta = {
                    "grp_desc": f"{sl_row['title']} | {sl_row['summary']}",
                    "parent_desc": f"{ep_row['title']} | Date: {ep_row['date_start']} / {ep_row['date_end']} | Scope: {ep_row['scope']}",
                    "child_desc": f"{ae_row['canonical_claim']} | Date: {ae_row['event_date']}",
                    "siblings": [f"{cards_ae.loc[sa, 'canonical_claim']} | Date: {cards_ae.loc[sa, 'event_date']}" for sa in sib_aids],
                    "n_siblings": len(sib_aids),
                    "pair_id": f"gold__{eid}__{aid}",
                }
            meta["ts"] = cands_map[cid]["ts"] if cid in cands_map else r["created_at"][:10]
            meta["has_media"] = False

        # Find exact span char bounds (case-insensitive)
        lo_txt, lo_sp = txt.lower(), span.lower()
        sp_start = lo_txt.find(lo_sp)
        assert sp_start >= 0, f"Span not found in {cid}: {span!r} vs {txt!r}"
        sp_end = sp_start + len(span)

        # Parent anchor vocabulary (tokens in parent_desc + storyline title)
        parent_vocab = set(re.findall(r"[a-z0-9]+", (meta["parent_desc"] + " " + meta["grp_desc"].split("|")[0]).lower()))
        parent_vocab |= {"tiktok", "starliner", "boeing", "deepseek", "nasa", "u", "s", "us", "china"}

        tok_spans = tokenize_spans(txt)
        word_idxs = [i for i, (s, e, t) in enumerate(tok_spans) if re.match(r"^[A-Za-z0-9']+$", t)]

        delta_idxs = []
        non_delta_idxs = []
        for i in word_idxs:
            s, e, tok = tok_spans[i]
            tl = tok.lower().strip("'")
            in_span = (s >= sp_start and e <= sp_end)
            # Incremental token: inside span, non-stopword, NOT in parent anchor vocab
            if in_span and (tl not in STOPWORDS) and (tl not in parent_vocab):
                delta_idxs.append(i)
            elif tl not in STOPWORDS:
                non_delta_idxs.append(i)

        # Fallback if non_delta_idxs is empty: include stopwords or parent tokens
        if not non_delta_idxs:
            non_delta_idxs = [i for i in word_idxs if i not in delta_idxs]
        if not delta_idxs:
            delta_idxs = [i for i in word_idxs if tok_spans[i][0] >= sp_start and tok_spans[i][1] <= sp_end][:2]

        # Match exact token count k = min(|delta|, |non_delta|) for fair length/mask control!
        k = min(len(delta_idxs), len(non_delta_idxs))
        assert k >= 1, f"k=0 for {cid}: delta={delta_idxs}, non={non_delta_idxs}"
        sel_delta = set(delta_idxs[:k])
        sel_ctrl = set(non_delta_idxs[:k])

        txt_delta = mask_token_indices(txt, tok_spans, sel_delta)
        txt_ctrl = mask_token_indices(txt, tok_spans, sel_ctrl)

        cf_id = f"cf_{idx+1:03d}"
        conds = [
            ("orig", txt),
            ("delta_masked", txt_delta),
            ("ctrl_masked", txt_ctrl),
        ]

        # Also add verbatim full-span vs outside-span masking for strict partial-span headlines
        is_partial = (sp_start > 0) or (sp_end < len(txt.strip()))
        if is_partial:
            txt_full_sp = (txt[:sp_start] + "[...]" + txt[sp_end:]).strip()
            txt_out_sp = ((("[...] " if sp_start > 0 else "") + txt[sp_start:sp_end] + (" [...]" if sp_end < len(txt.strip()) else ""))).strip()
            conds.append(("full_span_masked", re.sub(r"\s+", " ", txt_full_sp)))
            conds.append(("outside_span_masked", re.sub(r"\s+", " ", txt_out_sp)))

        print(f"  {cf_id} ({cid}, keep_ok={kok}, k={k}, partial={int(is_partial)}):")
        print(f"    orig : {txt}")
        print(f"    delta: {txt_delta}")
        print(f"    ctrl : {txt_ctrl}")

        for cond_name, ctext in conds:
            uid = f"{cf_id}__{cond_name}"
            cf_rows.append({
                "uid": uid,
                "ts": meta["ts"],
                "has_media": meta["has_media"],
                "text": ctext,
                "grp_desc": meta["grp_desc"],
                "parent_desc": meta["parent_desc"],
                "child_desc": meta["child_desc"],
                "siblings": meta["siblings"],
                "n_siblings": meta["n_siblings"],
            })
            map_rows.append({
                "uid": uid, "cf_id": cf_id, "candidate_id": cid, "gold_atomic_id": aid,
                "neutral_pair_id": meta["pair_id"], "keep_ok": kok, "cond": cond_name,
                "k_masked": k, "is_partial": int(is_partial), "text_variant": ctext,
            })

    with (OUT_DIR / "reinf_cf_in.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in cf_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pd.DataFrame(map_rows).to_csv(OUT_DIR / "reinf_cf_map.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote reinf_cf_in.jsonl: {len(cf_rows)} rows ({len(ae)} items)")


def build_r2_hn_sibling() -> None:
    gold = pd.read_csv(HN_GOLD, dtype=str, keep_default_na=False)
    cp1_ids = set(gold["candidate_id"])
    cands = [json.loads(l) for l in (HN_FREEZE / "hns_child_cands.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cp1_mc = [c for c in cands if c["uid"] in cp1_ids and c.get("n_siblings", 0) >= 1]

    # Pool of all unique atomic cards grouped by grp_desc for length-matched unrelated sibling sampling
    cards_by_grp: dict[str, list[str]] = {}
    for c in cands:
        g = c["grp_desc"]
        cards_by_grp.setdefault(g, [])
        for s in [c["child_desc"]] + list(c["siblings"]):
            if s and s not in cards_by_grp[g]:
                cards_by_grp[g].append(s)

    sib_rows = []
    map_rows = []
    for idx, c in enumerate(cp1_mc):
        other_cards = [s for g, cs in cards_by_grp.items() if g != c["grp_desc"] for s in cs]
        used = set()
        unrel = []
        for real_s in c["siblings"]:
            pool = [s for s in other_cards if s not in used]
            best = min(pool, key=lambda s: (abs(len(s) - len(real_s)), s))
            used.add(best)
            unrel.append(best)

        hsib_id = f"hsib_{idx+1:03d}"
        for cond, sibs in [("real", c["siblings"]), ("hidden", []), ("unrelated", unrel)]:
            uid = f"{hsib_id}__{cond}"
            sib_rows.append({
                "uid": uid,
                "ts": c["ts"],
                "has_media": c["has_media"],
                "text": c["text"],
                "grp_desc": c["grp_desc"],
                "parent_desc": c["parent_desc"],
                "child_desc": c["child_desc"],
                "siblings": sibs,
                "n_siblings": len(sibs),
            })
            map_rows.append({
                "uid": uid, "hsib_id": hsib_id, "candidate_id": c["uid"],
                "cond": cond, "n_siblings_orig": c["n_siblings"],
            })

    with (OUT_DIR / "reinf_hns_sib_in.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in sib_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pd.DataFrame(map_rows).to_csv(OUT_DIR / "reinf_hns_sib_map.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote reinf_hns_sib_in.jsonl: {len(sib_rows)} rows ({len(cp1_mc)} multi-child CP1 items x 3 conditions)")


if __name__ == "__main__":
    run_h3_x()
    build_r1_counterfactual()
    build_r2_hn_sibling()
