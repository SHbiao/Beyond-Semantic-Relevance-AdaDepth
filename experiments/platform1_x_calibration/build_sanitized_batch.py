"""Build strictly sanitized input JSONL for remote fixed-candidate depth evaluation.
Keeps all gold labels, original IDs, and storyline mappings strictly local.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import pandas as pd

ZIP_PATH = Path(r"d:\工作文件\学术\Event_Linking\0.ESWA\Anonymized_Reproducibility_Package.zip")
RAW_CSV = Path(r"E:\blue_bird\download_data\理论测试集\deduplicated_expansion\dedup_mentions_placement_corrected.csv")
OUT_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_str(v) -> str:
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none", "null"} else s


def main() -> None:
    with zipfile.ZipFile(ZIP_PATH) as z:
        base = "GA_HEL_ESWA_ANONYMIZED_REPRODUCIBILITY_PACKAGE/datasets/expansion/"
        g = pd.read_csv(z.open(base + "model_evaluation_v1_0/gahel_g_joined_full_expansion.csv"), keep_default_na=False)
        sl = pd.read_csv(z.open(base + "event_cards_v3_2_frozen/storylines_v3_2_frozen.csv"), keep_default_na=False)
        ep = pd.read_csv(z.open(base + "event_cards_v3_2_frozen/episodes_v3_2_frozen.csv"), keep_default_na=False)
        at = pd.read_csv(z.open(base + "event_cards_v3_2_frozen/atomic_events_v3_2_frozen.csv"), keep_default_na=False)

    raw = pd.read_csv(RAW_CSV, keep_default_na=False, dtype=str)
    g["tid"] = g["tweet_id"].astype(str).str.strip()
    raw["tid"] = raw["tweet_id"].astype(str).str.strip()
    merged = g.merge(raw.drop_duplicates("tid")[["tid", "text_clean"]], on="tid", how="left")
    assert (merged["text_clean"].fillna("") != "").all(), "Missing text_clean for some records!"

    # Build neutral card description lookup (no internal IDs exposed)
    sl_map = {}
    sl_title_col = next((c for c in ["storyline_title", "title", "canonical_title", "summary"] if c in sl.columns), None)
    sl_desc_col = next((c for c in ["boundary_note", "canonical_summary", "description", "scope_note"] if c in sl.columns), None)
    for _, r in sl.iterrows():
        parts = []
        if sl_title_col and clean_str(r[sl_title_col]):
            parts.append(clean_str(r[sl_title_col]))
        if sl_desc_col and clean_str(r[sl_desc_col]):
            parts.append(clean_str(r[sl_desc_col]))
        sl_map[r["storyline_id"]] = " | ".join(parts)

    ep_map = {}
    for _, r in ep.iterrows():
        parts = [clean_str(r.get("episode_title", ""))]
        if clean_str(r.get("canonical_event_date", "")):
            parts.append(f"Date: {clean_str(r['canonical_event_date'])}")
        if clean_str(r.get("boundary_note", "")):
            parts.append(f"Scope: {clean_str(r['boundary_note'])}")
        if clean_str(r.get("stage_unresolved_loss_policy", "")):
            parts.append(f"Rule: {clean_str(r['stage_unresolved_loss_policy'])}")
        ep_map[r["episode_id"]] = " | ".join(p for p in parts if p)

    at_map = {}
    active_by_ep: dict[str, list[str]] = {}
    for _, r in at.iterrows():
        aid = r["atomic_event_id"]
        eid = r["episode_id"]
        parts = [clean_str(r.get("canonical_summary", ""))]
        if clean_str(r.get("canonical_event_date", "")):
            parts.append(f"Date: {clean_str(r['canonical_event_date'])}")
        for col, tag in [
            ("boundary_clarification_v3_1", "Boundary"),
            ("generic_reference_rule_v3_1", "GenericRule"),
            ("fallback_rule_v3_2", "Fallback"),
            ("generic_fallback_policy", "FallbackPolicy"),
        ]:
            val = clean_str(r.get(col, ""))
            if val:
                parts.append(f"{tag}: {val}")
        at_map[aid] = " | ".join(p for p in parts if p)
        if str(r.get("retained_as_target", "")).strip().lower() == "true":
            active_by_ep.setdefault(eid, []).append(aid)

    # Select the 299 fixed GA-HEL-G atomic_exact candidates
    sub = merged[merged["predicted_label"] == "atomic_exact"].copy().reset_index(drop=True)
    assert len(sub) == 299, f"Expected 299 atomic predictions, got {len(sub)}"

    batch_path = OUT_DIR / "batch_in.jsonl"
    map_rows = []
    with batch_path.open("w", encoding="utf-8", newline="\n") as f:
        for idx, r in sub.iterrows():
            uid = f"item_{idx + 1:04d}"
            sid = clean_str(r["predicted_storyline_ids"])
            eid = clean_str(r["predicted_episode_ids"])
            aid = clean_str(r["predicted_atomic_ids"])
            sib_ids = [x for x in active_by_ep.get(eid, []) if x != aid]
            sib_descs = [at_map[x] for x in sib_ids if x in at_map]

            rec = {
                "uid": uid,
                "ts": clean_str(r["created_at"]),
                "has_media": str(r["media_present"]).strip().lower() == "true",
                "text": clean_str(r["text_clean"]),
                "grp_desc": sl_map.get(sid, ""),
                "parent_desc": ep_map.get(eid, ""),
                "child_desc": at_map.get(aid, ""),
                "siblings": sib_descs,
                "n_siblings": len(sib_descs),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            map_rows.append({
                "uid": uid,
                "clean_gold_candidate_id": r["clean_gold_candidate_id"],
                "pool_storyline_id": r["pool_storyline_id"],
                "pred_storyline_id": sid,
                "pred_episode_id": eid,
                "pred_atomic_id": aid,
                "gold_label": r["gold_label"],
                "gold_storyline_id": r["gold_storyline_id"],
                "gold_episode_id": r["gold_episode_id"],
                "gold_atomic_id": r["gold_atomic_id"],
                "n_siblings": len(sib_descs),
                "keep_ok": int((r["gold_label"] == "atomic_exact") and (aid == r["gold_atomic_id"])),
                "backoff_ok": int((r["gold_label"] == "episode_only") and (eid == r["gold_episode_id"])),
            })

    map_df = pd.DataFrame(map_rows)
    map_df.to_csv(OUT_DIR / "local_id_map.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {len(sub)} sanitized records to {batch_path} ({batch_path.stat().st_size / 1024:.1f} KB)")
    print(f"Local map saved: keep_ok={map_df['keep_ok'].sum()}, backoff_ok={map_df['backoff_ok'].sum()}, single_child={(map_df['n_siblings']==0).sum()}")


if __name__ == "__main__":
    main()
