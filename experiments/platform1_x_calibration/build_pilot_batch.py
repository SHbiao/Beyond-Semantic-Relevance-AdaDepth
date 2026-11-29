"""Build strictly sanitized Pilot input JSONL for blind cross-dataset verification.
Keeps gold labels and original IDs strictly local in pilot_local_id_map.csv.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import pandas as pd

ZIP_PATH = Path(r"d:\工作文件\学术\Event_Linking\0.ESWA\Anonymized_Reproducibility_Package.zip")
RAW_PILOT = Path(r"E:\blue_bird\download_data\理论测试集\deduplicated\dedup_mentions.csv")
OUT_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")


def clean_str(v) -> str:
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none", "null", "n/a"} else s


def main() -> None:
    with zipfile.ZipFile(ZIP_PATH) as z:
        pbase = "GA_HEL_ESWA_ANONYMIZED_REPRODUCIBILITY_PACKAGE/datasets/pilot/"
        pg = pd.read_csv(z.open(pbase + "gold/pilot_gold_v1.0.csv"), keep_default_na=False)
        pp = pd.read_csv(z.open(pbase + "router_inputs/gahel_g_pilot_predictions_sanitized.csv"), keep_default_na=False)
        sl = pd.read_csv(z.open(pbase + "event_cards/storylines.csv"), keep_default_na=False)
        ep = pd.read_csv(z.open(pbase + "event_cards/episodes.csv"), keep_default_na=False)
        at = pd.read_csv(z.open(pbase + "event_cards/atomic_events.csv"), keep_default_na=False)

    rp = pd.read_csv(RAW_PILOT, keep_default_na=False, dtype=str)
    pg["tid"] = pg["tweet_id"].astype(str).str.strip()
    rp["tid"] = rp["tweet_id"].astype(str).str.strip()
    text_col = "text_normalized" if "text_normalized" in rp.columns else "text_raw"

    merged = pg.merge(pp, on="sample_id", suffixes=("_gold", "_pred"))
    merged = merged.merge(rp.drop_duplicates("tid")[["tid", text_col]], on="tid", how="left")
    assert (merged[text_col].fillna("") != "").all(), "Missing text for some Pilot records!"

    # Check original GA-HEL-G Pilot HEM
    def is_exact(r):
        gl = clean_str(r["assignment_level_gold"]).lower()
        pl = clean_str(r["assignment_level_pred"]).lower()
        if gl != pl:
            return False
        if gl == "none":
            return True
        if clean_str(r["storyline_label"]) != clean_str(r["storyline_id"]):
            return False
        if gl == "storyline_only":
            return True
        if clean_str(r["episode_label"]) != clean_str(r["episode_id"]):
            return False
        if gl == "episode_only":
            return True
        return clean_str(r["atomic_event_label"]) == clean_str(r["atomic_id"])

    merged["orig_exact"] = merged.apply(is_exact, axis=1)
    base_non_at = int(merged.loc[merged["assignment_level_pred"] != "atomic_exact", "orig_exact"].sum())

    sl_map = {r["storyline_id"]: " | ".join(p for p in [clean_str(r.get("storyline_name", "")), clean_str(r.get("description", ""))] if p) for _, r in sl.iterrows()}
    ep_map = {}
    for _, r in ep.iterrows():
        parts = [clean_str(r.get("episode_title", ""))]
        if clean_str(r.get("match_date", "")):
            parts.append(f"Date: {clean_str(r['match_date'])}")
        if clean_str(r.get("result", "")):
            parts.append(f"Result: {clean_str(r['result'])}")
        ep_map[r["episode_id"]] = " | ".join(p for p in parts if p)

    at_map = {}
    by_ep: dict[str, list[str]] = {}
    for _, r in at.iterrows():
        aid = r["atomic_event_id"]
        eid = r["episode_id"]
        parts = [clean_str(r.get("canonical_summary", ""))]
        if clean_str(r.get("event_time", "")):
            parts.append(f"Time: {clean_str(r['event_time'])}")
        if clean_str(r.get("participants", "")):
            parts.append(f"Participants: {clean_str(r['participants'])}")
        at_map[aid] = " | ".join(p for p in parts if p)
        by_ep.setdefault(eid, []).append(aid)

    sub = merged[merged["assignment_level_pred"] == "atomic_exact"].copy().reset_index(drop=True)
    out_jsonl = OUT_DIR / "pilot_batch_in.jsonl"
    map_rows = []
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for idx, r in sub.iterrows():
            uid = f"p_{idx + 1:04d}"
            sid = clean_str(r["storyline_id"])
            eid = clean_str(r["episode_id"])
            aid = clean_str(r["atomic_id"])
            sib_ids = [x for x in by_ep.get(eid, []) if x != aid]
            sib_descs = [at_map[x] for x in sib_ids if x in at_map]

            rec = {
                "uid": uid,
                "ts": clean_str(r["created_at"]),
                "has_media": str(r["media_present"]).strip().lower() == "true",
                "text": clean_str(r[text_col]),
                "grp_desc": sl_map.get(sid, ""),
                "parent_desc": ep_map.get(eid, ""),
                "child_desc": at_map.get(aid, ""),
                "siblings": sib_descs,
                "n_siblings": len(sib_descs),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            map_rows.append({
                "uid": uid,
                "sample_id": r["sample_id"],
                "pred_storyline_id": sid,
                "pred_episode_id": eid,
                "pred_atomic_id": aid,
                "gold_label": clean_str(r["assignment_level_gold"]),
                "gold_storyline_id": clean_str(r["storyline_label"]),
                "gold_episode_id": clean_str(r["episode_label"]),
                "gold_atomic_id": clean_str(r["atomic_event_label"]),
                "n_siblings": len(sib_descs),
                "keep_ok": int((clean_str(r["assignment_level_gold"]) == "atomic_exact") and (aid == clean_str(r["atomic_event_label"]))),
                "backoff_ok": int((clean_str(r["assignment_level_gold"]) == "episode_only") and (eid == clean_str(r["episode_label"]))),
            })

    mdf = pd.DataFrame(map_rows)
    mdf.to_csv(OUT_DIR / "pilot_local_id_map.csv", index=False, encoding="utf-8-sig")
    print(f"Pilot total HEM check: orig_exact={int(merged['orig_exact'].sum())}/200 ({merged['orig_exact'].mean():.4f}), base_non_at={base_non_at}")
    print(f"Pilot atomic preds: n={len(sub)} | keep_ok={mdf['keep_ok'].sum()} | backoff_ok={mdf['backoff_ok'].sum()} | single_child={(mdf['n_siblings']==0).sum()}")
    print(f"Pilot All-Backoff HEM: {(base_non_at + mdf['backoff_ok'].sum())/200:.4f} | Oracle HEM: {(base_non_at + mdf['keep_ok'].sum() + mdf['backoff_ok'].sum())/200:.4f}")


if __name__ == "__main__":
    main()
