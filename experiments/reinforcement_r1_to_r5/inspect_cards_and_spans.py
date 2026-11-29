import json
from pathlib import Path
import pandas as pd

# 1. Inspect the 17 unique (parent_desc, child_desc) pairs in X/Twitter Expansion
x_sync = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
id_map = pd.read_csv(x_sync / "local_id_map.csv", keep_default_na=False)
items = {r["uid"]: r for r in (json.loads(l) for l in (x_sync / "batch_in.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

print("=== X/TWITTER EXPANSION 17 ACTIVE ATOMIC CARDS ===")
seen = {}
for _, r in id_map.iterrows():
    aid = r["pred_atomic_id"]
    if aid not in seen:
        it = items[r["uid"]]
        seen[aid] = (r["pred_episode_id"], r["n_siblings"], it["parent_desc"], it["child_desc"])

for aid in sorted(seen):
    ep, ns, pdsc, cdsc = seen[aid]
    sub = id_map[id_map["pred_atomic_id"] == aid]
    print(f"\n[{aid}] ep={ep} n_sib={ns} n_tot={len(sub)} keep_ok={int(sub['keep_ok'].sum())} backoff_ok={int(sub['backoff_ok'].sum())}")
    print(f"  P: {pdsc}")
    print(f"  C: {cdsc}")

# 2. Inspect HN Stories 21 atomic_exact rows with keep_ok flag and parent/child card descriptions
hn_base = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
gold = pd.read_csv(hn_base / "gold_v1.0_frozen" / "hn_stories_gold_320_v1.0.csv", dtype=str, keep_default_na=False)
gen = pd.read_csv(hn_base / "pre_gold_predictions_frozen" / "frozen_generator_predictions_480_canonical.csv", keep_default_na=False)
hn_cands = {r["uid"]: r for r in (json.loads(l) for l in (hn_base / "pre_gold_predictions_frozen" / "hns_child_cands.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
cards_inc = pd.read_csv(hn_base / "event_cards_v1_frozen" / "card_incremental_assertion_hn_v1.0_frozen.csv", dtype=str, keep_default_na=False).set_index("atomic_event_id")

m = gold.merge(gen, on="candidate_id", how="inner")
ae = m[m["assignment_level"] == "atomic_exact"]
print(f"\n=== HN STORIES 21 ATOMIC_EXACT ROWS (keep_ok={(ae['pred_atomic_id']==ae['atomic_event_id']).sum()}/21) ===")
for _, r in ae.iterrows():
    cid = r["candidate_id"]
    aid = r["atomic_event_id"]
    kok = (r["pred_atomic_id"] == aid)
    txt = r["text_clean"]
    sp = r["incremental_evidence_span"]
    inc = cards_inc.loc[aid, "incremental_assertion"] if aid in cards_inc.index else ""
    partial = (sp.strip().lower() != txt.strip().lower())
    print(f"  {cid} | keep_ok={int(kok)} | partial={int(partial)} | aid={aid}")
    print(f"    TEXT: {txt}")
    print(f"    SPAN: {sp}")
    print(f"    INC : {inc[:120]}")
