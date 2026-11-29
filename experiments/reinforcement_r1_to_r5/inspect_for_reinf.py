import glob, json
from pathlib import Path
import pandas as pd

gold = pd.read_csv(
    r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\gold_v1.0_frozen\hn_stories_gold_320_v1.0.csv",
    dtype=str, keep_default_na=False,
)
print("HN Gold cols:", list(gold.columns))
ae = gold[gold["assignment_level"] == "atomic_exact"]
print("HN atomic_exact total =", len(ae))
for _, r in ae.iterrows():
    print(f"  {r['candidate_id']} | {r['atomic_event_id']} | span={r['incremental_evidence_span']!r} | text={r['text_clean']!r}")

cands_path = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\pre_gold_predictions_frozen\hns_child_cands.jsonl")
cands = [json.loads(l) for l in cands_path.read_text(encoding="utf-8").splitlines() if l.strip()]
cp1_ids = set(gold["candidate_id"])
cp1_cands = [c for c in cands if c["uid"] in cp1_ids]
mc = [c for c in cp1_cands if c.get("n_siblings", 0) >= 1]
print(f"HN cands total={len(cands)}, CP1={len(cp1_cands)}, multi-child CP1={len(mc)}, keys={list(cands[0].keys())}")

# Also check how many of the 21 atomic_exact are in cp1_cands
ae_in_cands = [r["candidate_id"] for _, r in ae.iterrows() if r["candidate_id"] in {c["uid"] for c in cp1_cands}]
print(f"HN atomic_exact in cp1_cands: {len(ae_in_cands)} / {len(ae)}")

# Find X/Twitter v3.2 card files and local_id_map
id_map = pd.read_csv(r"d:\工作文件\学术\Event_Linking\exp_s1_sync\local_id_map.csv", keep_default_na=False)
print("X local_id_map cols:", list(id_map.columns), "n=", len(id_map))
print("X unique pred_atomic_id:", sorted(id_map["pred_atomic_id"].unique().tolist()) if "pred_atomic_id" in id_map.columns else "N/A")
for pat in ["*atomic*v3*.csv", "*episodes*v3*.csv", "*bge*", "*cross*enc*", "*bm25*"]:
    hits = glob.glob(r"d:\工作文件\学术\Event_Linking\**\\" + pat, recursive=True)
    if hits:
        print(f"Pattern {pat}:", hits[:8])
