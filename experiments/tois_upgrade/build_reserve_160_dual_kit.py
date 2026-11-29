"""Build ready-to-annotate Reserve-160 Stage-2 Blind Dual-Review Package (HNS_0321..HNS_0480):
  - annotator_A/annotator_A_stories_reserve_160.xlsx (copied cleanly from locked reserve package, 160 items: 40/40/40/40)
  - annotator_B/annotator_B_stories_reserve_dual_80.xlsx (stratified 20/20/20/20 overlap subset, length-balanced, seed=20261129)
  - shared/ Event Cards + Incremental Assertions + Quick Guide
  - reserve_160_kit_manifest.json with SHA-256 hashes (strictly model-blind!)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
from build_hn_stories_packages import stratified_sample, write_annotation_xlsx

HN_BASE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = HN_BASE / "event_cards_v1_frozen"
PKG_SRC = HN_BASE / "annotation_packages_v2.2_stories"
KIT_DIR = HN_BASE / "reserve_160_blind_kit"
ANN_A = KIT_DIR / "annotator_A"
ANN_B = KIT_DIR / "annotator_B"
SHARED = KIT_DIR / "shared"

for d in [ANN_A, ANN_B, SHARED]:
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    master = pd.read_csv(HN_BASE / "private_master" / "hns_locked_queue_480_master.csv", dtype=str, keep_default_na=False)
    master["char_len"] = master["char_len"].astype(int)
    res_df = master[master["queue_segment"] == "reserve_321_480"].copy().reset_index(drop=True)
    assert len(res_df) == 160, f"Expected 160 reserve items, got {len(res_df)}"

    # Stratified Dual-80 overlap (20 per pool x 4 pools, length-stratified, fixed seed 20261129)
    rng = np.random.default_rng(20261129)
    dual_parts = []
    for p_name in ["SL25_DEEPSEEK_R1", "SL25_TIKTOK_US_BAN", "SL24_STARLINER_CFT", "HARD_POOL"]:
        sub = res_df[res_df["primary_pool"] == p_name]
        assert len(sub) == 40
        dual_parts.append(stratified_sample(sub, 20, rng))
    dual_df = pd.concat(dual_parts, ignore_index=True)
    dual_df = dual_df.sort_values("candidate_id").reset_index(drop=True)
    assert len(dual_df) == 80

    # Prepare clean model-blind columns matching CP1 exactly
    ann_cols = [
        "candidate_id", "created_at", "text_clean",
        "eligibility", "exclusion_reason", "assignment_level",
        "storyline_id", "episode_id", "atomic_event_id",
        "supports_incremental_assertion", "incremental_evidence_span",
        "parent_framing_cue", "annotator_confidence", "annotator_id", "notes",
    ]
    def to_blank_sheet(df_in: pd.DataFrame, tag: str) -> pd.DataFrame:
        out = df_in[["candidate_id", "created_at", "text_clean"]].copy()
        for c in ann_cols[3:]:
            out[c] = tag if c == "annotator_id" else ""
        return out

    sl_ids = pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv")["storyline_id"].tolist()
    ep_ids = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv")["episode_id"].tolist()
    at_ids = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv")["atomic_event_id"].tolist()

    df_a = to_blank_sheet(res_df, "Annotator_A")
    df_b = to_blank_sheet(dual_df, "Annotator_B")

    p_a_xlsx = ANN_A / "annotator_A_stories_reserve_160.xlsx"
    p_a_csv = ANN_A / "annotator_A_stories_reserve_160.csv"
    p_b_xlsx = ANN_B / "annotator_B_stories_reserve_dual_80.xlsx"
    p_b_csv = ANN_B / "annotator_B_stories_reserve_dual_80.csv"

    write_annotation_xlsx(df_a, p_a_xlsx, sl_ids, ep_ids, at_ids, "Annotator_A")
    df_a.to_csv(p_a_csv, index=False, encoding="utf-8-sig")
    write_annotation_xlsx(df_b, p_b_xlsx, sl_ids, ep_ids, at_ids, "Annotator_B")
    df_b.to_csv(p_b_csv, index=False, encoding="utf-8-sig")

    for fn in ["Event_Cards_and_Incremental_Assertions_v1.0.csv",
               "Event_Cards_and_Incremental_Assertions_v1.0.xlsx",
               "标注员快速指南_v2.1.md"]:
        shutil.copy2(PKG_SRC / "shared" / fn, SHARED / fn)

    # Save private dual-80 ID list (outside annotator folders)
    dual_ids_path = KIT_DIR / "reserve_dual_80_ids.json"
    dual_ids_path.write_text(json.dumps({
        "seed": 20261129,
        "total_reserve": 160,
        "dual_overlap_count": 80,
        "dual_pool_counts": dual_df["primary_pool"].value_counts().to_dict(),
        "dual_candidate_ids": dual_df["candidate_id"].tolist(),
    }, indent=2), encoding="utf-8")

    man = {
        "purpose": "TOIS Stage-2 Independent Blind Validation (Reserve-160: HNS_0321..HNS_0480)",
        "total_items": 160,
        "dual_overlap_items": 80,
        "files": {
            "annotator_A/annotator_A_stories_reserve_160.xlsx": sha256_file(p_a_xlsx),
            "annotator_B/annotator_B_stories_reserve_dual_80.xlsx": sha256_file(p_b_xlsx),
            "reserve_dual_80_ids.json": sha256_file(dual_ids_path),
        },
    }
    (KIT_DIR / "RESERVE_160_KIT_MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"Built Reserve-160 Dual-Review Blind Kit in {KIT_DIR}")
    print("  Annotator A: 160 items (40/40/40/40)")
    print("  Annotator B: 80 dual-overlap items (20/20/20/20)")


if __name__ == "__main__":
    main()
