"""Merge Dual Consensus + Completed 30-Item Adjudication + Single-Reviewed items into official
Frozen HN Stories Gold v1.0 (with full record-level provenance), validate zero errors,
and run Protocol v2.1 blind evaluation on both Full Gold (320) and Audited Dual Subset (160).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = BASE_DIR / "event_cards_v1_frozen"
PKG_DIR = BASE_DIR / "annotation_packages_v2.2_stories"
ADJ_DIR = BASE_DIR / "adjudication_v2.2"
GOLD_DIR = BASE_DIR / "gold_v1.0_frozen"
GOLD_DIR.mkdir(parents=True, exist_ok=True)


def clean(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adj-file", type=Path, default=ADJ_DIR / "adjudication_30_disagreements.xlsx")
    ap.add_argument("--include-reserve", type=Path, default=None, help="Optional completed Reserve 321..480 xlsx/csv")
    args = ap.parse_args()

    a = pd.read_excel(PKG_DIR / "annotator_A/annotator_A_stories_cp1_320.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    b = pd.read_excel(PKG_DIR / "annotator_B/annotator_B_stories_dual_160_completed.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    if args.adj_file.suffix.lower() == ".xlsx":
        adj = pd.read_excel(args.adj_file, sheet_name="Adjudication_Sheet", dtype=str, keep_default_na=False)
    else:
        adj = pd.read_csv(args.adj_file, dtype=str, keep_default_na=False)

    # Ensure all 30 adjudicated rows are filled
    unfilled = adj[adj["final_assignment_level"].str.strip() == ""]
    assert len(unfilled) == 0, f"{len(unfilled)} adjudication rows are still unfilled!"

    adj_by_id = adj.set_index("candidate_id").to_dict(orient="index")
    b_ids = set(b["candidate_id"].tolist())

    # Validate legal hierarchy paths
    sl_valid = set(pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)["storyline_id"])
    ep_to_sl = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False).set_index("episode_id")["storyline_id"].to_dict()
    at_to_ep = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False).set_index("atomic_event_id")["episode_id"].to_dict()

    gold_rows = []
    for _, r in a.iterrows():
        cid = clean(r["candidate_id"])
        if cid in adj_by_id:
            ar = adj_by_id[cid]
            row = {
                "candidate_id": cid,
                "created_at": clean(r["created_at"]),
                "text_clean": clean(r["text_clean"]),
                "eligibility": clean(ar["final_eligibility"]).lower() or "include",
                "assignment_level": clean(ar["final_assignment_level"]).lower(),
                "storyline_id": clean(ar["final_storyline_id"]),
                "episode_id": clean(ar["final_episode_id"]),
                "atomic_event_id": clean(ar["final_atomic_event_id"]),
                "supports_incremental_assertion": clean(ar["final_supports_incremental_assertion"]).lower(),
                "incremental_evidence_span": clean(ar["final_incremental_evidence_span"]),
                "parent_framing_cue": clean(ar["final_parent_framing_cue"]),
                "annotation_provenance": "expert_adjudicated",
                "is_audited_dual_160": True,
                "adjudication_source": clean(ar["adjudication_source"]),
                "adjudication_rationale": clean(ar["adjudication_rationale"]),
            }
        else:
            prov = "dual_consensus" if cid in b_ids else "single_reviewed"
            row = {
                "candidate_id": cid,
                "created_at": clean(r["created_at"]),
                "text_clean": clean(r["text_clean"]),
                "eligibility": clean(r["eligibility"]).lower() or "include",
                "assignment_level": clean(r["assignment_level"]).lower(),
                "storyline_id": clean(r["storyline_id"]),
                "episode_id": clean(r["episode_id"]),
                "atomic_event_id": clean(r["atomic_event_id"]),
                "supports_incremental_assertion": clean(r["supports_incremental_assertion"]).lower(),
                "incremental_evidence_span": clean(r["incremental_evidence_span"]),
                "parent_framing_cue": clean(r["parent_framing_cue"]),
                "annotation_provenance": prov,
                "is_audited_dual_160": cid in b_ids,
                "adjudication_source": "consensus" if cid in b_ids else "single_A",
                "adjudication_rationale": "",
            }
        gold_rows.append(row)

    if args.include_reserve is not None:
        res = pd.read_excel(args.include_reserve, sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False) if args.include_reserve.suffix.lower() == ".xlsx" else pd.read_csv(args.include_reserve, dtype=str, keep_default_na=False)
        for _, r in res.iterrows():
            if not clean(r["assignment_level"]):
                continue
            gold_rows.append({
                "candidate_id": clean(r["candidate_id"]),
                "created_at": clean(r["created_at"]),
                "text_clean": clean(r["text_clean"]),
                "eligibility": clean(r["eligibility"]).lower() or "include",
                "assignment_level": clean(r["assignment_level"]).lower(),
                "storyline_id": clean(r["storyline_id"]),
                "episode_id": clean(r["episode_id"]),
                "atomic_event_id": clean(r["atomic_event_id"]),
                "supports_incremental_assertion": clean(r["supports_incremental_assertion"]).lower(),
                "incremental_evidence_span": clean(r["incremental_evidence_span"]),
                "parent_framing_cue": clean(r["parent_framing_cue"]),
                "annotation_provenance": "single_reviewed_reserve",
                "is_audited_dual_160": False,
                "adjudication_source": "single_A_reserve",
                "adjudication_rationale": "",
            })

    gdf = pd.DataFrame(gold_rows)

    # Structural check
    errs = []
    for _, r in gdf.iterrows():
        if r["eligibility"] != "include":
            continue
        lvl, sid, eid, aid = r["assignment_level"], r["storyline_id"], r["episode_id"], r["atomic_event_id"]
        if lvl == "none" and (sid, eid, aid) != ("NONE", "NONE", "NONE"):
            errs.append((r["candidate_id"], "invalid none"))
        elif lvl == "storyline_only" and (sid not in sl_valid or eid not in {"N/A", ""} or aid not in {"N/A", ""}):
            errs.append((r["candidate_id"], "invalid storyline_only"))
        elif lvl == "episode_only" and (ep_to_sl.get(eid) != sid or aid not in {"N/A", ""}):
            errs.append((r["candidate_id"], "invalid episode_only"))
        elif lvl == "atomic_exact":
            if at_to_ep.get(aid) != eid or ep_to_sl.get(eid) != sid:
                errs.append((r["candidate_id"], "invalid atomic_exact path"))
            if not r["incremental_evidence_span"] or r["incremental_evidence_span"].lower() not in r["text_clean"].lower():
                errs.append((r["candidate_id"], "missing/non-substring span"))
    assert len(errs) == 0, f"Validation failed on {len(errs)} rows: {errs[:10]}"

    full_csv = GOLD_DIR / f"hn_stories_gold_{len(gdf)}_v1.0.csv"
    dual_csv = GOLD_DIR / "hn_stories_gold_audited_dual_160_v1.0.csv"
    gdf.to_csv(full_csv, index=False, encoding="utf-8-sig")
    gdf[gdf["is_audited_dual_160"]].to_csv(dual_csv, index=False, encoding="utf-8-sig")

    manifest = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "total_records": len(gdf),
        "provenance_counts": gdf["annotation_provenance"].value_counts().to_dict(),
        "assignment_level_counts": gdf["assignment_level"].value_counts().to_dict(),
        "validation_errors": 0,
        "full_gold_sha256": hashlib.sha256(full_csv.read_bytes()).hexdigest(),
        "dual_160_sha256": hashlib.sha256(dual_csv.read_bytes()).hexdigest(),
    }
    (GOLD_DIR / "GOLD_V1.0_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FROZEN GOLD SAVED: {full_csv} (0 validation errors)")
    print("Provenance:", manifest["provenance_counts"])
    print("Levels:", manifest["assignment_level_counts"])

    print("\n================ FULL ADJUDICATED GOLD EVALUATION ================")
    subprocess.run([sys.executable, str(BASE_DIR / "evaluate_hns_blind_v2.1.py"), "--gold", str(full_csv)], check=True)
    print("\n================ AUDITED DUAL-160 SENSITIVITY EVALUATION ================")
    subprocess.run([sys.executable, str(BASE_DIR / "evaluate_hns_blind_v2.1.py"), "--gold", str(dual_csv)], check=True)


if __name__ == "__main__":
    main()
