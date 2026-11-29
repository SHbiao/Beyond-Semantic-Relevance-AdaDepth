"""Build neutral Event Card catalog (G/P/C IDs) for remote candidate generation,
keeping the mapping to canonical SL/EP/AE IDs strictly local.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = BASE_DIR / "event_cards_v1_frozen"
PRIVATE_DIR = BASE_DIR / "private_master"
FREEZE_OUT = BASE_DIR / "pre_gold_predictions_frozen"
FREEZE_OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    sl_df = pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)
    ep_df = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False)
    at_df = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False)
    sheet_df = pd.read_csv(CARDS_DIR / "card_incremental_assertion_hn_v1.0_frozen.csv", keep_default_na=False)

    # Neutral deterministic IDs
    sl_to_g = {sid: f"G{i + 1}" for i, sid in enumerate(sl_df["storyline_id"])}
    ep_to_p = {eid: f"P{i + 1}" for i, eid in enumerate(ep_df["episode_id"])}
    at_to_c = {aid: f"C{i + 1}" for i, aid in enumerate(at_df["atomic_event_id"])}

    groups = []
    for _, r in sl_df.iterrows():
        groups.append({
            "gid": sl_to_g[r["storyline_id"]],
            "title": r["storyline_title"],
            "time_span": r["time_span"],
            "scope": r["boundary_note"],
        })

    parents = []
    for _, r in ep_df.iterrows():
        parents.append({
            "pid": ep_to_p[r["episode_id"]],
            "gid": sl_to_g[r["storyline_id"]],
            "title": r["episode_title"],
            "date": r["canonical_event_date"],
            "scope": r["boundary_note"],
        })

    children = []
    for _, r in at_df.iterrows():
        children.append({
            "cid": at_to_c[r["atomic_event_id"]],
            "pid": ep_to_p[r["episode_id"]],
            "gid": sl_to_g[r["storyline_id"]],
            "date": r["canonical_event_date"],
            "summary": r["canonical_summary"],
        })

    neutral_catalog = {"groups": groups, "parents": parents, "children": children}
    cat_path = PRIVATE_DIR / "catalog_neutral_v1.0.json"
    cat_path.write_text(json.dumps(neutral_catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    id_bridge = {
        "sl_to_g": sl_to_g,
        "g_to_sl": {v: k for k, v in sl_to_g.items()},
        "ep_to_p": ep_to_p,
        "p_to_ep": {v: k for k, v in ep_to_p.items()},
        "at_to_c": at_to_c,
        "c_to_at": {v: k for k, v in at_to_c.items()},
        "catalog_sha256": hashlib.sha256(cat_path.read_bytes()).hexdigest(),
    }
    (PRIVATE_DIR / "catalog_id_bridge_local.json").write_text(
        json.dumps(id_bridge, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Neutral catalog saved: {len(groups)} groups, {len(parents)} parents, {len(children)} children")
    print(f"Catalog SHA-256: {id_bridge['catalog_sha256']}")


if __name__ == "__main__":
    main()
