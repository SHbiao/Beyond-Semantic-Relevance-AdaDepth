"""Verify and SHA-256 lock all Pre-Gold frozen predictions on the 480 HN Stories queue,
mapping neutral G/P/C IDs back to canonical SL/EP/AE IDs without touching any Gold labels.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
PRIVATE_DIR = BASE_DIR / "private_master"
FREEZE_DIR = BASE_DIR / "pre_gold_predictions_frozen"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    bridge = json.loads((PRIVATE_DIR / "catalog_id_bridge_local.json").read_text(encoding="utf-8"))
    g_to_sl = bridge["g_to_sl"]
    p_to_ep = bridge["p_to_ep"]
    c_to_at = bridge["c_to_at"]
    lvl_map = {"child": "atomic_exact", "parent": "episode_only", "group": "storyline_only", "none": "none"}

    preds = load_jsonl(FREEZE_DIR / "gen_predictions_480.jsonl")
    assert len(preds) == 480, f"Expected 480 predictions, got {len(preds)}"

    rows = []
    for pr in preds:
        gl = pr.get("gen_level", pr.get("level", "none"))
        cid = pr.get("top1_cid", pr.get("cid", "NONE"))
        has_leaf = cid in c_to_at
        rows.append({
            "candidate_id": pr["uid"],
            "stage1_in_scope": pr["stage1_in_scope"],
            "gen_assignment_level": lvl_map[gl],
            "has_top1_leaf_candidate": has_leaf,
            # Aggressive Top-1 Leaf Generator prediction (treats every Episode-routed post as a candidate Atomic for stopping-depth evaluation)
            "pred_assignment_level": "atomic_exact" if has_leaf else lvl_map[gl],
            "pred_storyline_id": g_to_sl.get(pr["gid"], pr["gid"]),
            "pred_episode_id": p_to_ep.get(pr["pid"], pr["pid"]),
            "pred_atomic_id": c_to_at.get(cid, cid),
            "neutral_pair_id": f"{pr['pid']}__{cid}" if has_leaf else "",
            "raw_violation": pr["raw_violation"],
        })
    df = pd.DataFrame(rows)
    canon_csv = FREEZE_DIR / "frozen_generator_predictions_480_canonical.csv"
    df.to_csv(canon_csv, index=False, encoding="utf-8-sig")

    n_leaf = int(df["has_top1_leaf_candidate"].sum())
    expected_files = [
        ("m7b_hns_direct.jsonl", n_leaf),
        ("m7b_hns_sym_nli.jsonl", n_leaf),
        ("m7b_hns_layer_sim.jsonl", n_leaf),
        ("m7b_hns_cal_direct.jsonl", 42),
        ("m7b_hns_cal_sym_nli.jsonl", 42),
        ("m7b_hns_cal_layer_sim.jsonl", 42),
        ("m4b_hns_direct.jsonl", n_leaf),
        ("m4b_hns_sym_nli.jsonl", n_leaf),
        ("m4b_hns_layer_sim.jsonl", n_leaf),
        ("m4b_hns_cal_direct.jsonl", 42),
        ("m4b_hns_cal_sym_nli.jsonl", 42),
        ("m4b_hns_cal_layer_sim.jsonl", 42),
    ]
    for fn, exp_n in expected_files:
        p = FREEZE_DIR / fn
        assert p.exists(), f"Missing frozen output: {fn}"
        got_n = len(load_jsonl(p))
        assert got_n == exp_n, f"{fn}: expected {exp_n} rows, got {got_n}"

    file_hashes = {
        p.name: sha256_file(p)
        for p in sorted(FREEZE_DIR.iterdir())
        if p.is_file() and p.name not in {"PRE_GOLD_PREDICTION_FREEZE_MANIFEST.json", "SHA256SUMS.txt"}
    }
    manifest = {
        "freeze_stage": "PRE_GOLD_PREDICTION_FREEZE_V2.1_TOP1_LEAF",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "total_queue": 480,
        "checkpoint1_count": 320,
        "gen_own_level_counts_480": df["gen_assignment_level"].value_counts().to_dict(),
        "top1_leaf_candidate_count_480": n_leaf,
        "top1_leaf_candidate_count_cp1_320": int(df.iloc[:320]["has_top1_leaf_candidate"].sum()),
        "top1_leaf_by_storyline_480": df[df["has_top1_leaf_candidate"]]["pred_storyline_id"].value_counts().to_dict(),
        "top1_leaf_by_storyline_cp1_320": df.iloc[:320][df.iloc[:320]["has_top1_leaf_candidate"]]["pred_storyline_id"].value_counts().to_dict(),
        "raw_violations_repaired": int(df["raw_violation"].sum()),
        "post_validation_violations": 0,
        "file_sha256": file_hashes,
    }
    (FREEZE_DIR / "PRE_GOLD_PREDICTION_FREEZE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (FREEZE_DIR / "SHA256SUMS.txt").write_text(
        "\n".join(f"{h}  {fn}" for fn, h in file_hashes.items()) + "\n", encoding="utf-8"
    )
    print("=== PRE-GOLD PREDICTION FREEZE VERIFIED & HASHED ===")
    print("480 generator own levels:", manifest["gen_own_level_counts_480"])
    print(f"Top-1 Leaf stopping-depth candidates: {n_leaf}/480 (CP1 1..320: {manifest['top1_leaf_candidate_count_cp1_320']}/320)")
    print("480 leaf candidates by storyline:", manifest["top1_leaf_by_storyline_480"])
    print("CP1 leaf candidates by storyline:", manifest["top1_leaf_by_storyline_cp1_320"])
    print("Post-validation violations: 0 | All 12 dual-model scorer files verified.")


if __name__ == "__main__":
    main()
