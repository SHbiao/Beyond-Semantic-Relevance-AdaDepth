"""Build strictly sanitized inputs for:
  1. Per-card-pair content-free (null-text) contextual calibration (Expansion + Pilot)
  2. Controlled causal sibling ablation (real vs hidden vs length-matched unrelated) on multi-child items
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SYNC_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
NULL_TEXTS = [
    ("empty", ""),
    ("na", "N/A"),
    ("placeholder", "[No content]"),
]


def load_jsonl(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    exp_items = load_jsonl(SYNC_DIR / "batch_in.jsonl")
    pil_items = load_jsonl(SYNC_DIR / "pilot_batch_in.jsonl")

    # 1. Build unique card-pair null calibration batch
    cal_rows = []
    pair_map = []
    for split, items in [("exp", exp_items), ("pil", pil_items)]:
        seen: dict[tuple[str, str, str], str] = {}
        for it in items:
            key = (it["grp_desc"], it["parent_desc"], it["child_desc"])
            if key not in seen:
                pid = f"{split}_cp_{len(seen) + 1:03d}"
                seen[key] = pid
                for null_tag, null_txt in NULL_TEXTS:
                    cal_rows.append({
                        "uid": f"{pid}__{null_tag}",
                        "pair_id": pid,
                        "split": split,
                        "null_tag": null_tag,
                        "ts": "",
                        "has_media": False,
                        "text": null_txt,
                        "grp_desc": it["grp_desc"],
                        "parent_desc": it["parent_desc"],
                        "child_desc": it["child_desc"],
                        "siblings": it["siblings"],
                        "n_siblings": it["n_siblings"],
                    })
            pair_map.append({"split": split, "uid": it["uid"], "pair_id": seen[key]})

    with (SYNC_DIR / "cal_null_in.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (SYNC_DIR / "local_pair_map.json").open("w", encoding="utf-8") as f:
        json.dump(pair_map, f, ensure_ascii=False, indent=2)

    # 2. Build causal sibling ablation batch (real vs hidden vs length-matched unrelated)
    # Pool of all unique atomic cards grouped by grp_desc for unrelated sampling
    cards_by_grp: dict[str, list[str]] = {}
    for it in exp_items + pil_items:
        g = it["grp_desc"]
        cards_by_grp.setdefault(g, [])
        for c in [it["child_desc"]] + list(it["siblings"]):
            if c and c not in cards_by_grp[g]:
                cards_by_grp[g].append(c)

    sib_rows = []
    for split, items in [("exp", exp_items), ("pil", pil_items)]:
        for it in items:
            if it["n_siblings"] < 1:
                continue
            other_cards = [c for g, cs in cards_by_grp.items() if g != it["grp_desc"] for c in cs]
            # Pick length-matched unrelated cards for each real sibling (deterministic greedy)
            used = set()
            unrel = []
            for real_s in it["siblings"]:
                cands = [c for c in other_cards if c not in used]
                best = min(cands, key=lambda c: (abs(len(c) - len(real_s)), c))
                used.add(best)
                unrel.append(best)

            for cond, sibs in [("real", it["siblings"]), ("hidden", []), ("unrelated", unrel)]:
                sib_rows.append({
                    "uid": f"{it['uid']}__{cond}",
                    "orig_uid": it["uid"],
                    "split": split,
                    "cond": cond,
                    "ts": it["ts"],
                    "has_media": it["has_media"],
                    "text": it["text"],
                    "grp_desc": it["grp_desc"],
                    "parent_desc": it["parent_desc"],
                    "child_desc": it["child_desc"],
                    "siblings": sibs,
                    "n_siblings": len(sibs),
                })

    with (SYNC_DIR / "sib_ablation_in.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in sib_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"cal_null_in.jsonl: {len(cal_rows)} rows ({len(cal_rows)//3} unique card pairs across exp+pil)")
    print(f"sib_ablation_in.jsonl: {len(sib_rows)} rows ({len(sib_rows)//3} multi-child items x 3 conditions)")


if __name__ == "__main__":
    main()
