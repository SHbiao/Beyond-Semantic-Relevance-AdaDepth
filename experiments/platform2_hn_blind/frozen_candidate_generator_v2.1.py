"""Neutral, deterministic, resumable 1-stage Full-Card + Top-1 Leaf Candidate Generator (v2.1)
Outputs:
  - gen_predictions_480.jsonl: full hierarchical prediction (gen_level, gid, pid, top1_cid)
  - hns_child_cands.jsonl: ALL items routed to an in-scope Parent P paired with their Top-1 Child C under P
  - hns_null_cal.jsonl: 3 content-free null prompts x all 14 catalog (P, C) pairs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NULL_TEXTS = [
    ("empty", ""),
    ("na", "N/A"),
    ("placeholder", "[No content]"),
]

FULL_CARD_SYS = (
    "You are an event-linking candidate generator mapping a short headline/post to a frozen three-level catalog "
    "(Group G -> Parent Category P -> Specific Sub-item C), or NONE if out of scope.\n"
    "Rules:\n"
    "1. If the post is about one of the registered Groups, assign gid and (whenever applicable) the best matching Parent P.\n"
    "2. Whenever a valid Parent P is assigned, ALWAYS also provide top1_cid: the single closest Specific Sub-item C under that Parent P.\n"
    "3. Also provide gen_level ('child' if top1_cid is the central claim, 'parent' if broader under P, 'group' if only G, 'none' if unrelated).\n"
    "4. Assign gen_level='none' ONLY when clearly unrelated to all registered Groups (different product, different year/event, or off-topic).\n"
    "5. Identifiers MUST obey exact parent-child membership from the catalog.\n"
    'Return ONLY one JSON object: {"gen_level": "child|parent|group|none", "gid": "G..|NONE", "pid": "P..|N/A|NONE", "top1_cid": "C..|N/A|NONE"}'
)


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(p: Path, row: dict[str, Any]) -> None:
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def parse_json_loose(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text.strip(), flags=re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def format_full_catalog(cat: dict[str, Any]) -> str:
    lines = []
    for g in cat["groups"]:
        lines.append(f"[{g['gid']}] {g['title']} ({g['time_span']}) — {g['scope']}")
        for p in cat["parents"]:
            if p["gid"] == g["gid"]:
                lines.append(f"  - [{p['pid']}] {p['title']} ({p['date']}): {p['scope']}")
                for c in cat["children"]:
                    if c["pid"] == p["pid"]:
                        lines.append(f"      * [{c['cid']}] ({c['date']}): {c['summary']}")
    return "\n".join(lines)


def validate_tuple(obj: dict[str, Any], cat: dict[str, Any]) -> tuple[dict[str, str], int]:
    valid_g = {g["gid"] for g in cat["groups"]}
    p_to_g = {p["pid"]: p["gid"] for p in cat["parents"]}
    c_to_p = {c["cid"]: c["pid"] for c in cat["children"]}
    p_to_children: dict[str, list[str]] = {}
    for c in cat["children"]:
        p_to_children.setdefault(c["pid"], []).append(c["cid"])

    lvl = str(obj.get("gen_level", obj.get("level", ""))).strip().lower()
    gid = str(obj.get("gid", "")).strip().upper()
    pid = str(obj.get("pid", "")).strip().upper()
    cid = str(obj.get("top1_cid", obj.get("cid", ""))).strip().upper()
    raw_viol = 0

    if lvl == "none":
        return {"gen_level": "none", "gid": "NONE", "pid": "NONE", "top1_cid": "NONE"}, 0

    # Resolve valid (pid, top1_cid)
    if cid in c_to_p:
        true_p = c_to_p[cid]
        true_g = p_to_g[true_p]
        if pid != true_p or gid != true_g:
            raw_viol = 1
        out_lvl = lvl if lvl in {"child", "parent"} else "child"
        return {"gen_level": out_lvl, "gid": true_g, "pid": true_p, "top1_cid": cid}, raw_viol

    if pid in p_to_g:
        true_g = p_to_g[pid]
        if gid != true_g:
            raw_viol = 1
        # Deterministic fallback to first child under pid so every Episode-routed item has a legal (P, C) candidate
        fallback_c = p_to_children[pid][0] if pid in p_to_children else "N/A"
        if cid not in {"N/A", "", "NONE"}:
            raw_viol = 1
        out_lvl = "parent" if lvl in {"child", "parent"} else "parent"
        return {"gen_level": out_lvl, "gid": true_g, "pid": pid, "top1_cid": fallback_c}, raw_viol

    if gid in valid_g:
        return {"gen_level": "group", "gid": gid, "pid": "N/A", "top1_cid": "N/A"}, raw_viol

    return {"gen_level": "none", "gid": "NONE", "pid": "NONE", "top1_cid": "NONE"}, 1


@torch.inference_mode()
def generate_one(model, tokenizer, sys_msg: str, user_msg: str, max_new_tokens: int = 80) -> str:
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--input-file", type=str, required=True)
    ap.add_argument("--catalog-file", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    in_path = args.work_dir / "in" / args.input_file
    cat_path = args.work_dir / "in" / args.catalog_file
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_jsonl(in_path)
    if args.limit > 0:
        items = items[: args.limit]
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    full_txt = format_full_catalog(cat)

    pred_path = out_dir / "gen_predictions_480.jsonl"
    done_ids = {r["uid"] for r in load_jsonl(pred_path)}
    t0 = time.time()

    print(f"[{time.strftime('%H:%M:%S')}] GEN-TOP1LEAF START n={len(items)} already={len(done_ids)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=False
    )
    model.eval()

    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator_type": "one_stage_full_card_top1_leaf_bfloat16",
        "model_dir_name": args.model_dir.name,
        "model_config_sha256": sha256_file(args.model_dir / "config.json"),
        "tokenizer_config_sha256": sha256_file(args.model_dir / "tokenizer_config.json"),
        "catalog_sha256": sha256_file(cat_path),
        "full_card_sys_sha256": sha256_str(FULL_CARD_SYS),
        "full_catalog_sha256": sha256_str(full_txt),
        "decoding": {"dtype": "bfloat16", "do_sample": False, "max_new_tokens": 80},
    }
    (out_dir / "gen_freeze_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    done_n = len(done_ids)
    for item in items:
        if item["uid"] in done_ids:
            continue
        u = f"Timestamp: {item['ts']}\nHeadline: {item['text']}\n\nCatalog:\n{full_txt}\n\nJSON:"
        raw = generate_one(model, tokenizer, FULL_CARD_SYS, u, max_new_tokens=80)
        obj = parse_json_loose(raw)
        valid_rec, raw_viol = validate_tuple(obj, cat)
        rec = {
            "uid": item["uid"],
            "stage1_in_scope": valid_rec["gen_level"] != "none",
            **valid_rec,
            "raw_violation": raw_viol,
            "raw_output": raw,
        }
        append_jsonl(pred_path, rec)
        done_n += 1
        if done_n % 30 == 0 or done_n == len(items):
            rate = (done_n - len(done_ids)) / max(time.time() - t0, 1e-3)
            print(f"[{time.strftime('%H:%M:%S')}] gen {done_n}/{len(items)} ({rate:.2f} it/s)", flush=True)

    # Extract ALL Episode-routed items with a valid (pid, top1_cid) as the fixed stopping-depth candidate set C_leaf
    preds = load_jsonl(pred_path)
    items_by_id = {it["uid"]: it for it in items}
    g_map = {g["gid"]: f"{g['title']} ({g['time_span']}) | {g['scope']}" for g in cat["groups"]}
    p_map = {p["pid"]: f"{p['title']} | Date: {p['date']} | Scope: {p['scope']}" for p in cat["parents"]}
    c_map = {c["cid"]: f"{c['summary']} | Date: {c['date']}" for c in cat["children"]}
    sib_by_p: dict[str, list[str]] = {}
    for c in cat["children"]:
        sib_by_p.setdefault(c["pid"], []).append(c["cid"])

    cand_rows = []
    for pr in preds:
        if pr["top1_cid"] not in c_map or pr["uid"] not in items_by_id:
            continue
        it = items_by_id[pr["uid"]]
        sibs = [c_map[x] for x in sib_by_p.get(pr["pid"], []) if x != pr["top1_cid"]]
        cand_rows.append({
            "uid": pr["uid"],
            "pair_id": f"{pr['pid']}__{pr['top1_cid']}",
            "gen_level": pr["gen_level"],
            "ts": it["ts"],
            "has_media": it["has_media"],
            "text": it["text"],
            "grp_desc": g_map[pr["gid"]],
            "parent_desc": p_map[pr["pid"]],
            "child_desc": c_map[pr["top1_cid"]],
            "siblings": sibs,
            "n_siblings": len(sibs),
        })

    cand_in = args.work_dir / "in" / "hns_child_cands.jsonl"
    with cand_in.open("w", encoding="utf-8", newline="\n") as f:
        for r in cand_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    null_rows = []
    for c in cat["children"]:
        pid, cid, gid = c["pid"], c["cid"], c["gid"]
        sibs = [c_map[x] for x in sib_by_p.get(pid, []) if x != cid]
        for ntag, ntxt in NULL_TEXTS:
            null_rows.append({
                "uid": f"{pid}__{cid}__{ntag}",
                "pair_id": f"{pid}__{cid}",
                "null_tag": ntag,
                "ts": "",
                "has_media": False,
                "text": ntxt,
                "grp_desc": g_map[gid],
                "parent_desc": p_map[pid],
                "child_desc": c_map[cid],
                "siblings": sibs,
                "n_siblings": len(sibs),
            })
    null_in = args.work_dir / "in" / "hns_null_cal.jsonl"
    with null_in.open("w", encoding="utf-8", newline="\n") as f:
        for r in null_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lvl_counts: dict[str, int] = {}
    for pr in preds:
        lvl_counts[pr["gen_level"]] = lvl_counts.get(pr["gen_level"], 0) + 1
    print(f"[{time.strftime('%H:%M:%S')}] GEN DONE in {(time.time()-t0)/60:.2f} min | gen_levels={lvl_counts} | leaf_cands={len(cand_rows)} | null_rows={len(null_rows)}", flush=True)


if __name__ == "__main__":
    main()
