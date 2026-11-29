"""Neutral, resumable 3-task evaluation worker for GPU workstation.
Tasks:
  1. t1_direct: Direct baseline prompt + exact log-odds (child vs parent)
  2. t2_evid_cmp: Two-step dual-channel evidence decomposition + evidence-conditioned log-odds
  3. t3_sim_margin: Hidden-state embedding similarity margins (text vs parent/child/siblings + parent-child overlap)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_status(path: Path, status: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def gpu_mem_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    return 0.0


def parse_json_loose(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {"parse_ok": False, "raw": text}
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            obj["parse_ok"] = True
            return obj
    except Exception:
        pass
    return {"parse_ok": False, "raw": text}


def build_direct_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    sib_block = "\n".join(f"- {s}" for s in item["siblings"]) if item["siblings"] else "None (single specific sub-item under this parent)."
    sys_msg = (
        "You evaluate the specificity level of a short text relative to a two-level catalog entry "
        "(a broader Parent Category and a narrower Specific Sub-item).\n"
        "Label B (Specific Sub-item) ONLY if the Specific Sub-item itself is the central main proposition "
        "of the text and is clearly warranted by explicit evidence.\n"
        "Label A (Parent Category only) if the text expresses a broader reaction, general impact, "
        "multi-aspect commentary, or uses the sub-item only as background context.\n"
        "Answer with a single capital letter: A or B."
    )
    user_msg = (
        f"Text timestamp: {item['ts']} | Has media: {item['has_media']}\n"
        f"Text:\n{item['text']}\n\n"
        f"Context Group: {item['grp_desc']}\n"
        f"Parent Category (Option A): {item['parent_desc']}\n"
        f"Specific Sub-item (Option B): {item['child_desc']}\n"
        f"Other Sibling Sub-items under Parent:\n{sib_block}\n\n"
        "Choose the deepest supported level as a single letter (A = Parent Category only, B = Specific Sub-item):"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_evid_extract_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    sib_block = "\n".join(f"- {s}" for s in item["siblings"]) if item["siblings"] else "NONE"
    sys_msg = (
        "You perform strict evidence auditing to decide whether a short text's MAIN proposition warrants "
        "stopping at a broader Parent Category (A) or descending to a narrower Specific Sub-item (B).\n"
        "Do NOT assume keyword overlap justifies Option B. A text that mentions a sub-item detail merely as "
        "background, broad impact summary, general commentary, or unspecific reaction belongs to Option A.\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "parent_scope_evidence": "short quote/paraphrase supporting broader parent-level framing, or NONE",\n'
        '  "child_specific_evidence": "short quote/paraphrase explicitly asserting the exact specific sub-item boundary/fact, or NONE",\n'
        '  "counterfactual_collapse": "yes or no (if the specific sub-item detail were abstracted away to the parent level, would the text\'s central claim collapse?)",\n'
        '  "sibling_exclusion_evidence": "if sibling sub-items exist, text distinguishing target sub-item from siblings; otherwise SINGLE_CHILD",\n'
        '  "verdict": "A or B"\n'
        "}"
    )
    user_msg = (
        f"Timestamp: {item['ts']} | Has media: {item['has_media']}\n"
        f"Text:\n{item['text']}\n\n"
        f"Parent Category (A): {item['parent_desc']}\n"
        f"Specific Sub-item (B): {item['child_desc']}\n"
        f"Sibling Sub-items: {sib_block}\n\n"
        "Output JSON only:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_evid_judge_messages(item: dict[str, Any], audit: dict[str, Any]) -> list[dict[str, str]]:
    sys_msg = (
        "Given a text, a Parent Category (A), a Specific Sub-item (B), and a structured evidence audit, "
        "make the final stopping-level decision.\n"
        "Choose B ONLY when child_specific_evidence clearly establishes the specific sub-item as the main proposition, "
        "counterfactual_collapse is yes, and (if siblings exist) sibling ambiguity is resolved.\n"
        "Otherwise choose A (stop conservatively at Parent Category).\n"
        "Respond with a single capital letter: A or B."
    )
    audit_clean = {
        "parent_scope_evidence": audit.get("parent_scope_evidence", ""),
        "child_specific_evidence": audit.get("child_specific_evidence", ""),
        "counterfactual_collapse": audit.get("counterfactual_collapse", ""),
        "sibling_exclusion_evidence": audit.get("sibling_exclusion_evidence", ""),
    }
    user_msg = (
        f"Text:\n{item['text']}\n\n"
        f"Parent Category (A): {item['parent_desc']}\n"
        f"Specific Sub-item (B): {item['child_desc']}\n"
        f"Evidence Audit:\n{json.dumps(audit_clean, ensure_ascii=False, indent=2)}\n\n"
        "Final single-letter decision (A or B):"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


@torch.inference_mode()
def score_ab_logodds(model, tokenizer, messages: list[dict[str, str]], tok_a: int, tok_b: int) -> dict[str, Any]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    out = model(**enc, use_cache=False)
    logits = out.logits[0, -1].float()
    log_probs = F.log_softmax(logits, dim=-1)
    la = float(log_probs[tok_a].item())
    lb = float(log_probs[tok_b].item())
    margin = lb - la
    # Two-class normalized prob of B (child)
    pb = 1.0 / (1.0 + math.exp(-max(min(margin, 40.0), -40.0)))
    top_tok = tokenizer.decode([int(logits.argmax().item())]).strip()
    return {
        "logp_a": round(la, 5),
        "logp_b": round(lb, 5),
        "margin_b_minus_a": round(margin, 5),
        "prob_b": round(pb, 5),
        "top_tok": top_tok,
    }


@torch.inference_mode()
def generate_json(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int = 240) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_toks = gen[0, enc["input_ids"].shape[1]:]
    return tokenizer.decode(new_toks, skip_special_tokens=True).strip()


@torch.inference_mode()
def encode_texts(model, tokenizer, texts: list[str]) -> torch.Tensor:
    vecs = []
    for t in texts:
        enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        out = model.model(**enc, use_cache=False)
        h = out.last_hidden_state.float()  # [1, L, D]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        vecs.append(F.normalize(pooled, dim=-1)[0].cpu())
    return torch.stack(vecs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all items; >0 for smoke test")
    ap.add_argument("--tasks", type=str, default="t1,t2,t3")
    args = ap.parse_args()

    in_path = args.work_dir / "in" / "batch_in.jsonl"
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    items = load_jsonl(in_path)
    if args.limit > 0:
        items = items[: args.limit]
    total_items = len(items)
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    t0_all = time.time()
    write_status(status_path, {
        "state": "loading_model",
        "pid": os.getpid(),
        "tasks": task_list,
        "current_task": "init",
        "done": 0,
        "total": total_items,
        "gpu_mem_mb": gpu_mem_mb(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=False,
    )
    model.eval()
    tok_a = tokenizer.encode("A", add_special_tokens=False)[-1]
    tok_b = tokenizer.encode("B", add_special_tokens=False)[-1]

    # Task 1: Direct baseline prompt + exact logodds
    if "t1" in task_list:
        out_p = out_dir / "t1_direct.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        t_start = time.time()
        done_n = len(done_ids)
        for idx, item in enumerate(items):
            if item["uid"] in done_ids:
                continue
            sc = score_ab_logodds(model, tokenizer, build_direct_messages(item), tok_a, tok_b)
            append_jsonl(out_p, {"uid": item["uid"], "n_siblings": item["n_siblings"], **sc})
            done_n += 1
            elapsed = max(time.time() - t_start, 1e-3)
            run_n = done_n - len(done_ids)
            rate = run_n / elapsed
            eta = (total_items - done_n) / max(rate, 1e-6) / 60.0
            write_status(status_path, {
                "state": "running",
                "pid": os.getpid(),
                "current_task": "t1_direct",
                "done": done_n,
                "total": total_items,
                "pct": round(100.0 * done_n / max(total_items, 1), 1),
                "rate_it_s": round(rate, 2),
                "eta_min": round(eta, 2),
                "gpu_mem_mb": gpu_mem_mb(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    # Task 2: Dual-channel evidence decomposition + evidence-conditioned logodds
    if "t2" in task_list:
        out_p = out_dir / "t2_evid_cmp.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        t_start = time.time()
        done_n = len(done_ids)
        for idx, item in enumerate(items):
            if item["uid"] in done_ids:
                continue
            raw_json = generate_json(model, tokenizer, build_evid_extract_messages(item), max_new_tokens=240)
            audit = parse_json_loose(raw_json)
            sc = score_ab_logodds(model, tokenizer, build_evid_judge_messages(item, audit), tok_a, tok_b)
            append_jsonl(out_p, {
                "uid": item["uid"],
                "n_siblings": item["n_siblings"],
                "audit": audit,
                **sc,
            })
            done_n += 1
            elapsed = max(time.time() - t_start, 1e-3)
            run_n = done_n - len(done_ids)
            rate = run_n / elapsed
            eta = (total_items - done_n) / max(rate, 1e-6) / 60.0
            write_status(status_path, {
                "state": "running",
                "pid": os.getpid(),
                "current_task": "t2_evid_cmp",
                "done": done_n,
                "total": total_items,
                "pct": round(100.0 * done_n / max(total_items, 1), 1),
                "rate_it_s": round(rate, 2),
                "eta_min": round(eta, 2),
                "gpu_mem_mb": gpu_mem_mb(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    # Task 3: Representation similarity & parent-child overlap margins
    if "t3" in task_list:
        out_p = out_dir / "t3_sim_margin.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        t_start = time.time()
        done_n = len(done_ids)
        # Cache unique card descriptions so each card is encoded once
        card_cache: dict[str, torch.Tensor] = {}

        def get_vec(txt: str) -> torch.Tensor:
            if txt not in card_cache:
                card_cache[txt] = encode_texts(model, tokenizer, [txt])[0]
            return card_cache[txt]

        for item in items:
            if item["uid"] in done_ids:
                continue
            v_txt = encode_texts(model, tokenizer, [item["text"]])[0]
            v_par = get_vec(item["parent_desc"])
            v_ch = get_vec(item["child_desc"])
            sim_tp = float(torch.dot(v_txt, v_par).item())
            sim_tc = float(torch.dot(v_txt, v_ch).item())
            sim_pc = float(torch.dot(v_par, v_ch).item())
            sib_sims = [float(torch.dot(v_txt, get_vec(s)).item()) for s in item["siblings"]]
            max_sib = max(sib_sims) if sib_sims else -1.0
            append_jsonl(out_p, {
                "uid": item["uid"],
                "n_siblings": item["n_siblings"],
                "sim_text_parent": round(sim_tp, 5),
                "sim_text_child": round(sim_tc, 5),
                "sim_parent_child": round(sim_pc, 5),
                "margin_child_minus_parent": round(sim_tc - sim_tp, 5),
                "sim_text_max_sibling": round(max_sib, 5),
                "margin_child_minus_sibling": round(sim_tc - max_sib, 5) if sib_sims else None,
            })
            done_n += 1
            elapsed = max(time.time() - t_start, 1e-3)
            run_n = done_n - len(done_ids)
            rate = run_n / elapsed
            eta = (total_items - done_n) / max(rate, 1e-6) / 60.0
            write_status(status_path, {
                "state": "running",
                "pid": os.getpid(),
                "current_task": "t3_sim_margin",
                "done": done_n,
                "total": total_items,
                "pct": round(100.0 * done_n / max(total_items, 1), 1),
                "rate_it_s": round(rate, 2),
                "eta_min": round(eta, 2),
                "gpu_mem_mb": gpu_mem_mb(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    write_status(status_path, {
        "state": "completed",
        "pid": os.getpid(),
        "tasks": task_list,
        "done": total_items,
        "total": total_items,
        "pct": 100.0,
        "total_min": round((time.time() - t0_all) / 60.0, 2),
        "gpu_mem_mb": gpu_mem_mb(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


if __name__ == "__main__":
    main()
