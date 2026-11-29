"""Neutral, resumable v2 worker with live stdout progress logging.
Runs fast zero-parameter evaluation suite for a given model tag & dataset tag:
  - direct: Direct A/B prompt log-odds (logP(B) - logP(A))
  - sym_nli: Symmetric decoupled Yes/No log-odds (Child-claim score minus Parent-only score)
  - layer_sim: Multi-layer hidden-state similarity margins (layers 50%, 75%, 100%, mean & last-token pooling)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_status(path: Path, status: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def gpu_mem_mb() -> float:
    return round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0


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


def build_sym_child_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Answer strictly with Yes or No."},
        {"role": "user", "content": (
            f"Text:\n{item['text']}\n\n"
            f"Specific Claim:\n{item['child_desc']}\n\n"
            "Question: Is this exact Specific Claim the central main proposition of the text (not merely background)? "
            "Answer Yes or No:"
        )},
    ]


def build_sym_parent_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Answer strictly with Yes or No."},
        {"role": "user", "content": (
            f"Text:\n{item['text']}\n\n"
            f"Broader Scope:\n{item['parent_desc']}\n\n"
            "Question: Is the text's main proposition a broader reaction, general impact, or multi-aspect commentary "
            "best represented at this Broader Scope rather than one narrow sub-claim? "
            "Answer Yes or No:"
        )},
    ]


def format_chat(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for models whose chat template disallows system role (merge system into user)
        sys_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        usr_txt = "\n".join(m["content"] for m in messages if m["role"] == "user")
        merged = [{"role": "user", "content": f"{sys_txt}\n\n{usr_txt}".strip()}]
        return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def score_pair(model, tokenizer, messages: list[dict[str, str]], tok_neg: int, tok_pos: int) -> dict[str, float]:
    prompt = format_chat(tokenizer, messages)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    out = model(**enc, use_cache=False)
    logits = out.logits[0, -1].float()
    lp = F.log_softmax(logits, dim=-1)
    ln = float(lp[tok_neg].item())
    lpos = float(lp[tok_pos].item())
    margin = lpos - ln
    prob = 1.0 / (1.0 + math.exp(-max(min(margin, 40.0), -40.0)))
    return {"logp_neg": round(ln, 5), "logp_pos": round(lpos, 5), "margin": round(margin, 5), "prob": round(prob, 5)}


@torch.inference_mode()
def encode_multilayer(model, tokenizer, text: str, layer_idxs: list[int]) -> dict[str, torch.Tensor]:
    safe_text = text if text and text.strip() else (tokenizer.eos_token or " ")
    enc = tokenizer(safe_text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    base_model = getattr(model, "model", model)
    out = base_model(**enc, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # tuple length n_layers + 1
    mask = enc["attention_mask"].unsqueeze(-1).float()
    last_idx = int(enc["attention_mask"].sum().item()) - 1
    res: dict[str, torch.Tensor] = {}
    for idx in layer_idxs:
        h = hs[idx].float()  # [1, L, D]
        mean_v = F.normalize((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0), dim=-1)[0].cpu()
        last_v = F.normalize(h[:, last_idx, :], dim=-1)[0].cpu()
        res[f"L{idx}_mean"] = mean_v
        res[f"L{idx}_last"] = last_v
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True, help="Neutral prefix for output files, e.g. m7b_exp")
    ap.add_argument("--input-file", type=str, required=True, help="Filename inside work-dir/in/")
    ap.add_argument("--tasks", type=str, default="direct,sym_nli,layer_sim")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    in_path = args.work_dir / "in" / args.input_file
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    items = load_jsonl(in_path)
    total = len(items)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    t0_all = time.time()

    print(f"[{time.strftime('%H:%M:%S')}] START tag={args.tag} input={args.input_file} n={total} tasks={tasks}", flush=True)
    write_status(status_path, {
        "state": "loading_model", "pid": os.getpid(), "tag": args.tag,
        "current_task": "init", "done": 0, "total": total,
        "gpu_mem_mb": gpu_mem_mb(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    tok_a = tokenizer.encode("A", add_special_tokens=False)[-1]
    tok_b = tokenizer.encode("B", add_special_tokens=False)[-1]
    tok_no = tokenizer.encode("No", add_special_tokens=False)[-1]
    tok_yes = tokenizer.encode("Yes", add_special_tokens=False)[-1]

    n_layers = getattr(model.config, "num_hidden_layers", None)
    if n_layers is None and hasattr(model.config, "text_config"):
        n_layers = model.config.text_config.num_hidden_layers
    layer_idxs = sorted(set([max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers]))
    print(f"[{time.strftime('%H:%M:%S')}] LOADED model gpu_mem={gpu_mem_mb()}MB layers={n_layers} probes={layer_idxs}", flush=True)

    # Task A: Direct A/B prompt log-odds
    if "direct" in tasks:
        out_p = out_dir / f"{args.tag}_direct.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        done_n = len(done_ids)
        t_s = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] -> task=direct (already={done_n}/{total})", flush=True)
        for item in items:
            if item["uid"] in done_ids:
                continue
            sc = score_pair(model, tokenizer, build_direct_messages(item), tok_a, tok_b)
            append_jsonl(out_p, {
                "uid": item["uid"], "n_siblings": item["n_siblings"],
                "margin_b_minus_a": sc["margin"], "prob_b": sc["prob"],
            })
            done_n += 1
            rate = (done_n - len(done_ids)) / max(time.time() - t_s, 1e-3)
            if done_n % 25 == 0 or done_n == total:
                print(f"[{time.strftime('%H:%M:%S')}] direct {done_n}/{total} ({rate:.1f} it/s)", flush=True)
            write_status(status_path, {
                "state": "running", "pid": os.getpid(), "tag": args.tag,
                "current_task": f"{args.tag}_direct", "done": done_n, "total": total,
                "pct": round(100.0 * done_n / max(total, 1), 1), "rate_it_s": round(rate, 2),
                "gpu_mem_mb": gpu_mem_mb(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    # Task B: Symmetric decoupled Yes/No log-odds (Child - Parent)
    if "sym_nli" in tasks:
        out_p = out_dir / f"{args.tag}_sym_nli.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        done_n = len(done_ids)
        t_s = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] -> task=sym_nli (already={done_n}/{total})", flush=True)
        for item in items:
            if item["uid"] in done_ids:
                continue
            sc_c = score_pair(model, tokenizer, build_sym_child_messages(item), tok_no, tok_yes)
            sc_p = score_pair(model, tokenizer, build_sym_parent_messages(item), tok_no, tok_yes)
            append_jsonl(out_p, {
                "uid": item["uid"], "n_siblings": item["n_siblings"],
                "child_yes_margin": sc_c["margin"],
                "parent_yes_margin": sc_p["margin"],
                "sym_diff_c_minus_p": round(sc_c["margin"] - sc_p["margin"], 5),
            })
            done_n += 1
            rate = (done_n - len(done_ids)) / max(time.time() - t_s, 1e-3)
            if done_n % 25 == 0 or done_n == total:
                print(f"[{time.strftime('%H:%M:%S')}] sym_nli {done_n}/{total} ({rate:.1f} it/s)", flush=True)
            write_status(status_path, {
                "state": "running", "pid": os.getpid(), "tag": args.tag,
                "current_task": f"{args.tag}_sym_nli", "done": done_n, "total": total,
                "pct": round(100.0 * done_n / max(total, 1), 1), "rate_it_s": round(rate, 2),
                "gpu_mem_mb": gpu_mem_mb(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    # Task C: Multi-layer representation similarity margins (50%, 75%, 100%; mean & last pooling)
    if "layer_sim" in tasks:
        out_p = out_dir / f"{args.tag}_layer_sim.jsonl"
        done_ids = {r["uid"] for r in load_jsonl(out_p)}
        done_n = len(done_ids)
        t_s = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] -> task=layer_sim (already={done_n}/{total})", flush=True)
        card_cache: dict[str, dict[str, torch.Tensor]] = {}

        def get_vecs(txt: str) -> dict[str, torch.Tensor]:
            if txt not in card_cache:
                card_cache[txt] = encode_multilayer(model, tokenizer, txt, layer_idxs)
            return card_cache[txt]

        for item in items:
            if item["uid"] in done_ids:
                continue
            vt = encode_multilayer(model, tokenizer, item["text"], layer_idxs)
            vp = get_vecs(item["parent_desc"])
            vc = get_vecs(item["child_desc"])
            row: dict[str, Any] = {"uid": item["uid"], "n_siblings": item["n_siblings"]}
            for k in vt.keys():
                stp = float(torch.dot(vt[k], vp[k]).item())
                stc = float(torch.dot(vt[k], vc[k]).item())
                spc = float(torch.dot(vp[k], vc[k]).item())
                row[f"{k}_margin_cp"] = round(stc - stp, 5)
                row[f"{k}_sim_tc"] = round(stc, 5)
                row[f"{k}_sim_pc"] = round(spc, 5)
            append_jsonl(out_p, row)
            done_n += 1
            rate = (done_n - len(done_ids)) / max(time.time() - t_s, 1e-3)
            if done_n % 25 == 0 or done_n == total:
                print(f"[{time.strftime('%H:%M:%S')}] layer_sim {done_n}/{total} ({rate:.1f} it/s)", flush=True)
            write_status(status_path, {
                "state": "running", "pid": os.getpid(), "tag": args.tag,
                "current_task": f"{args.tag}_layer_sim", "done": done_n, "total": total,
                "pct": round(100.0 * done_n / max(total, 1), 1), "rate_it_s": round(rate, 2),
                "gpu_mem_mb": gpu_mem_mb(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    tot_min = round((time.time() - t0_all) / 60.0, 2)
    print(f"[{time.strftime('%H:%M:%S')}] DONE tag={args.tag} total_min={tot_min}", flush=True)
    write_status(status_path, {
        "state": "completed", "pid": os.getpid(), "tag": args.tag,
        "done": total, "total": total, "pct": 100.0, "total_min": tot_min,
        "gpu_mem_mb": gpu_mem_mb(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


if __name__ == "__main__":
    main()
