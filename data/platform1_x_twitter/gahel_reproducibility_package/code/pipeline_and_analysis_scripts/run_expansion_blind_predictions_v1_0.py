from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


DATA_ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
CODE_ROOT = Path(r"E:\blue_bird\download_data\code")
POOL_DIR = DATA_ROOT / "annotation" / "event_cards_expansion_draft" / "26_expansion_clean_gold_pool_v1_0"
METHOD_FREEZE_DIR = DATA_ROOT / "annotation" / "event_cards_expansion_draft" / "25_method_freeze_v1_0"
EVENT_CARD_DIR = DATA_ROOT / "annotation" / "event_cards_expansion_draft" / "14_event_card_v3_2_frozen"
OUT = DATA_ROOT / "annotation" / "event_cards_expansion_draft" / "27_blind_predictions_v1_0"

QUEUE = POOL_DIR / "candidate_pool" / "locked_clean_gold_candidate_queue_650.csv"

PILOT_ROOT = DATA_ROOT
PILOT_GOLD = PILOT_ROOT / "annotation" / "gold" / "pilot_gold_v1.0.csv"
PILOT_STORYLINES = PILOT_ROOT / "event_cards" / "storylines.csv"
PILOT_EPISODES = PILOT_ROOT / "event_cards" / "episodes.csv"
PILOT_ATOMICS = PILOT_ROOT / "event_cards" / "atomic_events.csv"

SEED = 202607226
LLM_PROVIDER = "DeepSeek"
API_KEY_FILE = CODE_ROOT / "LLM" / "DeepSeek V4 API.txt"
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
TEMPERATURE = 0
TOP_P = 1
MAX_TOKENS = 900
TIMEOUT_SECONDS = 90
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = [5, 15, 45]

CORE_LABELS = {"atomic_exact", "episode_only", "storyline_only", "none"}
EXTENDED_LABELS = CORE_LABELS | {"multi_event", "ambiguous"}
SPECIAL_LABELS = {"N/A", "NONE", "MULTI_EVENT", "AMBIGUOUS"}


def pstr(path: Path) -> str:
    return str(path).replace("\\", "/")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(*parts: object) -> str:
    return sha256_text("||".join("" if p is None else str(p) for p in parts))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def loads_list(value: str) -> list[str]:
    if value is None or value == "":
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return [str(value)]


def build_atomic_candidates(storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame, expansion: bool = False) -> pd.DataFrame:
    story_by_id = storylines.set_index("storyline_id").to_dict("index")
    ep_by_id = episodes.set_index("episode_id").to_dict("index")
    rows = []
    for _, a in atomics.iterrows():
        if expansion:
            if str(a.get("retained_as_target", "")).lower() != "true":
                continue
            if str(a.get("v3_status", "")) not in {"active", "sparse_but_usable"}:
                continue
        ep = ep_by_id.get(a["episode_id"], {})
        st = story_by_id.get(a["storyline_id"], {})
        participants = ", ".join(loads_list(a.get("participants", "")))
        if expansion:
            episode_line = f"Episode: {ep.get('episode_title', a['episode_id'])}."
            date_line = f"Event date/stage: {a.get('canonical_event_date', '')}; episode boundary: {ep.get('boundary_note', '')}."
            result_line = f"Boundary: {a.get('boundary_clarification_v3_1', '')} {a.get('fallback_rule_v3_2', '')}."
        else:
            episode_line = f"Episode: {ep.get('episode_title', a['episode_id'])}."
            date_line = f"Match date and teams: {ep.get('match_date', '')}; {ep.get('teams', '')}."
            result_line = f"Result state: {a.get('result_state', '')}."
        text = "\n".join(
            [
                f"Storyline: {st.get('storyline_name', a['storyline_id'])}.",
                episode_line,
                date_line,
                f"Atomic event: {a.get('canonical_summary', '')}.",
                f"Participants: {participants}.",
                result_line,
            ]
        )
        rows.append(
            {
                "atomic_event_id": a["atomic_event_id"],
                "episode_id": a["episode_id"],
                "storyline_id": a["storyline_id"],
                "candidate_text": text,
            }
        )
    return pd.DataFrame(rows)


def bm25_scores(queries: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    tokenized_docs = [tokenize(d) for d in docs]
    doc_lens = np.array([len(d) for d in tokenized_docs], dtype=float)
    avgdl = float(doc_lens.mean()) if len(doc_lens) else 1.0
    df = Counter()
    for doc in tokenized_docs:
        df.update(set(doc))
    n_docs = len(tokenized_docs)
    idf = {term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
    doc_tf = [Counter(doc) for doc in tokenized_docs]

    scores = np.zeros((len(queries), n_docs), dtype=float)
    for i, query in enumerate(queries):
        for j, tf in enumerate(doc_tf):
            score = 0.0
            dl = doc_lens[j] if doc_lens[j] > 0 else 1.0
            for term in tokenize(query):
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + k1 * (1 - b + b * dl / avgdl)
                score += idf.get(term, 0.0) * (freq * (k1 + 1)) / denom
            scores[i, j] = score
    return scores


def unique_top(items: list[tuple[str, float]]) -> tuple[str, float, str, float]:
    best: dict[str, float] = {}
    for key, score in items:
        best[key] = max(float(score), best.get(key, -math.inf))
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    first = ranked[0] if ranked else ("", -math.inf)
    second = ranked[1] if len(ranked) > 1 else ("", -math.inf)
    return first[0], first[1], second[0], second[1]


def select_pilot_thresholds(scores: np.ndarray, candidates: pd.DataFrame, gold: pd.DataFrame) -> dict[str, float]:
    ranked = np.argsort(-scores, axis=1)
    top_scores = scores[np.arange(scores.shape[0]), ranked[:, 0]]
    second_scores = scores[np.arange(scores.shape[0]), ranked[:, 1]]
    atomic_margins = top_scores - second_scores
    ep_margins = []
    for i in range(scores.shape[0]):
        ep_items = [(str(candidates.iloc[j]["episode_id"]), float(scores[i, j])) for j in range(len(candidates))]
        _, ep_score, _, second_ep_score = unique_top(ep_items)
        ep_margins.append(ep_score - second_ep_score)
    ep_margins = np.asarray(ep_margins)
    levels = gold["assignment_level"].to_numpy()
    none_scores = top_scores[levels == "none"]
    link_scores = top_scores[levels != "none"]
    none_thr = float((np.quantile(none_scores, 0.70) + np.quantile(link_scores, 0.20)) / 2) if len(none_scores) and len(link_scores) else float(np.quantile(top_scores, 0.20))
    concrete_ep = gold["episode_label"].astype(str).str.startswith("EP").to_numpy()
    episode_margin_thr = max(0.0, float(np.quantile(ep_margins[concrete_ep], 0.15))) if concrete_ep.any() else max(0.0, float(np.quantile(ep_margins, 0.15)))
    atomic_mask = levels == "atomic_exact"
    atomic_thr = float(np.quantile(top_scores[atomic_mask], 0.20)) if atomic_mask.any() else float(np.quantile(top_scores, 0.75))
    atomic_margin_thr = max(0.0, float(np.quantile(atomic_margins[atomic_mask], 0.20))) if atomic_mask.any() else max(0.0, float(np.quantile(atomic_margins, 0.50)))
    return {
        "none_thr": none_thr,
        "episode_margin_thr": episode_margin_thr,
        "atomic_thr": atomic_thr,
        "atomic_margin_thr": atomic_margin_thr,
    }


def decode_retrieval_predictions(
    method: str,
    queue: pd.DataFrame,
    scores: np.ndarray,
    candidates: pd.DataFrame,
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    cand = candidates.reset_index(drop=True)
    rows = []
    cand_index = {aid: idx for idx, aid in enumerate(cand["atomic_event_id"].tolist())}
    for i, q in queue.reset_index(drop=True).iterrows():
        allowed = [aid for aid in str(q["candidate_atomic_ids"]).split("|") if aid in cand_index]
        if not allowed:
            allowed_indices = list(range(len(cand)))
        else:
            allowed_indices = [cand_index[aid] for aid in allowed]
        local = scores[i, allowed_indices]
        order_local = np.argsort(-local)
        top_global = allowed_indices[int(order_local[0])]
        second_global = allowed_indices[int(order_local[1])] if len(order_local) > 1 else top_global
        top = cand.iloc[top_global]
        second = cand.iloc[second_global]
        top_score = float(scores[i, top_global])
        second_score = float(scores[i, second_global]) if second_global != top_global else -math.inf
        atomic_margin = top_score - second_score

        ep_items = [(str(cand.iloc[j]["episode_id"]), float(scores[i, j])) for j in allowed_indices]
        st_items = [(str(cand.iloc[j]["storyline_id"]), float(scores[i, j])) for j in allowed_indices]
        best_ep, ep_score, second_ep, second_ep_score = unique_top(ep_items)
        best_st, st_score, second_st, second_st_score = unique_top(st_items)
        ep_margin = ep_score - second_ep_score

        if top_score < thresholds["none_thr"]:
            label, sid, eid, aid = "none", "NONE", "NONE", "NONE"
        elif ep_margin < thresholds["episode_margin_thr"]:
            label, sid, eid, aid = "storyline_only", best_st, "N/A", "N/A"
        elif top_score >= thresholds["atomic_thr"] and atomic_margin >= thresholds["atomic_margin_thr"]:
            label, sid, eid, aid = "atomic_exact", str(top["storyline_id"]), str(top["episode_id"]), str(top["atomic_event_id"])
        else:
            label, sid, eid, aid = "episode_only", str(top["storyline_id"]), best_ep, "N/A"

        structured = {
            "predicted_label": label,
            "storyline_label": sid,
            "episode_label": eid,
            "atomic_event_label": aid,
            "top_atomic_event_id": str(top["atomic_event_id"]),
            "top_score": top_score,
            "second_atomic_event_id": str(second["atomic_event_id"]),
            "second_score": second_score,
            "atomic_margin": atomic_margin,
            "episode_margin": ep_margin,
            "thresholds": thresholds,
        }
        rows.append(
            {
                "clean_gold_candidate_id": q["clean_gold_candidate_id"],
                "tweet_id": q["tweet_id"],
                "method_name": method,
                "predicted_label": label,
                "predicted_storyline_ids": sid,
                "predicted_episode_ids": eid,
                "predicted_atomic_ids": aid,
                "raw_score": top_score,
                "structured_output": json.dumps(structured, ensure_ascii=False),
                "execution_status": "completed_before_gold",
                "attempt_count": 1,
                "request_config_hash": stable_hash(method, "retrieval", thresholds),
                "prompt_hash": "N/A",
                "raw_response_hash": "N/A",
                "parse_error": "",
                "execution_timestamp": now_iso(),
            }
        )
    return rows


def load_pilot_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gold = read_csv(PILOT_GOLD)
    storylines = read_csv(PILOT_STORYLINES)
    episodes = read_csv(PILOT_EPISODES)
    atomics = read_csv(PILOT_ATOMICS)
    candidates = build_atomic_candidates(storylines, episodes, atomics, expansion=False)
    return gold, storylines, episodes, atomics, candidates


def load_expansion_cards() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    storylines = read_csv(EVENT_CARD_DIR / "storylines_v3_2_frozen.csv")
    episodes = read_csv(EVENT_CARD_DIR / "episodes_v3_2_frozen.csv")
    atomics = read_csv(EVENT_CARD_DIR / "atomic_events_v3_2_frozen.csv")
    candidates = build_atomic_candidates(storylines, episodes, atomics, expansion=True)
    return storylines, episodes, atomics, candidates


def run_retrieval_methods(methods: list[str]) -> None:
    queue = read_csv(QUEUE)
    pilot_gold, pilot_storylines, pilot_episodes, pilot_atomics, pilot_candidates = load_pilot_data()
    _, _, _, expansion_candidates = load_expansion_cards()
    query_texts = queue["text_for_review"].tolist()
    pilot_query_texts = pilot_gold["text"].tolist()

    for method in methods:
        if method == "bm25":
            pilot_scores = bm25_scores(pilot_query_texts, pilot_candidates["candidate_text"].tolist())
            expansion_scores = bm25_scores(query_texts, expansion_candidates["candidate_text"].tolist())
            model_name = "bm25"
        elif method == "bge":
            import torch
            from sentence_transformers import SentenceTransformer

            model_name = "BAAI/bge-small-en-v1.5"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = SentenceTransformer(model_name, device=device)
            pilot_q = ["Represent this sentence for searching relevant event cards: " + t for t in pilot_query_texts]
            exp_q = ["Represent this sentence for searching relevant event cards: " + t for t in query_texts]
            pilot_docs = pilot_candidates["candidate_text"].tolist()
            exp_docs = expansion_candidates["candidate_text"].tolist()
            pilot_q_emb = model.encode(pilot_q, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            pilot_d_emb = model.encode(pilot_docs, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            exp_q_emb = model.encode(exp_q, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            exp_d_emb = model.encode(exp_docs, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            pilot_scores = np.asarray(pilot_q_emb) @ np.asarray(pilot_d_emb).T
            expansion_scores = np.asarray(exp_q_emb) @ np.asarray(exp_d_emb).T
        elif method == "cross_encoder":
            import torch
            from sentence_transformers import CrossEncoder

            model_name = "cross-encoder/ms-marco-MiniLM-L6-v2"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = CrossEncoder(model_name, device=device)
            pilot_pairs = [(q, d) for q in pilot_query_texts for d in pilot_candidates["candidate_text"].tolist()]
            exp_pairs = [(q, d) for q in query_texts for d in expansion_candidates["candidate_text"].tolist()]
            pilot_scores = np.asarray(model.predict(pilot_pairs, batch_size=16, show_progress_bar=True), dtype=float).reshape(len(pilot_query_texts), len(pilot_candidates))
            expansion_scores = np.asarray(model.predict(exp_pairs, batch_size=16, show_progress_bar=True), dtype=float).reshape(len(query_texts), len(expansion_candidates))
        else:
            raise ValueError(method)

        thresholds = select_pilot_thresholds(pilot_scores, pilot_candidates, pilot_gold)
        rows = decode_retrieval_predictions(method, queue, expansion_scores, expansion_candidates, thresholds)
        pred_path = OUT / "predictions" / f"{method}_predictions_650.csv"
        write_csv(pred_path, rows, list(rows[0].keys()))

        runtime = {
            "method_name": method,
            "model_name": model_name,
            "n_records": len(queue),
            "n_atomic_candidates": len(expansion_candidates),
            "threshold_source": "Pilot Development Set, selected before Expansion Gold labels",
            "thresholds": thresholds,
            "execution_timestamp": now_iso(),
            "execution_status": "completed_before_gold",
        }
        (OUT / "private" / f"{method}_runtime_config.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(OUT / "private" / f"{method}_scores_650.npy", expansion_scores)


def card_text_for_full(storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame) -> str:
    active_atom = atomics[
        atomics["retained_as_target"].str.lower().eq("true")
        & atomics["v3_status"].isin(["active", "sparse_but_usable"])
    ]
    lines = ["Storylines:"]
    for _, s in storylines.iterrows():
        lines.append(f"- {s['storyline_id']}: {s.get('storyline_name','')} | {s.get('description','')}")
    lines.append("\nEpisodes:")
    for _, e in episodes.iterrows():
        lines.append(f"- {e['episode_id']} ({e['storyline_id']}): {e.get('episode_title','')} | date/stage={e.get('canonical_event_date','')} | boundary={e.get('boundary_note','')}")
    lines.append("\nAtomic Events:")
    for _, a in active_atom.iterrows():
        extra = " ".join(str(a.get(k, "")) for k in ["boundary_clarification_v3_1", "fallback_rule_v3_2"] if str(a.get(k, "")))
        lines.append(f"- {a['atomic_event_id']} ({a['episode_id']} / {a['storyline_id']}): type={a.get('event_type','')}; date/stage={a.get('canonical_event_date','')}; summary={a.get('canonical_summary','')}; boundary={extra}")
    return "\n".join(lines)


def card_text_for_stage1(storylines: pd.DataFrame, episodes: pd.DataFrame) -> str:
    lines = ["Storylines:"]
    for _, s in storylines.iterrows():
        lines.append(f"- {s['storyline_id']}: {s.get('storyline_name','')} | {s.get('description','')}")
    lines.append("\nEpisodes:")
    for _, e in episodes.iterrows():
        lines.append(f"- {e['episode_id']} ({e['storyline_id']}): {e.get('episode_title','')} | date/stage={e.get('canonical_event_date','')} | boundary={e.get('boundary_note','')}")
    return "\n".join(lines)


def card_text_for_episode_atomics(episode_id: str, atomics: pd.DataFrame) -> str:
    active_atom = atomics[
        (atomics["episode_id"] == episode_id)
        & atomics["retained_as_target"].str.lower().eq("true")
        & atomics["v3_status"].isin(["active", "sparse_but_usable"])
    ]
    if active_atom.empty:
        return "No retained Atomic Event cards are available for this Episode."
    lines = ["Atomic Events in selected Episode:"]
    for _, a in active_atom.iterrows():
        extra = " ".join(str(a.get(k, "")) for k in ["boundary_clarification_v3_1", "fallback_rule_v3_2"] if str(a.get(k, "")))
        lines.append(f"- {a['atomic_event_id']} ({a['episode_id']} / {a['storyline_id']}): type={a.get('event_type','')}; date/stage={a.get('canonical_event_date','')}; summary={a.get('canonical_summary','')}; boundary={extra}")
    return "\n".join(lines)


SYSTEM_FULL = """You are a blind baseline for a frozen hierarchical event-linking dataset.
You must not browse, infer external facts beyond the provided text and Event Cards, create Event IDs, or modify Event Cards.
The task links a post to its main event anchor, not every event mentioned.
Return only one JSON object with keys:
storyline_label, episode_label, atomic_event_label, assignment_level, confidence, reason.
The reason must be one short sentence."""

PROTOCOL_V1_1 = """Annotation Protocol v1.1 core rules:
1. First test whether the post states, comments on, denies, or depends on a registered event proposition, not merely an entity mention.
2. Use none when the post does not support any frozen Storyline, Episode, or Atomic Event in the Expansion registry.
3. Use storyline_only only when the post supports a registered Storyline but lacks evidence that uniquely identifies an Episode.
4. Use episode_only only when the post uniquely identifies an Episode but lacks Atomic-specific evidence.
5. Use atomic_exact only when the post contains a core participant/object, a concrete action/result/state change, and evidence distinguishing the target from sibling Atomic Events.
6. If deleting one Atomic Event leaves the post's main proposition essentially unchanged, do not assign atomic_exact.
7. Generic IFT2 loss expressions with unresolved stage evidence fall back to EP33_02 episode_only; general launch or hot-staging discussion is not evidence for the loss Atomic Events.

Label matrix:
atomic_exact -> specific Storyline ID, specific Episode ID, specific Atomic Event ID
episode_only -> specific Storyline ID, specific Episode ID, atomic_event_label=N/A
storyline_only -> specific Storyline ID, episode_label=N/A, atomic_event_label=N/A
none -> storyline_label=NONE, episode_label=NONE, atomic_event_label=NONE
multi_event -> use only if two or more frozen Event Card events are parallel main propositions
ambiguous -> use only if evidence supports multiple incompatible labels and no conservative parent fallback applies"""

SYSTEM_STAGE1 = """You are Stage 1 of a blind hierarchical event-linking system.
Use only the post text, created_at, media_present, and the frozen Storyline/Episode cards.
Do not use Atomic Events, browse, infer external facts, create IDs, or use query/source hints.
Return only one JSON object with keys:
in_scope, storyline_label, episode_label, scope_confidence, reason."""

SYSTEM_STAGE2 = """You are Stage 2 of a blind hierarchical event-linking system.
Use only the post text, created_at, media_present, the selected Episode, and its Atomic Event cards.
Do not browse, infer external facts, create IDs, or select contextual events as main anchors.
Return only one JSON object with keys:
episode_label, main_atomic_event_ids, confidence, reason."""


def build_full_prompt(row: pd.Series, cards: str) -> str:
    return f"""{PROTOCOL_V1_1}

Available frozen Event Cards:
{cards}

Post:
clean_gold_candidate_id: {row['clean_gold_candidate_id']}
created_at: {row['created_at']}
media_present: {row['media_present']}
text:
{row['text_for_review']}

Return only JSON. Do not wrap in markdown."""


def build_stage1_prompt(row: pd.Series, cards: str) -> str:
    return f"""Stage 1 policy:
Decide whether the post belongs to the frozen Expansion event registry and, if possible, route it to one Storyline and one Episode.
Entity names, product names, organizations, dates, or hashtags alone are insufficient.
Use episode_label=N/A when a Storyline is supported but no Episode is uniquely identified.
Use episode_label=AMBIGUOUS only when multiple Episodes remain equally supported.

Available frozen Storyline/Episode cards:
{cards}

Post:
clean_gold_candidate_id: {row['clean_gold_candidate_id']}
created_at: {row['created_at']}
media_present: {row['media_present']}
text:
{row['text_for_review']}

Return only JSON. Do not wrap in markdown."""


def build_stage2_prompt(row: pd.Series, episode_id: str, atomics_text: str) -> str:
    return f"""Stage 2 policy:
Assess whether any Atomic Event in the selected Episode is the post's main event anchor.
main_atomic_event_ids should contain only Atomic IDs that are central main propositions.
If the post supports the Episode but no Atomic card has distinguishing evidence, return an empty list.
If two or more Atomic Events are parallel main propositions, include all of them.

Selected Episode: {episode_id}

{atomics_text}

Post:
clean_gold_candidate_id: {row['clean_gold_candidate_id']}
created_at: {row['created_at']}
media_present: {row['media_present']}
text:
{row['text_for_review']}

Return only JSON. Do not wrap in markdown."""


def read_api_key() -> str:
    key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise RuntimeError("API key file is empty")
    return key


def call_llm(api_key: str, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
                time.sleep(RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)])
                continue
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            meta = {
                "attempt_count": attempt,
                "response_model_id": data.get("model", ""),
                "finish_reason": data.get("choices", [{}])[0].get("finish_reason", ""),
            }
            return content, meta
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)])
    raise RuntimeError(last_error)


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value, ""
        return None, "json_not_object"
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return None, "no_json_object"
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value, ""
            return None, "json_not_object"
        except Exception as exc:
            return None, f"json_parse_error:{exc}"


def normalize_id(value: Any) -> str:
    text = str(value or "").strip()
    if text.upper() in SPECIAL_LABELS:
        return text.upper()
    return text


def normalize_full_prediction(obj: dict[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {"storyline_label": "NONE", "episode_label": "NONE", "atomic_event_label": "NONE", "assignment_level": "none", "confidence": "low", "reason": "JSON parsing failed."}
    level = str(obj.get("assignment_level", "")).strip().lower()
    if level not in EXTENDED_LABELS:
        level = "none"
    sid = normalize_id(obj.get("storyline_label", ""))
    eid = normalize_id(obj.get("episode_label", ""))
    aid = normalize_id(obj.get("atomic_event_label", ""))
    if level == "none":
        sid, eid, aid = "NONE", "NONE", "NONE"
    elif level == "episode_only":
        aid = "N/A"
    elif level == "storyline_only":
        eid, aid = "N/A", "N/A"
    elif level == "multi_event":
        aid = "MULTI_EVENT"
    confidence = str(obj.get("confidence", "low")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    reason = " ".join(str(obj.get("reason", "")).strip().split()[:35])
    return {"storyline_label": sid, "episode_label": eid, "atomic_event_label": aid, "assignment_level": level, "confidence": confidence, "reason": reason}


def normalize_stage1(obj: dict[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {"in_scope": None, "storyline_label": "AMBIGUOUS", "episode_label": "AMBIGUOUS", "scope_confidence": "low", "reason": "JSON parsing failed."}
    raw_scope = obj.get("in_scope")
    if isinstance(raw_scope, bool):
        in_scope = raw_scope
    else:
        text = str(raw_scope).strip().lower()
        in_scope = True if text in {"true", "yes", "1", "in_scope"} else False if text in {"false", "no", "0", "out_of_scope"} else None
    conf = str(obj.get("scope_confidence", "low")).strip().lower()
    if conf not in {"high", "medium", "low"}:
        conf = "low"
    return {
        "in_scope": in_scope,
        "storyline_label": normalize_id(obj.get("storyline_label", "")),
        "episode_label": normalize_id(obj.get("episode_label", "")),
        "scope_confidence": conf,
        "reason": " ".join(str(obj.get("reason", "")).strip().split()[:35]),
    }


def normalize_stage2(obj: dict[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {"episode_label": "", "main_atomic_event_ids": [], "confidence": "low", "reason": "JSON parsing failed."}
    ids = obj.get("main_atomic_event_ids", [])
    if not isinstance(ids, list):
        ids = []
    conf = str(obj.get("confidence", "low")).strip().lower()
    if conf not in {"high", "medium", "low"}:
        conf = "low"
    return {
        "episode_label": normalize_id(obj.get("episode_label", "")),
        "main_atomic_event_ids": [str(x).strip() for x in ids if str(x).strip()],
        "confidence": conf,
        "reason": " ".join(str(obj.get("reason", "")).strip().split()[:35]),
    }


def llm_request_config_hash(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    request_schema = {
        "provider": LLM_PROVIDER,
        "endpoint": API_URL,
        "requested_model_id": MODEL_NAME,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "timeout_seconds": TIMEOUT_SECONDS,
        "max_attempts": MAX_ATTEMPTS,
        "retry_backoff_seconds": RETRY_BACKOFF_SECONDS,
        "system_prompt_hash": sha256_text(system_prompt),
        "user_prompt_hash": sha256_text(user_prompt),
    }
    return sha256_text(json.dumps(request_schema, sort_keys=True, ensure_ascii=False)), sha256_text(system_prompt + "\n" + user_prompt)


def prediction_row(q: pd.Series, method: str, pred: dict[str, Any], status: str, attempt_count: int, request_hash: str, prompt_hash: str, raw_hash: str, parse_error: str, response_model_id: str, stage_info: dict[str, Any] | None = None) -> dict[str, Any]:
    structured = {
        "prediction": pred,
        "response_model_id": response_model_id,
        "stage_info": stage_info or {},
    }
    return {
        "clean_gold_candidate_id": q["clean_gold_candidate_id"],
        "tweet_id": q["tweet_id"],
        "method_name": method,
        "predicted_label": pred["assignment_level"],
        "predicted_storyline_ids": pred["storyline_label"],
        "predicted_episode_ids": pred["episode_label"],
        "predicted_atomic_ids": pred["atomic_event_label"],
        "raw_score": "",
        "structured_output": json.dumps(structured, ensure_ascii=False),
        "execution_status": status,
        "attempt_count": attempt_count,
        "request_config_hash": request_hash,
        "prompt_hash": prompt_hash,
        "raw_response_hash": raw_hash,
        "parse_error": parse_error,
        "execution_timestamp": now_iso(),
    }


def run_llm_full_cards() -> None:
    api_key = read_api_key()
    queue = read_csv(QUEUE)
    storylines, episodes, atomics, _ = load_expansion_cards()
    cards = card_text_for_full(storylines, episodes, atomics)
    raw_path = OUT / "sanitized_raw_outputs" / "full_cards_llm_raw_outputs.jsonl"
    pred_path = OUT / "predictions" / "full_cards_llm_predictions_650.csv"
    done = {r["clean_gold_candidate_id"] for r in read_jsonl(raw_path)}
    for _, q in queue.iterrows():
        cid = q["clean_gold_candidate_id"]
        if cid in done:
            continue
        user_prompt = build_full_prompt(q, cards)
        request_hash, prompt_hash = llm_request_config_hash(SYSTEM_FULL, user_prompt)
        try:
            raw, meta = call_llm(api_key, SYSTEM_FULL, user_prompt)
            obj, parse_error = parse_json_object(raw)
            pred = normalize_full_prediction(obj)
            status = "completed_before_gold"
            attempt_count = meta["attempt_count"]
            response_model_id = meta.get("response_model_id", "")
        except Exception as exc:
            raw = ""
            parse_error = f"failed_before_gold:{exc}"
            pred = normalize_full_prediction(None)
            status = "failed_before_gold"
            attempt_count = MAX_ATTEMPTS
            response_model_id = ""
        append_jsonl(
            raw_path,
            {
                "clean_gold_candidate_id": cid,
                "tweet_id": q["tweet_id"],
                "method_name": "full_cards_llm",
                "response_model_id": response_model_id,
                "raw_response": raw,
                "raw_response_hash": sha256_text(raw),
                "parse_error": parse_error,
                "execution_status": status,
                "attempt_count": attempt_count,
                "request_config_hash": request_hash,
                "prompt_hash": prompt_hash,
                "execution_timestamp": now_iso(),
            },
        )
    rows = []
    raw_rows = {r["clean_gold_candidate_id"]: r for r in read_jsonl(raw_path)}
    for _, q in queue.iterrows():
        rr = raw_rows[q["clean_gold_candidate_id"]]
        obj, parse_error = parse_json_object(rr.get("raw_response", ""))
        pred = normalize_full_prediction(obj)
        if rr["execution_status"] == "failed_before_gold":
            pred = normalize_full_prediction(None)
            parse_error = rr["parse_error"]
        rows.append(prediction_row(q, "full_cards_llm", pred, rr["execution_status"], rr["attempt_count"], rr["request_config_hash"], rr["prompt_hash"], rr["raw_response_hash"], parse_error, rr.get("response_model_id", "")))
    write_csv(pred_path, rows, list(rows[0].keys()))


def run_llm_two_stage() -> None:
    api_key = read_api_key()
    queue = read_csv(QUEUE)
    storylines, episodes, atomics, _ = load_expansion_cards()
    stage1_cards = card_text_for_stage1(storylines, episodes)
    raw1_path = OUT / "sanitized_raw_outputs" / "gahel_s_stage1_raw_outputs.jsonl"
    raw2_path = OUT / "sanitized_raw_outputs" / "gahel_s_stage2_raw_outputs.jsonl"
    done1 = {r["clean_gold_candidate_id"] for r in read_jsonl(raw1_path)}
    for _, q in queue.iterrows():
        cid = q["clean_gold_candidate_id"]
        if cid in done1:
            continue
        user_prompt = build_stage1_prompt(q, stage1_cards)
        request_hash, prompt_hash = llm_request_config_hash(SYSTEM_STAGE1, user_prompt)
        try:
            raw, meta = call_llm(api_key, SYSTEM_STAGE1, user_prompt)
            status = "completed_before_gold"
            attempt_count = meta["attempt_count"]
            response_model_id = meta.get("response_model_id", "")
            _, parse_error = parse_json_object(raw)
        except Exception as exc:
            raw = ""
            parse_error = f"failed_before_gold:{exc}"
            status = "failed_before_gold"
            attempt_count = MAX_ATTEMPTS
            response_model_id = ""
        append_jsonl(raw1_path, {
            "clean_gold_candidate_id": cid,
            "tweet_id": q["tweet_id"],
            "method_name": "gahel_s_stage1",
            "response_model_id": response_model_id,
            "raw_response": raw,
            "raw_response_hash": sha256_text(raw),
            "parse_error": parse_error,
            "execution_status": status,
            "attempt_count": attempt_count,
            "request_config_hash": request_hash,
            "prompt_hash": prompt_hash,
            "execution_timestamp": now_iso(),
        })

    stage1_raw = {r["clean_gold_candidate_id"]: r for r in read_jsonl(raw1_path)}
    done2 = {r["clean_gold_candidate_id"] for r in read_jsonl(raw2_path)}
    for _, q in queue.iterrows():
        cid = q["clean_gold_candidate_id"]
        if cid in done2:
            continue
        rr = stage1_raw[cid]
        obj, _ = parse_json_object(rr.get("raw_response", ""))
        stage1 = normalize_stage1(obj)
        if rr["execution_status"] == "failed_before_gold" or stage1["in_scope"] is False or stage1["episode_label"] in {"N/A", "NONE", "AMBIGUOUS", ""}:
            append_jsonl(raw2_path, {
                "clean_gold_candidate_id": cid,
                "tweet_id": q["tweet_id"],
                "method_name": "gahel_s_stage2",
                "response_model_id": "",
                "raw_response": "",
                "raw_response_hash": sha256_text(""),
                "parse_error": "stage2_not_called",
                "execution_status": "not_called_before_gold",
                "attempt_count": 0,
                "request_config_hash": "N/A",
                "prompt_hash": "N/A",
                "stage1": stage1,
                "execution_timestamp": now_iso(),
            })
            continue
        user_prompt = build_stage2_prompt(q, stage1["episode_label"], card_text_for_episode_atomics(stage1["episode_label"], atomics))
        request_hash, prompt_hash = llm_request_config_hash(SYSTEM_STAGE2, user_prompt)
        try:
            raw, meta = call_llm(api_key, SYSTEM_STAGE2, user_prompt)
            status = "completed_before_gold"
            attempt_count = meta["attempt_count"]
            response_model_id = meta.get("response_model_id", "")
            _, parse_error = parse_json_object(raw)
        except Exception as exc:
            raw = ""
            parse_error = f"failed_before_gold:{exc}"
            status = "failed_before_gold"
            attempt_count = MAX_ATTEMPTS
            response_model_id = ""
        append_jsonl(raw2_path, {
            "clean_gold_candidate_id": cid,
            "tweet_id": q["tweet_id"],
            "method_name": "gahel_s_stage2",
            "response_model_id": response_model_id,
            "raw_response": raw,
            "raw_response_hash": sha256_text(raw),
            "parse_error": parse_error,
            "execution_status": status,
            "attempt_count": attempt_count,
            "request_config_hash": request_hash,
            "prompt_hash": prompt_hash,
            "stage1": stage1,
            "execution_timestamp": now_iso(),
        })

    stage2_raw = {r["clean_gold_candidate_id"]: r for r in read_jsonl(raw2_path)}
    rows = []
    for _, q in queue.iterrows():
        cid = q["clean_gold_candidate_id"]
        s1_rr = stage1_raw[cid]
        s1_obj, s1_parse = parse_json_object(s1_rr.get("raw_response", ""))
        s1 = normalize_stage1(s1_obj)
        s2_rr = stage2_raw[cid]
        s2_obj, s2_parse = parse_json_object(s2_rr.get("raw_response", ""))
        s2 = normalize_stage2(s2_obj)

        if s1_rr["execution_status"] == "failed_before_gold":
            pred = normalize_full_prediction(None)
            status = "failed_before_gold"
            parse_error = s1_rr["parse_error"]
        elif s1["in_scope"] is False:
            pred = {"storyline_label": "NONE", "episode_label": "NONE", "atomic_event_label": "NONE", "assignment_level": "none", "confidence": s1["scope_confidence"], "reason": s1["reason"]}
            status = "completed_before_gold"
            parse_error = ""
        elif s1["episode_label"] in {"N/A", "AMBIGUOUS", ""}:
            sid = s1["storyline_label"] if s1["storyline_label"] else "AMBIGUOUS"
            level = "ambiguous" if s1["episode_label"] == "AMBIGUOUS" else "storyline_only"
            pred = {"storyline_label": sid, "episode_label": "N/A" if level == "storyline_only" else "AMBIGUOUS", "atomic_event_label": "N/A" if level == "storyline_only" else "AMBIGUOUS", "assignment_level": level, "confidence": s1["scope_confidence"], "reason": s1["reason"]}
            status = "completed_before_gold"
            parse_error = ""
        elif s2_rr["execution_status"] == "failed_before_gold":
            pred = {"storyline_label": s1["storyline_label"], "episode_label": s1["episode_label"], "atomic_event_label": "N/A", "assignment_level": "episode_only", "confidence": "low", "reason": "Stage 2 failed before Gold."}
            status = "failed_before_gold"
            parse_error = s2_rr["parse_error"]
        else:
            ids = s2["main_atomic_event_ids"]
            if len(ids) == 0:
                pred = {"storyline_label": s1["storyline_label"], "episode_label": s1["episode_label"], "atomic_event_label": "N/A", "assignment_level": "episode_only", "confidence": s2["confidence"], "reason": s2["reason"]}
            elif len(ids) == 1:
                pred = {"storyline_label": s1["storyline_label"], "episode_label": s1["episode_label"], "atomic_event_label": ids[0], "assignment_level": "atomic_exact", "confidence": s2["confidence"], "reason": s2["reason"]}
            else:
                pred = {"storyline_label": s1["storyline_label"], "episode_label": s1["episode_label"], "atomic_event_label": "MULTI_EVENT", "assignment_level": "multi_event", "confidence": s2["confidence"], "reason": s2["reason"]}
            status = "completed_before_gold"
            parse_error = s2_parse
        request_hash = stable_hash(s1_rr.get("request_config_hash", ""), s2_rr.get("request_config_hash", ""))
        prompt_hash = stable_hash(s1_rr.get("prompt_hash", ""), s2_rr.get("prompt_hash", ""))
        raw_hash = stable_hash(s1_rr.get("raw_response_hash", ""), s2_rr.get("raw_response_hash", ""))
        attempt_count = int(s1_rr.get("attempt_count", 0)) + int(s2_rr.get("attempt_count", 0))
        response_model_id = "|".join(x for x in [s1_rr.get("response_model_id", ""), s2_rr.get("response_model_id", "")] if x)
        rows.append(prediction_row(q, "gahel_s", pred, status, attempt_count, request_hash, prompt_hash, raw_hash, parse_error, response_model_id, {"stage1": s1, "stage2": s2}))
    write_csv(OUT / "predictions" / "gahel_s_predictions_650.csv", rows, list(rows[0].keys()))


def run_gahel_g_from_existing() -> None:
    queue = read_csv(QUEUE)
    full_path = OUT / "predictions" / "full_cards_llm_predictions_650.csv"
    stage1_raw_path = OUT / "sanitized_raw_outputs" / "gahel_s_stage1_raw_outputs.jsonl"
    if not full_path.exists() or not stage1_raw_path.exists():
        raise RuntimeError("GA-HEL-G requires full_cards_llm predictions and GA-HEL-S stage1 raw outputs.")
    full = read_csv(full_path).set_index("clean_gold_candidate_id").to_dict("index")
    stage1_raw = {r["clean_gold_candidate_id"]: r for r in read_jsonl(stage1_raw_path)}
    rows = []
    for _, q in queue.iterrows():
        cid = q["clean_gold_candidate_id"]
        f = full[cid]
        s1_rr = stage1_raw[cid]
        s1_obj, s1_parse = parse_json_object(s1_rr.get("raw_response", ""))
        s1 = normalize_stage1(s1_obj)
        if s1_rr["execution_status"] == "failed_before_gold":
            pred = normalize_full_prediction(None)
            status = "failed_before_gold"
            parse_error = s1_rr["parse_error"]
            gate_source = "stage1_failed"
        elif s1["in_scope"] is False:
            pred = {"storyline_label": "NONE", "episode_label": "NONE", "atomic_event_label": "NONE", "assignment_level": "none", "confidence": s1["scope_confidence"], "reason": "Stage 1 scope gate rejected the post before Full Cards decoding."}
            status = "completed_before_gold"
            parse_error = ""
            gate_source = "stage1_scope_rejection"
        else:
            pred = {
                "storyline_label": f["predicted_storyline_ids"],
                "episode_label": f["predicted_episode_ids"],
                "atomic_event_label": f["predicted_atomic_ids"],
                "assignment_level": f["predicted_label"],
                "confidence": "medium",
                "reason": "Full Cards prediction accepted after Stage 1 scope gate.",
            }
            status = f["execution_status"]
            parse_error = f["parse_error"]
            gate_source = "full_cards_after_stage1_accept"
        request_hash = stable_hash(s1_rr.get("request_config_hash", ""), f.get("request_config_hash", ""))
        prompt_hash = stable_hash(s1_rr.get("prompt_hash", ""), f.get("prompt_hash", ""))
        raw_hash = stable_hash(s1_rr.get("raw_response_hash", ""), f.get("raw_response_hash", ""))
        response_model_id = "|".join(x for x in [s1_rr.get("response_model_id", ""), f.get("response_model_id", "")] if x)
        row = prediction_row(q, "gahel_g", pred, status, int(s1_rr.get("attempt_count", 0)) + int(f.get("attempt_count", 0)), request_hash, prompt_hash, raw_hash, parse_error, response_model_id, {"stage1": s1, "gate_source": gate_source})
        rows.append(row)
    write_csv(OUT / "predictions" / "gahel_g_predictions_650.csv", rows, list(rows[0].keys()))


def freeze_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ["predictions", "sanitized_raw_outputs", "private"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    ledger_rows = []
    for pred in sorted((OUT / "predictions").glob("*_predictions_650.csv")):
        rows = read_csv(pred)
        method = pred.name.replace("_predictions_650.csv", "")
        ledger_rows.append(
            {
                "method_name": method,
                "prediction_file": pstr(pred),
                "record_count": len(rows),
                "completed_before_gold": int((rows["execution_status"] == "completed_before_gold").sum()) if "execution_status" in rows else "",
                "failed_before_gold": int((rows["execution_status"] == "failed_before_gold").sum()) if "execution_status" in rows else "",
                "file_sha256": sha256_file(pred),
                "generated_at": now_iso(),
            }
        )
    if ledger_rows:
        write_csv(OUT / "private" / "execution_ledger.csv", ledger_rows, list(ledger_rows[0].keys()))

    runtime_registry = {
        "version": "blind_predictions_v1.0",
        "status": "frozen_before_human_gold",
        "candidate_pool_dependency": pstr(POOL_DIR / "expansion_clean_gold_pool_v1_0_manifest.json"),
        "method_freeze_dependency": pstr(METHOD_FREEZE_DIR / "gahel_method_freeze_v1_0_manifest.json"),
        "event_card_version": "event_card_v3.2",
        "annotation_protocol_version": "v1.1",
        "random_seed": SEED,
        "methods": [r["method_name"] for r in ledger_rows],
        "llm_runtime": {
            "provider": LLM_PROVIDER,
            "endpoint": API_URL,
            "requested_model_id": MODEL_NAME,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "timeout_seconds": TIMEOUT_SECONDS,
            "max_attempts": MAX_ATTEMPTS,
            "retry_backoff_seconds": RETRY_BACKOFF_SECONDS,
            "api_key_saved": False,
            "authorization_header_saved": False,
        },
    }
    (OUT / "private" / "runtime_registry.json").write_text(json.dumps(runtime_registry, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Blind Predictions v1.0

## Status

`frozen_before_human_gold`

Predictions are generated on the locked 650-record Expansion Clean Gold candidate queue before human Gold labels are available.

## Methods

""" + "\n".join(f"- `{r['method_name']}`: {r['record_count']} records, failed_before_gold={r['failed_before_gold']}" for r in ledger_rows) + f"""

## Guardrails

- Prediction files must not be included in reviewer packages.
- Prediction labels, paths, confidence, failures, and model agreement must not be used for candidate exclusion or sorting.
- Main metrics must not be computed until Clean Gold is frozen.
- LLM raw outputs are sanitized: no API key, authorization header, account metadata, or environment variable snapshot is stored.

## Hash

The authoritative `blind_predictions_file_hashes.csv` SHA-256 is recorded in
`private/blind_predictions_manifest.json`.
"""
    (OUT / "blind_predictions_freeze_report.md").write_text(report, encoding="utf-8")

    files = sorted([p for p in OUT.rglob("*") if p.is_file() and p.name not in {"blind_predictions_file_hashes.csv", "blind_predictions_manifest.json"}])
    hash_rows = [{"relative_path": str(p.relative_to(OUT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files]
    write_csv(OUT / "blind_predictions_file_hashes.csv", hash_rows, ["relative_path", "bytes", "sha256"])
    hash_sha = sha256_file(OUT / "blind_predictions_file_hashes.csv")

    manifest = {
        "version": "blind_predictions_v1.0",
        "status": "frozen_before_human_gold",
        "created_at": now_iso(),
        "candidate_pool_dependency": pstr(POOL_DIR / "expansion_clean_gold_pool_v1_0_manifest.json"),
        "method_freeze_dependency": pstr(METHOD_FREEZE_DIR / "gahel_method_freeze_v1_0_manifest.json"),
        "record_count": 650,
        "methods_completed": [r["method_name"] for r in ledger_rows],
        "prediction_files_hidden_from_reviewers": True,
        "metrics_not_computed_before_gold": True,
        "file_hashes": "blind_predictions_file_hashes.csv",
        "file_hashes_sha256": hash_sha,
    }
    (OUT / "private" / "blind_predictions_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"])
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for d in ["predictions", "sanitized_raw_outputs", "private"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    retrieval = [m for m in args.methods if m in {"bm25", "bge", "cross_encoder"}]
    if retrieval:
        run_retrieval_methods(retrieval)
    if "full_cards_llm" in args.methods:
        run_llm_full_cards()
    if "gahel_s" in args.methods:
        run_llm_two_stage()
    if "gahel_g" in args.methods:
        run_gahel_g_from_existing()
    freeze_manifest()
    print(json.dumps({"out_dir": pstr(OUT), "methods": args.methods, "status": "frozen_before_human_gold"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
