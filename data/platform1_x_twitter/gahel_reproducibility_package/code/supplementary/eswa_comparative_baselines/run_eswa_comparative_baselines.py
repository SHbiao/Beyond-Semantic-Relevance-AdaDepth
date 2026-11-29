"""Post-Gold supplementary baseline suite for the frozen GA-HEL Expansion set.

This script never reads Gold during inference. It creates four comparison systems:
flat_open_set_llm, top_down_hierarchical_llm, retrieve_then_reason_llm, and
full_cards_hierarchy_validated. The suite is intentionally labelled post-Gold:
its prompts were specified once in this file and are not an additional blind
prediction snapshot.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


DOWNLOAD = Path("E:/blue_bird/download_data")
BASE = next(DOWNLOAD.rglob("event_cards_expansion_draft"))
QUEUE = BASE / "26_expansion_clean_gold_pool_v1_0" / "candidate_pool" / "locked_clean_gold_candidate_queue_650.csv"
GOLD = BASE / "28_expansion_clean_gold_annotation_v1_0" / "29_expansion_clean_gold_v1_0" / "expansion_clean_gold_v1_0.csv"
EVENTS = BASE / "14_event_card_v3_2_frozen"
BLIND = BASE / "27_blind_predictions_v1_0"
PRIMARY = DOWNLOAD / "gahel_release" / "datasets" / "expansion" / "annotation_reliability" / "primary_reviewer_650_reannotated_v2.csv"
SECONDARY_V3 = next(DOWNLOAD.rglob("secondary_reviewer_200_reannotated_v3_completed.csv"))
OUT = BASE / "37_eswa_comparative_baselines_v1_0"

API_KEY_FILE = DOWNLOAD / "code" / "LLM" / "DeepSeek V4 API.txt"
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
# `deepseek-v4-flash` is the supported successor to the retired `deepseek-chat`
# alias used by the original pre-Gold snapshot.
MODEL_ID = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
TEMPERATURE = 0
TOP_P = 1
MAX_TOKENS = 900
TIMEOUT_SECONDS = 90
MAX_ATTEMPTS = 3
RETRY_SECONDS = [5, 15, 45]
MAX_WORKERS = 8
CORE_LABELS = {"atomic_exact", "episode_only", "storyline_only", "none"}
LINKABLE = {"atomic_exact", "episode_only", "storyline_only"}
METHODS = ["flat_open_set_llm", "top_down_hierarchical_llm", "retrieve_then_reason_llm", "full_cards_hierarchy_validated"]

SYSTEM = """You are a comparison baseline for frozen open-set hierarchical event linking.
Use only the supplied post and frozen Event Cards. Do not browse, use external
knowledge, create IDs, or change the Event Cards. Return only one JSON object."""

CORE_POLICY = """Core task labels are atomic_exact, episode_only, storyline_only, and none.
First apply an event-proposition test: entity mentions alone are not event support.
Use none when no registered Expansion event is supported. Use storyline_only only
when the event chain is supported but no unique Episode is identified. Use
episode_only only with unique Episode evidence but without unique Atomic evidence.
Use atomic_exact only when the post's main proposition includes a participant/object,
a concrete action/result/state, and evidence distinguishing the Atomic from sibling
Atomics. If removing the Atomic fact leaves the main proposition unchanged, do not
assign atomic_exact. For IFT2, explicit booster/first-stage evidence supports
AE33_04A; explicit Ship/upper-stage evidence supports AE33_04B; an explicit loss
with unresolved stage falls back to EP33_02 episode_only. General launch or
hot-staging discussion is not loss evidence.

Return keys: storyline_label, episode_label, atomic_event_label, assignment_level,
confidence, reason. Use the legal matrix: atomic_exact requires all three IDs;
episode_only requires Storyline plus Episode and atomic_event_label=N/A;
storyline_only requires Storyline and N/A lower fields; none requires NONE for all
three fields."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value: object) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "null", "n/a"} else value


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return {row["clean_gold_candidate_id"]: row for line in handle if line.strip() for row in [json.loads(line)]}


def card_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        read_csv(EVENTS / "storylines_v3_2_frozen.csv"),
        read_csv(EVENTS / "episodes_v3_2_frozen.csv"),
        read_csv(EVENTS / "atomic_events_v3_2_frozen.csv"),
    )


def active_atomics(atomics: pd.DataFrame) -> pd.DataFrame:
    return atomics[atomics["retained_as_target"].map(clean).str.lower().eq("true")].copy()


def card_text(storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame, *, flat: bool = False, only_storyline: str = "", only_episode: str = "", atomic_ids: list[str] | None = None) -> str:
    atomics = active_atomics(atomics)
    if only_storyline:
        episodes = episodes[episodes.storyline_id.eq(only_storyline)]
        atomics = atomics[atomics.storyline_id.eq(only_storyline)]
        storylines = storylines[storylines.storyline_id.eq(only_storyline)]
    if only_episode:
        episodes = episodes[episodes.episode_id.eq(only_episode)]
        atomics = atomics[atomics.episode_id.eq(only_episode)]
    if atomic_ids is not None:
        atomics = atomics[atomics.atomic_event_id.isin(atomic_ids)]
    st = storylines.set_index("storyline_id").to_dict("index")
    ep = episodes.set_index("episode_id").to_dict("index")
    lines: list[str] = []
    if not flat:
        lines.append("Storylines:")
        for sid, row in st.items():
            lines.append(f"- {sid}: {row.get('storyline_name','')} | {row.get('description','')} | {row.get('time_span','')}")
        lines.append("Episodes:")
        for eid, row in ep.items():
            lines.append(f"- {eid} ({row.get('storyline_id','')}): {row.get('episode_title','')} | stage={row.get('match_date','')} | boundary={row.get('boundary_note','')}")
    lines.append("Event Cards:" if flat else "Atomic Events:")
    for _, row in atomics.iterrows():
        episode = ep.get(row.episode_id, {})
        story = st.get(row.storyline_id, {})
        lines.append(
            f"- id={row.atomic_event_id}; parent_episode={row.episode_id}; parent_storyline={row.storyline_id}; "
            f"storyline={story.get('storyline_name','')}; episode={episode.get('episode_title','')}; "
            f"event={row.get('canonical_summary','')}; date_or_stage={row.get('canonical_event_date','')}; "
            f"participants={row.get('participants','')}; boundary={row.get('boundary_note','')}"
        )
    return "\n".join(lines)


def prompt(post: dict[str, str], cards: str, instruction: str) -> str:
    return f"""{CORE_POLICY}

{instruction}

Frozen cards:
{cards}

Post:
created_at: {post['created_at']}
media_present: {post['media_present']}
text: {post['text_for_review']}

Return JSON only, without markdown."""


def parse_json(raw: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.I).strip()
    try:
        value = json.loads(cleaned)
        return (value, "") if isinstance(value, dict) else (None, "json_not_object")
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return None, "no_json_object"
        try:
            value = json.loads(match.group(0))
            return (value, "") if isinstance(value, dict) else (None, "json_not_object")
        except Exception as exc:
            return None, f"json_parse_error:{type(exc).__name__}"


def request(api_key: str, user_prompt: str) -> dict[str, Any]:
    start = time.perf_counter()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt}], "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "stream": False}
    error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
            if response.status_code in {429, 500, 502, 503, 504}:
                error = f"HTTP_{response.status_code}"
                time.sleep(RETRY_SECONDS[attempt - 1])
                continue
            response.raise_for_status()
            data = response.json()
            raw = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return {"status": "completed", "raw_response": raw, "attempt_count": attempt, "response_model_id": data.get("model", ""), "latency_seconds": round(time.perf_counter() - start, 3), "usage": usage, "error": ""}
        except Exception as exc:
            error = type(exc).__name__
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_SECONDS[attempt - 1])
    return {"status": "failed", "raw_response": "", "attempt_count": MAX_ATTEMPTS, "response_model_id": "", "latency_seconds": round(time.perf_counter() - start, 3), "usage": {}, "error": error}


def normalize_and_validate(obj: dict[str, Any] | None, storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame) -> tuple[dict[str, str], list[str]]:
    valid_story = set(storylines.storyline_id)
    ep_parent = dict(zip(episodes.episode_id, episodes.storyline_id))
    active = active_atomics(atomics)
    atomic_parent = dict(zip(active.atomic_event_id, zip(active.episode_id, active.storyline_id)))
    if obj is None:
        return {"label": "none", "storyline": "NONE", "episode": "NONE", "atomic": "NONE", "confidence": "low", "reason": "JSON parsing failed."}, ["parse_failure"]
    label = clean(obj.get("assignment_level")).lower()
    sid, eid, aid = clean(obj.get("storyline_label")), clean(obj.get("episode_label")), clean(obj.get("atomic_event_label"))
    confidence = clean(obj.get("confidence")).lower()
    confidence = confidence if confidence in {"high", "medium", "low"} else "low"
    reason = " ".join(clean(obj.get("reason")).split()[:35])
    issues: list[str] = []
    if label == "atomic_exact" and aid in atomic_parent:
        expected_eid, expected_sid = atomic_parent[aid]
        if (eid, sid) != (expected_eid, expected_sid):
            issues.append("atomic_parent_repaired")
        return {"label": label, "storyline": expected_sid, "episode": expected_eid, "atomic": aid, "confidence": confidence, "reason": reason}, issues
    if label == "episode_only" and eid in ep_parent:
        expected_sid = ep_parent[eid]
        if sid != expected_sid or aid not in {"", "N/A"}:
            issues.append("episode_matrix_repaired")
        return {"label": label, "storyline": expected_sid, "episode": eid, "atomic": "N/A", "confidence": confidence, "reason": reason}, issues
    if label == "storyline_only" and sid in valid_story:
        if eid not in {"", "N/A"} or aid not in {"", "N/A"}:
            issues.append("storyline_matrix_repaired")
        return {"label": label, "storyline": sid, "episode": "N/A", "atomic": "N/A", "confidence": confidence, "reason": reason}, issues
    if label == "none":
        return {"label": "none", "storyline": "NONE", "episode": "NONE", "atomic": "NONE", "confidence": confidence, "reason": reason}, issues
    # A non-legal raw output has no defensible registry path; reject conservatively.
    issues.append("invalid_or_illegal_output_to_none")
    return {"label": "none", "storyline": "NONE", "episode": "NONE", "atomic": "NONE", "confidence": confidence, "reason": reason}, issues


def raw_record(method: str, row: pd.Series, system_prompt: str, user_prompt: str, response: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "clean_gold_candidate_id": row.clean_gold_candidate_id,
        "tweet_id": row.tweet_id,
        "method": method,
        "response_model_id": response["response_model_id"],
        "raw_response": response["raw_response"],
        "raw_response_hash": sha256_text(response["raw_response"]),
        "execution_status": response["status"],
        "attempt_count": response["attempt_count"],
        "latency_seconds": response["latency_seconds"],
        "usage": response["usage"],
        "error": response["error"],
        "request_config_hash": sha256_text(json.dumps({"model": MODEL_ID, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "system": system_prompt}, sort_keys=True)),
        "prompt_hash": sha256_text(system_prompt + "\n" + user_prompt),
        "estimated_input_tokens": math.ceil((len(system_prompt) + len(user_prompt)) / 4),
        "extra": extra or {},
        "execution_timestamp": now(),
    }


def call_stage(method: str, rows: pd.DataFrame, make_prompt, raw_path: Path, extra_by_id: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    all_prior = read_jsonl(raw_path)
    # Retain failed request records for auditability but retry them in a later run.
    prior = {cid: row for cid, row in all_prior.items() if row.get("execution_status") == "completed"}
    pending = [row for _, row in rows.iterrows() if row.clean_gold_candidate_id not in prior]
    if not pending:
        return prior
    api_key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("DeepSeek API key file is empty")
    def work(row: pd.Series) -> dict[str, Any]:
        user = make_prompt(row)
        response = request(api_key, user)
        return raw_record(method, row, SYSTEM, user, response, (extra_by_id or {}).get(row.clean_gold_candidate_id))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(work, row) for row in pending]
        for future in as_completed(futures):
            record = future.result()
            append_jsonl(raw_path, record)
            print(f"{method}: {record['clean_gold_candidate_id']} {record['execution_status']}", flush=True)
    return read_jsonl(raw_path)


def convert_records(method: str, queue: pd.DataFrame, raw: dict[str, dict[str, Any]], storylines: pd.DataFrame, episodes: pd.DataFrame, atomics: pd.DataFrame, stage_info: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, queue_row in queue.iterrows():
        cid = queue_row.clean_gold_candidate_id
        record = raw[cid]
        obj, parse_error = parse_json(record["raw_response"])
        pred, repair = normalize_and_validate(obj, storylines, episodes, atomics)
        rows.append({
            "clean_gold_candidate_id": cid, "tweet_id": queue_row.tweet_id, "method_name": method,
            "predicted_label": pred["label"], "predicted_storyline_ids": pred["storyline"], "predicted_episode_ids": pred["episode"], "predicted_atomic_ids": pred["atomic"],
            "raw_score": "", "structured_output": json.dumps({"prediction": pred, "validator_repairs": repair, "stage_info": (stage_info or {}).get(cid, {})}, ensure_ascii=False),
            "execution_status": "completed_post_gold" if record["execution_status"] == "completed" else "failed_post_gold",
            "attempt_count": record["attempt_count"], "request_config_hash": record["request_config_hash"], "prompt_hash": record["prompt_hash"], "raw_response_hash": record["raw_response_hash"], "parse_error": parse_error or record["error"], "execution_timestamp": record["execution_timestamp"],
        })
    return rows


def run_flat(queue: pd.DataFrame, st: pd.DataFrame, ep: pd.DataFrame, at: pd.DataFrame) -> None:
    cards = card_text(st, ep, at, flat=True)
    raw = call_stage("flat_open_set_llm", queue, lambda row: prompt(row, cards, "Treat the cards as a flat candidate inventory. Do not use an explicit staged routing procedure; choose the single legal core-task output directly."), OUT / "raw" / "flat_open_set_llm.jsonl")
    write_csv(OUT / "predictions" / "flat_open_set_llm_predictions_650.csv", convert_records("flat_open_set_llm", queue, raw, st, ep, at))


def run_retrieve_then_reason(queue: pd.DataFrame, st: pd.DataFrame, ep: pd.DataFrame, at: pd.DataFrame) -> None:
    scores = np.load(BLIND / "private" / "bm25_scores_650.npy")
    active = active_atomics(at).reset_index(drop=True)
    if scores.shape != (len(queue), len(active)):
        raise RuntimeError(f"Frozen BM25 score shape {scores.shape} does not match queue/cards {(len(queue), len(active))}")
    candidate_map: dict[str, list[str]] = {}
    for index, row in queue.reset_index(drop=True).iterrows():
        top = np.argsort(-scores[index])[:5]
        candidate_map[row.clean_gold_candidate_id] = active.iloc[top].atomic_event_id.tolist()
    raw = call_stage("retrieve_then_reason_llm", queue, lambda row: prompt(row, card_text(st, ep, at, atomic_ids=candidate_map[row.clean_gold_candidate_id]), "Reason only over the five supplied retrieval candidates, while retaining the option to return none, storyline_only, or an Episode parent when no candidate has sufficient Atomic evidence."), OUT / "raw" / "retrieve_then_reason_llm.jsonl", {cid: {"retrieval_candidate_ids": ids} for cid, ids in candidate_map.items()})
    write_csv(OUT / "predictions" / "retrieve_then_reason_llm_predictions_650.csv", convert_records("retrieve_then_reason_llm", queue, raw, st, ep, at))


def run_top_down(queue: pd.DataFrame, st: pd.DataFrame, ep: pd.DataFrame, at: pd.DataFrame) -> None:
    stage1_cards = card_text(st, ep.iloc[0:0], at.iloc[0:0])
    raw1 = call_stage("top_down_stage1_scope_storyline", queue, lambda row: f"""Decide only whether the post supports the frozen registry and, if so, choose one Storyline. Do not select Episodes or Atomics. Return JSON keys in_scope, storyline_label, confidence, reason.\n\nStoryline cards:\n{stage1_cards}\n\nPost:\ncreated_at: {row.created_at}\nmedia_present: {row.media_present}\ntext: {row.text_for_review}""", OUT / "raw" / "top_down_stage1_scope_storyline.jsonl")
    stage1: dict[str, dict[str, Any]] = {}
    for cid, record in raw1.items():
        obj, _ = parse_json(record["raw_response"])
        inscope = obj.get("in_scope") if isinstance(obj, dict) else False
        inscope = inscope is True or str(inscope).lower() in {"true", "in_scope", "yes", "1"}
        sid = clean(obj.get("storyline_label")) if isinstance(obj, dict) else ""
        stage1[cid] = {"in_scope": inscope, "storyline": sid if sid in set(st.storyline_id) else "", "raw": obj or {}}
    stage2_rows = queue[queue.clean_gold_candidate_id.map(lambda cid: stage1[cid]["in_scope"] and bool(stage1[cid]["storyline"]))].copy()
    raw2 = call_stage("top_down_stage2_episode", stage2_rows, lambda row: f"""For the supplied Storyline, select one uniquely supported Episode or return N/A. Do not select an Atomic Event. Return JSON keys episode_label, confidence, reason.\n\n{card_text(st, ep, at.iloc[0:0], only_storyline=stage1[row.clean_gold_candidate_id]['storyline'])}\n\nPost:\ncreated_at: {row.created_at}\nmedia_present: {row.media_present}\ntext: {row.text_for_review}""", OUT / "raw" / "top_down_stage2_episode.jsonl")
    stage2: dict[str, dict[str, Any]] = {}
    for cid, record in raw2.items():
        obj, _ = parse_json(record["raw_response"])
        eid = clean(obj.get("episode_label")) if isinstance(obj, dict) else ""
        sid = stage1[cid]["storyline"]
        stage2[cid] = {"episode": eid if eid in set(ep[ep.storyline_id.eq(sid)].episode_id) else "", "raw": obj or {}}
    stage3_rows = queue[queue.clean_gold_candidate_id.map(lambda cid: cid in stage2 and bool(stage2[cid]["episode"]))].copy()
    raw3 = call_stage("top_down_stage3_atomic", stage3_rows, lambda row: f"""For the supplied Episode, decide whether exactly one Atomic Event is the main proposition. Return JSON keys atomic_event_label, confidence, reason. Return N/A when the Episode is supported but no sibling-distinguishing Atomic evidence is present.\n\n{card_text(st, ep, at, only_episode=stage2[row.clean_gold_candidate_id]['episode'])}\n\nPost:\ncreated_at: {row.created_at}\nmedia_present: {row.media_present}\ntext: {row.text_for_review}""", OUT / "raw" / "top_down_stage3_atomic.jsonl")
    active_parent = dict(zip(active_atomics(at).atomic_event_id, zip(active_atomics(at).episode_id, active_atomics(at).storyline_id)))
    rows = []
    for _, q in queue.iterrows():
        cid = q.clean_gold_candidate_id
        info = {"stage1": stage1.get(cid, {}), "stage2": stage2.get(cid, {})}
        if not stage1.get(cid, {}).get("in_scope") or not stage1.get(cid, {}).get("storyline"):
            pred = {"label": "none", "storyline": "NONE", "episode": "NONE", "atomic": "NONE"}
        elif not stage2.get(cid, {}).get("episode"):
            pred = {"label": "storyline_only", "storyline": stage1[cid]["storyline"], "episode": "N/A", "atomic": "N/A"}
        else:
            rr = raw3.get(cid, {})
            obj, parse_error = parse_json(rr.get("raw_response", ""))
            aid = clean(obj.get("atomic_event_label")) if isinstance(obj, dict) else ""
            if aid in active_parent and active_parent[aid][0] == stage2[cid]["episode"]:
                pred = {"label": "atomic_exact", "storyline": active_parent[aid][1], "episode": active_parent[aid][0], "atomic": aid}
            else:
                pred = {"label": "episode_only", "storyline": stage1[cid]["storyline"], "episode": stage2[cid]["episode"], "atomic": "N/A"}
            info["stage3"] = obj or {}; info["stage3_parse_error"] = parse_error
        combined = {"status": "completed", "attempt_count": sum(int(raw.get(cid, {}).get("attempt_count", 0)) for raw in [raw1, raw2, raw3]), "request_config_hash": sha256_text(json.dumps(info, sort_keys=True)), "prompt_hash": "staged", "raw_response_hash": sha256_text(json.dumps(info, sort_keys=True)), "execution_timestamp": now(), "error": ""}
        rows.append({"clean_gold_candidate_id": cid, "tweet_id": q.tweet_id, "method_name": "top_down_hierarchical_llm", "predicted_label": pred["label"], "predicted_storyline_ids": pred["storyline"], "predicted_episode_ids": pred["episode"], "predicted_atomic_ids": pred["atomic"], "raw_score": "", "structured_output": json.dumps({"prediction": pred, "stage_info": info}, ensure_ascii=False), "execution_status": "completed_post_gold", "attempt_count": combined["attempt_count"], "request_config_hash": combined["request_config_hash"], "prompt_hash": combined["prompt_hash"], "raw_response_hash": combined["raw_response_hash"], "parse_error": "", "execution_timestamp": combined["execution_timestamp"]})
    write_csv(OUT / "predictions" / "top_down_hierarchical_llm_predictions_650.csv", rows)


def run_full_validator(queue: pd.DataFrame, st: pd.DataFrame, ep: pd.DataFrame, at: pd.DataFrame) -> None:
    old = read_csv(BLIND / "predictions" / "full_cards_llm_predictions_650.csv").set_index("clean_gold_candidate_id")
    rows = []
    for _, q in queue.iterrows():
        source = old.loc[q.clean_gold_candidate_id]
        obj = {"assignment_level": source.predicted_label, "storyline_label": source.predicted_storyline_ids, "episode_label": source.predicted_episode_ids, "atomic_event_label": source.predicted_atomic_ids, "confidence": "medium", "reason": "Applied deterministic hierarchy validator to frozen Full Cards output."}
        pred, repairs = normalize_and_validate(obj, st, ep, at)
        rows.append({"clean_gold_candidate_id": q.clean_gold_candidate_id, "tweet_id": q.tweet_id, "method_name": "full_cards_hierarchy_validated", "predicted_label": pred["label"], "predicted_storyline_ids": pred["storyline"], "predicted_episode_ids": pred["episode"], "predicted_atomic_ids": pred["atomic"], "raw_score": source.raw_score, "structured_output": json.dumps({"prediction": pred, "validator_repairs": repairs, "source_prediction_file": str(BLIND / 'predictions' / 'full_cards_llm_predictions_650.csv')}, ensure_ascii=False), "execution_status": "derived_from_frozen_pre_gold_full_cards", "attempt_count": 0, "request_config_hash": sha256_text("deterministic_hierarchy_validator_v1"), "prompt_hash": source.prompt_hash, "raw_response_hash": source.raw_response_hash, "parse_error": source.parse_error, "execution_timestamp": now()})
    write_csv(OUT / "predictions" / "full_cards_hierarchy_validated_predictions_650.csv", rows)


def f1(y_true: list[str], y_pred: list[str], label: str) -> float | None:
    if not y_true:
        return None
    tp = sum(t == label and p == label for t, p in zip(y_true, y_pred)); fp = sum(t != label and p == label for t, p in zip(y_true, y_pred)); fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
    return 0.0 if not (2 * tp + fp + fn) else 2 * tp / (2 * tp + fp + fn)


def hem(row: pd.Series) -> bool:
    if row.gold_label != row.predicted_label:
        return False
    if row.gold_label == "none":
        return True
    if row.gold_storyline_id != row.predicted_storyline_ids:
        return False
    if row.gold_label in {"episode_only", "atomic_exact"} and row.gold_episode_id != row.predicted_episode_ids:
        return False
    return row.gold_label != "atomic_exact" or row.gold_atomic_id == row.predicted_atomic_ids


def metrics(frame: pd.DataFrame, method: str, split: str) -> dict[str, Any]:
    if frame.empty:
        return {"method": method, "split": split, "n": 0, "HEM": "NA", "assignment_macro_f1": "NA", "none_f1": "NA", "linkable_f1": "NA", "storyline_acc": "NA", "episode_acc": "NA", "atomic_acc": "NA"}
    yt, yp = frame.gold_label.tolist(), frame.predicted_label.tolist()
    link_t = [x != "none" for x in yt]; link_p = [x != "none" for x in yp]
    labels = ["atomic_exact", "episode_only", "storyline_only", "none"]
    linkable = frame[frame.gold_label != "none"]
    episodic = frame[frame.gold_label.isin(["atomic_exact", "episode_only"])]
    atomic = frame[frame.gold_label.eq("atomic_exact")]
    return {"method": method, "split": split, "n": len(frame), "HEM": round(float(frame.apply(hem, axis=1).mean()), 4), "assignment_macro_f1": round(sum(f1(yt, yp, x) or 0 for x in labels) / 4, 4), "none_f1": round(f1(yt, yp, "none") or 0, 4), "linkable_f1": round(f1(["linkable" if x else "none" for x in link_t], ["linkable" if x else "none" for x in link_p], "linkable") or 0, 4), "storyline_acc": round(float((linkable.gold_storyline_id == linkable.predicted_storyline_ids).mean()), 4) if len(linkable) else "NA", "episode_acc": round(float((episodic.gold_episode_id == episodic.predicted_episode_ids).mean()), 4) if len(episodic) else "NA", "atomic_acc": round(float((atomic.gold_atomic_id == atomic.predicted_atomic_ids).mean()), 4) if len(atomic) else "NA"}


def evaluate() -> None:
    gold = read_csv(GOLD)
    primary = read_csv(PRIMARY).set_index("clean_gold_id")
    secondary = read_csv(SECONDARY_V3).set_index("clean_gold_id")
    common = sorted(set(primary.index) & set(secondary.index))
    consensus_ids, disagreement_ids, epi_atomic_ids = set(), set(), set()
    for cid in common:
        a, b = primary.loc[cid], secondary.loc[cid]
        a_path = tuple(a[x] for x in ["gold_eligibility", "reviewer_label", "selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids"])
        b_path = tuple(b[x] for x in ["gold_eligibility", "reviewer_label", "selected_storyline_ids", "selected_episode_ids", "selected_atomic_ids"])
        if a_path == b_path: consensus_ids.add(cid)
        else: disagreement_ids.add(cid)
        if {a.reviewer_label, b.reviewer_label} == {"atomic_exact", "episode_only"}: epi_atomic_ids.add(cid)
    gold["source_group"] = np.where(gold.is_hard_pool_source.astype(str).str.lower().isin(["true", "1"]), "HARD_POOL", gold.pool_storyline_id)
    public_to_candidate = dict(zip(gold.public_clean_gold_id, gold.clean_gold_candidate_id))
    consensus_candidate_ids = {public_to_candidate[cid] for cid in consensus_ids if cid in public_to_candidate}
    disagreement_candidate_ids = {public_to_candidate[cid] for cid in disagreement_ids if cid in public_to_candidate}
    epi_atomic_candidate_ids = {public_to_candidate[cid] for cid in epi_atomic_ids if cid in public_to_candidate}
    groups = {"full_expansion": set(gold.clean_gold_candidate_id), "expert_consensus_v3": consensus_candidate_ids, "expert_disagreement_v3": disagreement_candidate_ids, "episode_atomic_disagreement_v3": epi_atomic_candidate_ids}
    groups.update({f"source_{name}": set(gold[gold.source_group.eq(name)].clean_gold_candidate_id) for name in sorted(gold.source_group.unique())})
    all_metrics: list[dict[str, Any]] = []
    available_methods = [method for method in METHODS if (OUT / "predictions" / f"{method}_predictions_650.csv").exists()]
    if not available_methods:
        raise RuntimeError("No additional-baseline prediction files are available for evaluation")
    for method in available_methods:
        pred = read_csv(OUT / "predictions" / f"{method}_predictions_650.csv")
        joined = gold.merge(pred, on=["clean_gold_candidate_id", "tweet_id"], how="left")
        if joined.predicted_label.isna().any():
            raise RuntimeError(f"{method} has missing predictions for Gold")
        joined.to_csv(OUT / "evaluation" / f"{method}_joined_gold.csv", index=False, encoding="utf-8-sig")
        for group, ids in groups.items():
            all_metrics.append(metrics(joined[joined.clean_gold_candidate_id.isin(ids)].copy(), method, group))
    write_csv(OUT / "evaluation" / "additional_baseline_metrics.csv", all_metrics)
    report = {"version": "eswa_additional_baselines_v1.0", "status": "evaluated_post_gold", "gold_dependency": str(GOLD), "methods": available_methods, "subsets": {name: len(ids) for name, ids in groups.items()}, "metrics_file": "evaluation/additional_baseline_metrics.csv", "note": "These baselines were specified and executed after Expansion Gold freeze and must be reported as supplementary post-Gold comparisons, not as pre-Gold blind predictions."}
    (OUT / "evaluation" / "additional_baseline_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def manifest() -> None:
    files = []
    for file in sorted(path for path in OUT.rglob("*") if path.is_file() and path.name != "file_hashes.csv"):
        files.append({"relative_path": str(file.relative_to(OUT)).replace("\\", "/"), "sha256": sha256_file(file), "bytes": file.stat().st_size})
    write_csv(OUT / "file_hashes.csv", files)
    data = {"version": "eswa_additional_baselines_v1.0", "status": "complete" if all((OUT / "predictions" / f"{m}_predictions_650.csv").exists() for m in METHODS) else "incomplete", "inference_does_not_read_gold": True, "execution_timing": "post_expansion_gold_freeze", "methods": METHODS, "runtime": {"provider": "DeepSeek", "endpoint": API_URL, "requested_model_id": MODEL_ID, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "timeout_seconds": TIMEOUT_SECONDS, "max_attempts": MAX_ATTEMPTS, "max_workers": MAX_WORKERS}, "input_hashes": {"queue": sha256_file(QUEUE), "event_cards_storylines": sha256_file(EVENTS / "storylines_v3_2_frozen.csv"), "event_cards_episodes": sha256_file(EVENTS / "episodes_v3_2_frozen.csv"), "event_cards_atomics": sha256_file(EVENTS / "atomic_events_v3_2_frozen.csv")}, "file_hashes": "file_hashes.csv"}
    (OUT / "experiment_manifest.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    for directory in [OUT / "raw", OUT / "predictions", OUT / "evaluation", OUT / "logs"]:
        directory.mkdir(parents=True, exist_ok=True)
    queue = read_csv(QUEUE); st, ep, at = card_data()
    if "flat_open_set_llm" in args.methods: run_flat(queue, st, ep, at)
    if "retrieve_then_reason_llm" in args.methods: run_retrieve_then_reason(queue, st, ep, at)
    if "top_down_hierarchical_llm" in args.methods: run_top_down(queue, st, ep, at)
    if "full_cards_hierarchy_validated" in args.methods: run_full_validator(queue, st, ep, at)
    if args.evaluate: evaluate()
    manifest()


if __name__ == "__main__":
    main()
