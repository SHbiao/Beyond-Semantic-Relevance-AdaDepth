from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sklearn.metrics import f1_score

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import ASSIGNMENT_LABELS, load_benchmark_data


DATASET_ROOT = Path("E:/blue_bird/download_data") / "理论测试集"
CODE_ROOT = Path("E:/blue_bird/download_data/code")
LLM_ROOT = CODE_ROOT / "LLM"
API_KEY_FILE = LLM_ROOT / "DeepSeek V4 API.txt"
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
TEMPERATURE = 0
TIMEOUT_SECONDS = 90
MAX_RETRIES = 5

ALLOWED_ASSIGNMENTS = set(ASSIGNMENT_LABELS) | {"ambiguous"}
ALLOWED_FACTUALITY = {"consistent", "conflicting", "unclear", "not_applicable"}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}
SYSTEM_PROMPT = """You are an adjudication baseline for a frozen hierarchical event-linking dataset.
You must not browse, infer external facts, create Event IDs, or modify Event Cards.
Use only the post text, created_at, media_present, the provided Event Cards, and policy v0.4.
The task links a post to its main event anchor, not every event mentioned.
Return only one JSON object with these keys:
storyline_label, episode_label, atomic_event_label, assignment_level, factuality_flag, confidence, reason.
The reason must be one short sentence.
"""

POLICY_TEXT = """Policy v0.4:
1. If an Atomic Event is the central narrative, evaluation, dispute, or factual claim, assign atomic_exact.
2. If an Atomic Event is only background for celebration, tactical analysis, social reaction, later consequence, or broad discussion, assign episode_only.
3. Assign multi_event only when two or more Event Card events are parallel main propositions.
4. Hat-tricks, penalty shootouts, comebacks, final qualification, and whole-match recaps default to episode_only unless one specific Atomic Event is central.
5. 2026 final predictions, injuries, pre-final discourse, or future-facing claims after the frozen July 15 semifinal are out of scope and should be none.
6. Dates, hashtags, or team names alone are insufficient to assign an Episode.

Label matrix:
atomic_exact -> specific Storyline ID, specific Episode ID, specific Atomic Event ID
episode_only -> specific Storyline ID, specific Episode ID, atomic_event_label=N/A
storyline_only -> specific Storyline ID, episode_label=N/A, atomic_event_label=N/A
multi_event -> common Storyline ID or MULTI_EVENT, common Episode ID or MULTI_EVENT, atomic_event_label=MULTI_EVENT
none -> storyline_label=NONE, episode_label=NONE, atomic_event_label=NONE
ambiguous -> known upper ID or AMBIGUOUS; lower labels AMBIGUOUS or N/A
"""

POLICY_VARIANTS = {
    "full": POLICY_TEXT,
    "wo_anchor": """Policy v0.4 ablation without main-event-anchor rules:
3. Assign multi_event only when two or more Event Card events are parallel main propositions.
5. 2026 final predictions, injuries, pre-final discourse, or future-facing claims after the frozen July 15 semifinal are out of scope and should be none.
6. Dates, hashtags, or team names alone are insufficient to assign an Episode.

Label matrix:
atomic_exact -> specific Storyline ID, specific Episode ID, specific Atomic Event ID
episode_only -> specific Storyline ID, specific Episode ID, atomic_event_label=N/A
storyline_only -> specific Storyline ID, episode_label=N/A, atomic_event_label=N/A
multi_event -> common Storyline ID or MULTI_EVENT, common Episode ID or MULTI_EVENT, atomic_event_label=MULTI_EVENT
none -> storyline_label=NONE, episode_label=NONE, atomic_event_label=NONE
ambiguous -> known upper ID or AMBIGUOUS; lower labels AMBIGUOUS or N/A
""",
    "wo_open_set": """Policy v0.4 ablation without explicit open-set/NONE scope rule:
1. If an Atomic Event is the central narrative, evaluation, dispute, or factual claim, assign atomic_exact.
2. If an Atomic Event is only background for celebration, tactical analysis, social reaction, later consequence, or broad discussion, assign episode_only.
3. Assign multi_event only when two or more Event Card events are parallel main propositions.
4. Hat-tricks, penalty shootouts, comebacks, final qualification, and whole-match recaps default to episode_only unless one specific Atomic Event is central.
6. Dates, hashtags, or team names alone are insufficient to assign an Episode.

Label matrix:
atomic_exact -> specific Storyline ID, specific Episode ID, specific Atomic Event ID
episode_only -> specific Storyline ID, specific Episode ID, atomic_event_label=N/A
storyline_only -> specific Storyline ID, episode_label=N/A, atomic_event_label=N/A
multi_event -> common Storyline ID or MULTI_EVENT, common Episode ID or MULTI_EVENT, atomic_event_label=MULTI_EVENT
ambiguous -> known upper ID or AMBIGUOUS; lower labels AMBIGUOUS or N/A
""",
    "wo_hierarchy": """Policy v0.4 ablation without hierarchy label matrix:
1. If an Atomic Event is the central narrative, evaluation, dispute, or factual claim, assign atomic_exact.
2. If an Atomic Event is only background for celebration, tactical analysis, social reaction, later consequence, or broad discussion, assign episode_only.
3. Assign multi_event only when two or more Event Card events are parallel main propositions.
4. Hat-tricks, penalty shootouts, comebacks, final qualification, and whole-match recaps default to episode_only unless one specific Atomic Event is central.
5. 2026 final predictions, injuries, pre-final discourse, or future-facing claims after the frozen July 15 semifinal are out of scope and should be none.
6. Dates, hashtags, or team names alone are insufficient to assign an Episode.
""",
    "wo_multi_event": """Policy v0.4 ablation without multi-event rule:
1. If an Atomic Event is the central narrative, evaluation, dispute, or factual claim, assign atomic_exact.
2. If an Atomic Event is only background for celebration, tactical analysis, social reaction, later consequence, or broad discussion, assign episode_only.
4. Hat-tricks, penalty shootouts, comebacks, final qualification, and whole-match recaps default to episode_only unless one specific Atomic Event is central.
5. 2026 final predictions, injuries, pre-final discourse, or future-facing claims after the frozen July 15 semifinal are out of scope and should be none.
6. Dates, hashtags, or team names alone are insufficient to assign an Episode.

Label matrix:
atomic_exact -> specific Storyline ID, specific Episode ID, specific Atomic Event ID
episode_only -> specific Storyline ID, specific Episode ID, atomic_event_label=N/A
storyline_only -> specific Storyline ID, episode_label=N/A, atomic_event_label=N/A
none -> storyline_label=NONE, episode_label=NONE, atomic_event_label=NONE
ambiguous -> known upper ID or AMBIGUOUS; lower labels AMBIGUOUS or N/A
""",
}


def validate_label(row: dict[str, str], story_ids: set[str], episodes: dict[str, dict], atomics: dict[str, dict]) -> list[str]:
    sid = row["storyline_label"]
    eid = row["episode_label"]
    aid = row["atomic_event_label"]
    level = row["assignment_level"]
    errors: list[str] = []
    if level == "atomic_exact":
        if aid not in atomics:
            errors.append("invalid_atomic")
        else:
            a = atomics[aid]
            if eid != a["episode_id"]:
                errors.append("atomic_episode_mismatch")
            if sid != a["storyline_id"]:
                errors.append("atomic_storyline_mismatch")
    elif level == "episode_only":
        if sid not in story_ids:
            errors.append("invalid_storyline")
        if eid not in episodes:
            errors.append("invalid_episode")
        elif episodes[eid]["storyline_id"] != sid:
            errors.append("episode_storyline_mismatch")
        if aid != "N/A":
            errors.append("episode_only_atomic_not_na")
    elif level == "storyline_only":
        if sid not in story_ids:
            errors.append("invalid_storyline")
        if eid != "N/A" or aid != "N/A":
            errors.append("storyline_only_lower_not_na")
    elif level == "none":
        if (sid, eid, aid) != ("NONE", "NONE", "NONE"):
            errors.append("none_matrix_invalid")
    elif level == "multi_event":
        if aid != "MULTI_EVENT":
            errors.append("multi_atomic_invalid")
        if sid != "MULTI_EVENT" and sid not in story_ids:
            errors.append("multi_story_invalid")
        if eid != "MULTI_EVENT":
            if eid not in episodes:
                errors.append("multi_episode_invalid")
            elif sid in story_ids and episodes[eid]["storyline_id"] != sid:
                errors.append("multi_episode_storyline_mismatch")
    elif level == "ambiguous":
        if sid not in story_ids | {"AMBIGUOUS"}:
            errors.append("ambiguous_story_invalid")
        if eid not in {"AMBIGUOUS", "N/A"}:
            errors.append("ambiguous_episode_invalid")
        if aid not in {"AMBIGUOUS", "N/A"}:
            errors.append("ambiguous_atomic_invalid")
    else:
        errors.append("invalid_assignment_level")
    return errors


def read_api_key() -> str:
    key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise RuntimeError(f"API key file is empty: {API_KEY_FILE}")
    return key


def compact_cards(data, candidate_ids: list[str] | None = None) -> str:
    st = data.storylines.set_index("storyline_id").to_dict("index")
    ep = data.episodes.set_index("episode_id").to_dict("index")
    atomics = data.atomics.copy()
    if candidate_ids is not None:
        order = {aid: i for i, aid in enumerate(candidate_ids)}
        atomics = atomics[atomics["atomic_event_id"].isin(candidate_ids)].copy()
        atomics["_order"] = atomics["atomic_event_id"].map(order)
        atomics = atomics.sort_values("_order")
    lines = ["Storylines:"]
    for sid, row in st.items():
        lines.append(f"- {sid}: {row.get('storyline_name','')} | {row.get('description','')} | {row.get('time_span','')}")
    lines.append("\nEpisodes:")
    for _, row in data.episodes.iterrows():
        if candidate_ids is not None:
            cand_eps = set(atomics["episode_id"])
            if row["episode_id"] not in cand_eps:
                continue
        lines.append(
            f"- {row['episode_id']} ({row['storyline_id']}): {row['episode_title']} | date={row['match_date']} | result={row['result']} | boundary={row['boundary_note']}"
        )
    lines.append("\nAtomic Events:")
    for _, row in atomics.iterrows():
        lines.append(
            f"- {row['atomic_event_id']} ({row['episode_id']} / {row['storyline_id']}): "
            f"type={row['event_type']}; time={row['event_time']}; summary={row['canonical_summary']}; "
            f"participants={row['participants']}; result_state={row['result_state']}"
        )
    return "\n".join(lines)


def compact_global_hierarchy_local_atomics(data, candidate_ids: list[str]) -> str:
    st = data.storylines.set_index("storyline_id").to_dict("index")
    atomics = data.atomics.copy()
    order = {aid: i for i, aid in enumerate(candidate_ids)}
    atomics = atomics[atomics["atomic_event_id"].isin(candidate_ids)].copy()
    atomics["_order"] = atomics["atomic_event_id"].map(order)
    atomics = atomics.sort_values("_order")
    lines = ["Storylines:"]
    for sid, row in st.items():
        lines.append(f"- {sid}: {row.get('storyline_name','')} | {row.get('description','')} | {row.get('time_span','')}")
    lines.append("\nEpisodes:")
    for _, row in data.episodes.iterrows():
        lines.append(
            f"- {row['episode_id']} ({row['storyline_id']}): {row['episode_title']} | date={row['match_date']} | result={row['result']} | boundary={row['boundary_note']}"
        )
    lines.append("\nLocal BM25 Top-5 Atomic Candidates:")
    for _, row in atomics.iterrows():
        lines.append(
            f"- {row['atomic_event_id']} ({row['episode_id']} / {row['storyline_id']}): "
            f"type={row['event_type']}; time={row['event_time']}; summary={row['canonical_summary']}; "
            f"participants={row['participants']}; result_state={row['result_state']}"
        )
    return "\n".join(lines)


def build_prompt(post: dict[str, Any], cards_text: str, mode: str, policy_text: str | None = None) -> str:
    return f"""{policy_text or POLICY_TEXT}

Available frozen Event Cards:
{cards_text}

Decision mode: {mode}

Post:
sample_id: {post['sample_id']}
created_at: {post['created_at']}
media_present: {post['media_present']}
text:
{post['text']}

Return only JSON. Do not wrap in markdown.
"""


def call_deepseek(api_key: str, prompt: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": TEMPERATURE,
        "stream": False,
    }
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
                time.sleep(min(60, 2 ** attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"DeepSeek call failed after retries: {last_error}")


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        value = json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return None, "no_json_object"
        try:
            value = json.loads(match.group(0))
        except Exception as exc:
            return None, f"json_parse_error:{exc}"
    if not isinstance(value, dict):
        return None, "json_not_object"
    return value, None


def normalize_prediction(obj: dict[str, Any] | None) -> dict[str, str]:
    if obj is None:
        return {
            "storyline_label": "NONE",
            "episode_label": "NONE",
            "atomic_event_label": "NONE",
            "assignment_level": "none",
            "factuality_flag": "unclear",
            "confidence": "low",
            "reason": "JSON parsing failed.",
        }
    out = {k: str(obj.get(k, "")).strip() for k in [
        "storyline_label", "episode_label", "atomic_event_label", "assignment_level",
        "factuality_flag", "confidence", "reason",
    ]}
    out["assignment_level"] = out["assignment_level"].lower()
    out["factuality_flag"] = out["factuality_flag"].lower()
    out["confidence"] = out["confidence"].lower()
    for key in ["storyline_label", "episode_label", "atomic_event_label"]:
        if out[key].upper() in {"N/A", "NONE", "MULTI_EVENT", "AMBIGUOUS"}:
            out[key] = out[key].upper()
    if out["assignment_level"] not in ALLOWED_ASSIGNMENTS:
        out["assignment_level"] = "none"
        out["storyline_label"] = "NONE"
        out["episode_label"] = "NONE"
        out["atomic_event_label"] = "NONE"
    if out["factuality_flag"] not in ALLOWED_FACTUALITY:
        out["factuality_flag"] = "unclear"
    if out["confidence"] not in ALLOWED_CONFIDENCE:
        out["confidence"] = "low"
    if len(out["reason"].split()) > 35:
        out["reason"] = " ".join(out["reason"].split()[:35])
    return out


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["sample_id"])
    return done


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_and_convert(raw_rows: list[dict[str, Any]], output_dir: Path, mode_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = load_benchmark_data(DATASET_ROOT)
    story_ids = set(data.storylines["storyline_id"])
    episodes = data.episodes.set_index("episode_id").to_dict("index")
    atomics = data.atomics.set_index("atomic_event_id").to_dict("index")

    rows = []
    parse_failures = 0
    invalid_ids = 0
    matrix_violations = 0
    repaired_matrix_count = 0
    for raw in raw_rows:
        pred = raw["prediction"]
        parse_ok = bool(raw.get("parse_ok", False))
        if not parse_ok:
            parse_failures += 1
        original_label = {
            "storyline_label": pred["storyline_label"],
            "episode_label": pred["episode_label"],
            "atomic_event_label": pred["atomic_event_label"],
            "assignment_level": pred["assignment_level"],
        }
        raw_errors = validate_label(original_label, story_ids, episodes, atomics)
        if raw_errors:
            matrix_violations += 1
            if any(e.startswith("invalid_") or e.endswith("_invalid") and not e.endswith("matrix_invalid") for e in raw_errors):
                invalid_ids += 1

        repaired = dict(original_label)
        if repaired["assignment_level"] == "none":
            repaired.update({"storyline_label": "NONE", "episode_label": "NONE", "atomic_event_label": "NONE"})
        elif repaired["assignment_level"] == "episode_only":
            repaired["atomic_event_label"] = "N/A"
        elif repaired["assignment_level"] == "storyline_only":
            repaired["episode_label"] = "N/A"
            repaired["atomic_event_label"] = "N/A"
        elif repaired["assignment_level"] == "multi_event":
            repaired["atomic_event_label"] = "MULTI_EVENT"
        if repaired != original_label:
            repaired_matrix_count += 1

        converted = {
            "sample_id": raw["sample_id"],
            "pred_storyline_label": repaired["storyline_label"],
            "pred_episode_label": repaired["episode_label"],
            "pred_atomic_event_label": repaired["atomic_event_label"],
            "pred_assignment_level": repaired["assignment_level"],
            "pred_factuality_flag": pred["factuality_flag"],
            "confidence": pred["confidence"],
            "reason": pred["reason"],
            "parse_ok": parse_ok,
            "raw_error": raw.get("parse_error", ""),
            "raw_validation_errors": ";".join(raw_errors),
            "raw_response": raw.get("raw_response", ""),
        }
        gold_like = {
            "storyline_label": converted["pred_storyline_label"],
            "episode_label": converted["pred_episode_label"],
            "atomic_event_label": converted["pred_atomic_event_label"],
            "assignment_level": converted["pred_assignment_level"],
        }
        errors = validate_label(gold_like, story_ids, episodes, atomics)
        converted["validation_errors"] = ";".join(errors)
        rows.append(converted)

    pred = pd.DataFrame(rows)
    gold = data.gold.merge(pred, on="sample_id", how="left")
    hem = (
        (gold["storyline_label"] == gold["pred_storyline_label"])
        & (gold["episode_label"] == gold["pred_episode_label"])
        & (gold["atomic_event_label"] == gold["pred_atomic_event_label"])
        & (gold["assignment_level"] == gold["pred_assignment_level"])
    )
    gold["hierarchical_exact"] = hem
    gold["assignment_correct"] = gold["assignment_level"] == gold["pred_assignment_level"]
    atomic_mask = gold["assignment_level"].eq("atomic_exact")
    atomic_correct = (
        gold.loc[atomic_mask, "atomic_event_label"].to_numpy()
        == gold.loc[atomic_mask, "pred_atomic_event_label"].to_numpy()
    )
    hard_mask = gold["sample_stratum"].eq("B_hard_pool")
    concrete_ep = gold["episode_label"].astype(str).str.startswith("EP")
    episode_ids = sorted(data.episodes["episode_id"].tolist())
    metrics = {
        "model_name": mode_name,
        "n_records": int(len(gold)),
        "hierarchical_exact_match": float(hem.mean()),
        "assignment_macro_f1": float(f1_score(gold["assignment_level"], gold["pred_assignment_level"], labels=ASSIGNMENT_LABELS, average="macro", zero_division=0)),
        "episode_macro_f1": float(
            f1_score(
                gold.loc[concrete_ep, "episode_label"],
                gold.loc[concrete_ep, "pred_episode_label"],
                labels=episode_ids,
                average="macro",
                zero_division=0,
            )
        ),
        "atomic_final_accuracy_on_atomic_gold": float(atomic_correct.mean()) if len(atomic_correct) else 0.0,
        "none_detection_f1": float(f1_score(gold["assignment_level"].eq("none"), gold["pred_assignment_level"].eq("none"), zero_division=0)),
        "hard_pool_hierarchical_exact_match": float(gold.loc[hard_mask, "hierarchical_exact"].mean()),
        "json_parse_success_rate": float(1 - parse_failures / len(gold)),
        "json_parse_failures": int(parse_failures),
        "illegal_event_id_count": int(invalid_ids),
        "label_matrix_violation_count": int(matrix_violations),
        "matrix_repaired_for_eval_count": int(repaired_matrix_count),
        "none_false_positive_count": int(((gold["assignment_level"] != "none") & (gold["pred_assignment_level"] == "none")).sum()),
        "none_false_negative_count": int(((gold["assignment_level"] == "none") & (gold["pred_assignment_level"] != "none")).sum()),
        "episode_atomic_confusion_count": int(
            (
                gold["assignment_level"].isin(["episode_only", "atomic_exact"])
                & gold["pred_assignment_level"].isin(["episode_only", "atomic_exact"])
                & (gold["assignment_level"] != gold["pred_assignment_level"])
            ).sum()
        ),
        "multi_event_recall": float(
            (
                gold.loc[gold["assignment_level"].eq("multi_event"), "pred_assignment_level"].eq("multi_event")
            ).mean()
        ) if gold["assignment_level"].eq("multi_event").any() else 0.0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    gold.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"metrics": metrics}, f, ensure_ascii=False, indent=2)
    return gold, metrics


def read_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
