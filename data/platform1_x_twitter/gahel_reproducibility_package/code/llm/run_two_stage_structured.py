from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

sys.path.append(str(Path(__file__).resolve().parents[1]))
from benchmark_shared.benchmark_core import ASSIGNMENT_LABELS, load_benchmark_data

from llm_baseline_core import (
    API_URL,
    DATASET_ROOT,
    LLM_ROOT,
    MAX_RETRIES,
    MODEL_NAME,
    TEMPERATURE,
    TIMEOUT_SECONDS,
    append_jsonl,
    parse_json_object,
    read_api_key,
    read_raw_jsonl,
    validate_and_convert,
)


OUTPUT_DIR = LLM_ROOT / "two_stage_structured" / "outputs"
STAGE1_RAW_PATH = OUTPUT_DIR / "stage1_raw.jsonl"
STAGE2_RAW_PATH = OUTPUT_DIR / "stage2_raw.jsonl"
FINAL_RAW_PATH = OUTPUT_DIR / "raw_responses.jsonl"

STAGE1_SYSTEM = """You are Stage 1 of a hierarchical event-linking system.
Use only the post text, created_at, media_present, and the frozen Storyline/Episode cards.
Do not use Atomic Events, browse, infer external facts, create IDs, or use query/source hints.
Return only one JSON object with keys:
in_scope, storyline_label, episode_label, scope_evidence, scope_confidence.
"""

STAGE2_SYSTEM = """You are Stage 2 of a hierarchical event-linking system.
Use only the post text, created_at, media_present, the selected Episode, and its Atomic Event cards.
Do not browse, infer external facts, create IDs, or select contextual events as main anchors.
Return only one JSON object with keys:
episode_label, atomic_assessments, main_atomic_event_ids.
"""

STAGE1_POLICY = """Stage 1 policy: Open-set scope gate and Episode routing.
1. Decide whether the post belongs to the frozen event space: two Storylines and six Episodes only.
2. 2026 final predictions, injuries, pre-final discourse, or events after the July 15 semifinal freeze are out of scope.
3. If the post is about Argentina/World Cup/Messi but not about the frozen Storylines/Episodes, set in_scope=false.
4. If it clearly belongs to one Storyline but no covered Episode can be identified, use episode_label=N/A.
5. If it belongs to the event space but multiple Episodes remain plausible, use episode_label=AMBIGUOUS.
6. Dates, hashtags, teams, or player names alone are insufficient to assign an Episode.
7. Do not consider Atomic Events in Stage 1.
"""

STAGE2_POLICY = """Stage 2 policy: Intra-episode main-anchor detection.
1. Assess each provided Atomic Event independently.
2. explicitly_supported=true only when the post text directly supports that Atomic Event, not just the match.
3. main_proposition=true only when the Atomic Event is the central narrative, evaluation, dispute, or factual claim.
4. If an Atomic Event is background for celebration, tactical analysis, social reaction, later consequence, or broad discussion, set main_proposition=false.
5. Hat-tricks, penalty shootouts, comebacks, final qualification, and whole-match recaps are not a single Atomic anchor unless one provided Atomic Event is central.
6. main_atomic_event_ids must contain exactly the Event IDs whose main_proposition=true.
"""


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["sample_id"])
    return done


def call_deepseek_with_system(api_key: str, system_prompt: str, user_prompt: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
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
                time.sleep(min(60, 2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"DeepSeek call failed after retries: {last_error}")


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "yes", "1", "in_scope"}:
        return True
    if text in {"false", "no", "0", "out_of_scope"}:
        return False
    return None


def normalize_special(value: Any) -> str:
    text = str(value or "").strip()
    if text.upper() in {"N/A", "NONE", "AMBIGUOUS", "MULTI_EVENT"}:
        return text.upper()
    return text


def compact_storyline_episode_cards(data) -> str:
    lines = ["Storylines:"]
    for _, row in data.storylines.iterrows():
        lines.append(
            f"- {row['storyline_id']}: {row.get('storyline_name','')} | "
            f"{row.get('description','')} | time_span={row.get('time_span','')}"
        )
    lines.append("\nEpisodes:")
    for _, row in data.episodes.iterrows():
        lines.append(
            f"- {row['episode_id']} ({row['storyline_id']}): {row['episode_title']} | "
            f"date={row['match_date']} | teams={row.get('teams','')} | result={row.get('result','')} | "
            f"boundary={row.get('boundary_note','')}"
        )
    return "\n".join(lines)


def compact_episode_atomic_cards(data, episode_id: str) -> str:
    ep = data.episodes[data.episodes["episode_id"].eq(episode_id)].iloc[0]
    lines = [
        f"Selected Episode: {ep['episode_id']} ({ep['storyline_id']})",
        f"title={ep['episode_title']} | date={ep['match_date']} | teams={ep.get('teams','')} | result={ep.get('result','')}",
        f"boundary={ep.get('boundary_note','')}",
        "",
        "Atomic Events in this Episode:",
    ]
    atomics = data.atomics[data.atomics["episode_id"].eq(episode_id)]
    for _, row in atomics.iterrows():
        lines.append(
            f"- {row['atomic_event_id']}: type={row['event_type']}; time={row['event_time']}; "
            f"summary={row['canonical_summary']}; participants={row['participants']}; "
            f"result_state={row['result_state']}; boundary={row.get('boundary_note','')}"
        )
    return "\n".join(lines)


def build_stage1_prompt(post: dict[str, Any], cards_text: str) -> str:
    return f"""{STAGE1_POLICY}

Frozen cards:
{cards_text}

Post:
sample_id: {post['sample_id']}
created_at: {post['created_at']}
media_present: {post['media_present']}
text:
{post['text']}

Return only JSON. Do not wrap in markdown.
"""


def build_stage2_prompt(post: dict[str, Any], episode_cards_text: str) -> str:
    return f"""{STAGE2_POLICY}

{episode_cards_text}

Post:
sample_id: {post['sample_id']}
created_at: {post['created_at']}
media_present: {post['media_present']}
text:
{post['text']}

Return only JSON. Do not wrap in markdown.
"""


def normalize_stage1(obj: dict[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {
            "in_scope": None,
            "storyline_label": "AMBIGUOUS",
            "episode_label": "AMBIGUOUS",
            "scope_evidence": "JSON parsing failed.",
            "scope_confidence": "low",
        }
    confidence = str(obj.get("scope_confidence", "low")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    return {
        "in_scope": normalize_bool(obj.get("in_scope")),
        "storyline_label": normalize_special(obj.get("storyline_label")),
        "episode_label": normalize_special(obj.get("episode_label")),
        "scope_evidence": str(obj.get("scope_evidence", "")).strip(),
        "scope_confidence": confidence,
    }


def normalize_stage2(obj: dict[str, Any] | None, valid_atomic_ids: set[str]) -> dict[str, Any]:
    if obj is None:
        return {"episode_label": "", "atomic_assessments": [], "main_atomic_event_ids": []}
    assessments = obj.get("atomic_assessments", [])
    if not isinstance(assessments, list):
        assessments = []
    main_ids: list[str] = []
    explicit_main_ids: list[str] = []
    raw_main = obj.get("main_atomic_event_ids", [])
    if isinstance(raw_main, str):
        raw_main = [raw_main]
    if isinstance(raw_main, list):
        for value in raw_main:
            aid = str(value).strip()
            if aid in valid_atomic_ids and aid not in explicit_main_ids:
                explicit_main_ids.append(aid)
    cleaned_assessments = []
    for item in assessments:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("event_id", "")).strip()
        explicitly_supported = normalize_bool(item.get("explicitly_supported")) is True
        main_proposition = normalize_bool(item.get("main_proposition")) is True
        cleaned = {
            "event_id": aid,
            "explicitly_supported": explicitly_supported,
            "main_proposition": main_proposition,
            "evidence_span": str(item.get("evidence_span", "")).strip(),
        }
        cleaned_assessments.append(cleaned)
        if aid in valid_atomic_ids and explicitly_supported and main_proposition and aid not in main_ids:
            main_ids.append(aid)
    for aid in explicit_main_ids:
        if aid not in main_ids:
            main_ids.append(aid)
    return {
        "episode_label": normalize_special(obj.get("episode_label")),
        "atomic_assessments": cleaned_assessments,
        "main_atomic_event_ids": main_ids,
    }


def final_from_stages(
    stage1: dict[str, Any],
    stage2: dict[str, Any] | None,
    data,
) -> dict[str, str]:
    story_ids = set(data.storylines["storyline_id"])
    episode_ids = set(data.episodes["episode_id"])
    episode_to_story = data.episodes.set_index("episode_id")["storyline_id"].to_dict()
    atomic_to_episode = data.atomics.set_index("atomic_event_id")["episode_id"].to_dict()
    sid = stage1["storyline_label"]
    eid = stage1["episode_label"]

    if stage1["in_scope"] is False:
        return {
            "storyline_label": "NONE",
            "episode_label": "NONE",
            "atomic_event_label": "NONE",
            "assignment_level": "none",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 1 rejected the post as outside the frozen event space.",
        }
    if sid not in story_ids:
        if sid == "AMBIGUOUS" or stage1["in_scope"] is True:
            return {
                "storyline_label": "AMBIGUOUS",
                "episode_label": "AMBIGUOUS",
                "atomic_event_label": "AMBIGUOUS",
                "assignment_level": "ambiguous",
                "factuality_flag": "unclear",
                "confidence": stage1["scope_confidence"],
                "reason": "Stage 1 found the event space relevant but could not choose a valid Storyline.",
            }
        return {
            "storyline_label": "NONE",
            "episode_label": "NONE",
            "atomic_event_label": "NONE",
            "assignment_level": "none",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 1 did not provide a valid in-scope Storyline.",
        }
    if eid in {"N/A", "NONE", ""}:
        return {
            "storyline_label": sid,
            "episode_label": "N/A",
            "atomic_event_label": "N/A",
            "assignment_level": "storyline_only",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 1 linked the post only at Storyline granularity.",
        }
    if eid == "AMBIGUOUS" or eid not in episode_ids:
        return {
            "storyline_label": sid,
            "episode_label": "AMBIGUOUS",
            "atomic_event_label": "AMBIGUOUS",
            "assignment_level": "ambiguous",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 1 could not choose a unique Episode.",
        }
    sid = episode_to_story[eid]
    main_ids = []
    if stage2 is not None:
        for aid in stage2.get("main_atomic_event_ids", []):
            if atomic_to_episode.get(aid) == eid and aid not in main_ids:
                main_ids.append(aid)
    if len(main_ids) == 0:
        return {
            "storyline_label": sid,
            "episode_label": eid,
            "atomic_event_label": "N/A",
            "assignment_level": "episode_only",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 2 found no Atomic Event as the main event anchor.",
        }
    if len(main_ids) == 1:
        aid = main_ids[0]
        return {
            "storyline_label": sid,
            "episode_label": eid,
            "atomic_event_label": aid,
            "assignment_level": "atomic_exact",
            "factuality_flag": "unclear",
            "confidence": stage1["scope_confidence"],
            "reason": "Stage 2 found one Atomic Event as the main event anchor.",
        }
    return {
        "storyline_label": sid,
        "episode_label": eid,
        "atomic_event_label": "MULTI_EVENT",
        "assignment_level": "multi_event",
        "factuality_flag": "unclear",
        "confidence": stage1["scope_confidence"],
        "reason": "Stage 2 found multiple Atomic Events as parallel main anchors.",
    }


def load_stage_rows(path: Path, key: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for row in read_raw_jsonl(path):
        rows[row["sample_id"]] = row[key]
    return rows


def run_stage1(data, api_key: str) -> None:
    cards_text = compact_storyline_episode_cards(data)
    done = load_done_ids(STAGE1_RAW_PATH)
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        if sid in done:
            continue
        prompt = build_stage1_prompt(row.to_dict(), cards_text)
        raw = call_deepseek_with_system(api_key, STAGE1_SYSTEM, prompt)
        obj, err = parse_json_object(raw)
        pred = normalize_stage1(obj)
        append_jsonl(
            STAGE1_RAW_PATH,
            {
                "sample_id": sid,
                "mode": "two_stage_structured_stage1_scope_episode",
                "parse_ok": err is None,
                "parse_error": err or "",
                "stage1": pred,
                "raw_response": raw,
            },
        )
        print(f"stage1 done {sid}")


def run_stage2(data, api_key: str, stage1_rows: dict[str, dict[str, Any]]) -> None:
    done = load_done_ids(STAGE2_RAW_PATH)
    episode_ids = set(data.episodes["episode_id"])
    atomics_by_episode = {
        eid: set(data.atomics.loc[data.atomics["episode_id"].eq(eid), "atomic_event_id"])
        for eid in episode_ids
    }
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        stage1 = stage1_rows[sid]
        eid = stage1.get("episode_label", "")
        if sid in done or eid not in episode_ids:
            continue
        prompt = build_stage2_prompt(row.to_dict(), compact_episode_atomic_cards(data, eid))
        raw = call_deepseek_with_system(api_key, STAGE2_SYSTEM, prompt)
        obj, err = parse_json_object(raw)
        pred = normalize_stage2(obj, atomics_by_episode[eid])
        append_jsonl(
            STAGE2_RAW_PATH,
            {
                "sample_id": sid,
                "mode": "two_stage_structured_stage2_anchor_count",
                "stage1_episode_label": eid,
                "parse_ok": err is None,
                "parse_error": err or "",
                "stage2": pred,
                "raw_response": raw,
            },
        )
        print(f"stage2 done {sid}")


def build_final_raw(data) -> list[dict[str, Any]]:
    stage1_rows = load_stage_rows(STAGE1_RAW_PATH, "stage1")
    stage2_rows = load_stage_rows(STAGE2_RAW_PATH, "stage2")
    rows = []
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        stage1 = stage1_rows[sid]
        stage2 = stage2_rows.get(sid)
        pred = final_from_stages(stage1, stage2, data)
        rows.append(
            {
                "sample_id": sid,
                "mode": "two_stage_structured_zero_shot",
                "parse_ok": True,
                "parse_error": "",
                "prediction": pred,
                "stage1": stage1,
                "stage2": stage2,
                "raw_response": json.dumps({"stage1": stage1, "stage2": stage2}, ensure_ascii=False),
            }
        )
    return rows


def write_final_raw(rows: list[dict[str, Any]]) -> None:
    if FINAL_RAW_PATH.exists():
        FINAL_RAW_PATH.unlink()
    for row in rows:
        append_jsonl(FINAL_RAW_PATH, row)


def main_atomic_set(stage2: dict[str, Any] | None) -> set[str]:
    if not stage2:
        return set()
    return set(stage2.get("main_atomic_event_ids", []))


def compute_stage_metrics(data, final_predictions: pd.DataFrame) -> dict[str, Any]:
    stage1_rows = load_stage_rows(STAGE1_RAW_PATH, "stage1")
    stage2_rows = load_stage_rows(STAGE2_RAW_PATH, "stage2")
    gold = data.gold.set_index("sample_id")

    stage1_df = []
    for sid, stage1 in stage1_rows.items():
        g = gold.loc[sid]
        pred_in_scope = stage1.get("in_scope") is True
        gold_in_scope = g["assignment_level"] != "none"
        stage1_df.append(
            {
                "sample_id": sid,
                "gold_in_scope": gold_in_scope,
                "pred_in_scope": pred_in_scope,
                "gold_episode_label": g["episode_label"],
                "pred_episode_label": stage1.get("episode_label", ""),
                "gold_assignment_level": g["assignment_level"],
            }
        )
    stage1 = pd.DataFrame(stage1_df)
    p, r, f1, _ = precision_recall_fscore_support(
        stage1["gold_in_scope"], stage1["pred_in_scope"], average="binary", zero_division=0
    )
    concrete_ep = stage1["gold_episode_label"].astype(str).str.startswith("EP")
    stage1_episode_accuracy = float(
        accuracy_score(stage1.loc[concrete_ep, "gold_episode_label"], stage1.loc[concrete_ep, "pred_episode_label"])
    )

    anchor_rows = []
    atomic_to_episode = data.atomics.set_index("atomic_event_id")["episode_id"].to_dict()
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        level = row["assignment_level"]
        if level not in {"episode_only", "atomic_exact", "multi_event"}:
            continue
        gold_count_class = "0" if level == "episode_only" else "1" if level == "atomic_exact" else "2+"
        pred_ids = main_atomic_set(stage2_rows.get(sid))
        pred_count_class = "0" if len(pred_ids) == 0 else "1" if len(pred_ids) == 1 else "2+"
        gold_atomic = {row["atomic_event_label"]} if level == "atomic_exact" else set()
        anchor_rows.append(
            {
                "sample_id": sid,
                "gold_assignment_level": level,
                "gold_count_class": gold_count_class,
                "pred_count_class": pred_count_class,
                "gold_atomic_event_id": row["atomic_event_label"],
                "pred_main_atomic_event_ids": json.dumps(sorted(pred_ids), ensure_ascii=False),
                "atomic_exact_hit": bool(gold_atomic and row["atomic_event_label"] in pred_ids),
                "stage1_pred_episode_correct": stage1_rows.get(sid, {}).get("episode_label") == row["episode_label"],
                "pred_ids_in_gold_episode": all(atomic_to_episode.get(aid) == row["episode_label"] for aid in pred_ids),
            }
        )
    anchor_df = pd.DataFrame(anchor_rows)
    anchor_df.to_csv(OUTPUT_DIR / "stage2_anchor_diagnostics.csv", index=False, encoding="utf-8-sig")

    atomic_rows = anchor_df[anchor_df["gold_assignment_level"].eq("atomic_exact")]
    atomic_anchor_recall = float(atomic_rows["atomic_exact_hit"].mean()) if len(atomic_rows) else 0.0
    predicted_anchor_total = 0
    predicted_anchor_correct = 0
    for _, row in anchor_df.iterrows():
        pred_ids = json.loads(row["pred_main_atomic_event_ids"])
        predicted_anchor_total += len(pred_ids)
        if row["gold_assignment_level"] == "atomic_exact" and row["gold_atomic_event_id"] in pred_ids:
            predicted_anchor_correct += 1
    anchor_precision = predicted_anchor_correct / predicted_anchor_total if predicted_anchor_total else 0.0

    by_count = []
    for cls in ["0", "1", "2+"]:
        part = anchor_df[anchor_df["gold_count_class"].eq(cls)]
        by_count.append(
            {
                "gold_anchor_count_class": cls,
                "n": len(part),
                "accuracy": float(part["pred_count_class"].eq(cls).mean()) if len(part) else 0.0,
            }
        )
    pd.DataFrame(by_count).to_csv(OUTPUT_DIR / "anchor_count_accuracy_by_class.csv", index=False, encoding="utf-8-sig")

    final_multi = final_predictions[final_predictions["assignment_level"].eq("multi_event")]
    final_multi_recall = float(final_multi["pred_assignment_level"].eq("multi_event").mean()) if len(final_multi) else 0.0
    metrics = {
        "stage1_in_scope_precision": float(p),
        "stage1_in_scope_recall": float(r),
        "stage1_in_scope_f1": float(f1),
        "stage1_episode_accuracy_on_gold_concrete_episode": stage1_episode_accuracy,
        "stage2_atomic_anchor_precision_on_predicted_anchors": float(anchor_precision),
        "stage2_atomic_anchor_recall_on_atomic_gold": atomic_anchor_recall,
        "anchor_count_accuracy": float(anchor_df["gold_count_class"].eq(anchor_df["pred_count_class"]).mean()) if len(anchor_df) else 0.0,
        "final_multi_event_recall": final_multi_recall,
        "stage2_called_count": int(len(stage2_rows)),
        "anchor_count_accuracy_by_class": by_count,
    }
    (OUTPUT_DIR / "stage_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def write_report(main_metrics: dict[str, Any], stage_metrics: dict[str, Any]) -> None:
    lines = [
        "# Two-stage Structured LLM Report",
        "",
        "## Final Metrics",
    ]
    for key, value in main_metrics.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Stage Metrics"])
    for key, value in stage_metrics.items():
        if key == "anchor_count_accuracy_by_class":
            continue
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Anchor Count Accuracy By Class"])
    for row in stage_metrics.get("anchor_count_accuracy_by_class", []):
        lines.append(f"- gold {row['gold_anchor_count_class']}: n={row['n']}, accuracy={row['accuracy']}")
    lines.extend(
        [
            "",
            "## Interpretation Guardrails",
            "- Stage 1 uses only Storyline/Episode cards; Atomic Events cannot influence scope routing.",
            "- Stage 2 maps anchor counts to episode_only, atomic_exact, or multi_event through deterministic code.",
            "- Final legality is expected to be zero-violation before any post-hoc repair.",
        ]
    )
    (OUTPUT_DIR / "two_stage_structured_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data(DATASET_ROOT)
    api_key = read_api_key()

    run_stage1(data, api_key)
    stage1_rows = load_stage_rows(STAGE1_RAW_PATH, "stage1")
    run_stage2(data, api_key, stage1_rows)

    final_rows = build_final_raw(data)
    write_final_raw(final_rows)
    predictions, main_metrics = validate_and_convert(final_rows, OUTPUT_DIR, "llm_two_stage_structured_zero_shot")
    stage_metrics = compute_stage_metrics(data, predictions)
    write_report(main_metrics, stage_metrics)
    print(json.dumps({"metrics": main_metrics, "stage_metrics": stage_metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
