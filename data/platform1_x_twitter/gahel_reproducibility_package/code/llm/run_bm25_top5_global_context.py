from __future__ import annotations

import numpy as np

from llm_baseline_core import (
    DATASET_ROOT,
    LLM_ROOT,
    append_jsonl,
    build_prompt,
    call_deepseek,
    compact_global_hierarchy_local_atomics,
    load_benchmark_data,
    load_done,
    normalize_prediction,
    parse_json_object,
    read_api_key,
    read_raw_jsonl,
    validate_and_convert,
)


OUTPUT_DIR = LLM_ROOT / "bm25_top5_global_context" / "outputs"
RAW_PATH = OUTPUT_DIR / "raw_responses.jsonl"
BM25_SCORES = LLM_ROOT.parent / "bm25" / "outputs" / "scores.npy"
TOP_K = 5


def main() -> None:
    data = load_benchmark_data(DATASET_ROOT)
    scores = np.load(BM25_SCORES)
    api_key = read_api_key()
    done = load_done(RAW_PATH)
    for idx, row in data.gold.iterrows():
        sid = row["sample_id"]
        if sid in done:
            continue
        top_idx = np.argsort(-scores[idx])[:TOP_K]
        candidate_ids = data.candidates.iloc[top_idx]["atomic_event_id"].tolist()
        cards_text = compact_global_hierarchy_local_atomics(data, candidate_ids)
        prompt = build_prompt(row.to_dict(), cards_text, f"bm25_top{TOP_K}_global_hierarchy_context_zero_shot")
        raw = call_deepseek(api_key, prompt)
        obj, err = parse_json_object(raw)
        pred = normalize_prediction(obj)
        append_jsonl(
            RAW_PATH,
            {
                "sample_id": sid,
                "mode": f"bm25_top{TOP_K}_global_hierarchy_context_zero_shot",
                "candidate_ids": candidate_ids,
                "parse_ok": err is None,
                "parse_error": err or "",
                "prediction": pred,
                "raw_response": raw,
            },
        )
        print(f"done {sid}")
    rows = read_raw_jsonl(RAW_PATH)
    _, metrics = validate_and_convert(rows, OUTPUT_DIR, f"llm_bm25_top{TOP_K}_global_context_zero_shot")
    print(metrics)


if __name__ == "__main__":
    main()
