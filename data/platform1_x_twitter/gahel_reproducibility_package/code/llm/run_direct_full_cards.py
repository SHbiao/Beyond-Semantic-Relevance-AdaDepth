from __future__ import annotations

from pathlib import Path

from llm_baseline_core import (
    DATASET_ROOT,
    LLM_ROOT,
    append_jsonl,
    build_prompt,
    call_deepseek,
    compact_cards,
    load_benchmark_data,
    load_done,
    normalize_prediction,
    parse_json_object,
    read_api_key,
    read_raw_jsonl,
    validate_and_convert,
)


OUTPUT_DIR = LLM_ROOT / "direct_full_cards" / "outputs"
RAW_PATH = OUTPUT_DIR / "raw_responses.jsonl"


def main() -> None:
    data = load_benchmark_data(DATASET_ROOT)
    api_key = read_api_key()
    cards_text = compact_cards(data)
    done = load_done(RAW_PATH)
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        if sid in done:
            continue
        prompt = build_prompt(row.to_dict(), cards_text, "direct_full_cards_zero_shot")
        raw = call_deepseek(api_key, prompt)
        obj, err = parse_json_object(raw)
        pred = normalize_prediction(obj)
        append_jsonl(
            RAW_PATH,
            {
                "sample_id": sid,
                "mode": "direct_full_cards_zero_shot",
                "parse_ok": err is None,
                "parse_error": err or "",
                "prediction": pred,
                "raw_response": raw,
            },
        )
        print(f"done {sid}")
    rows = read_raw_jsonl(RAW_PATH)
    _, metrics = validate_and_convert(rows, OUTPUT_DIR, "llm_direct_full_cards_zero_shot")
    print(metrics)


if __name__ == "__main__":
    main()

