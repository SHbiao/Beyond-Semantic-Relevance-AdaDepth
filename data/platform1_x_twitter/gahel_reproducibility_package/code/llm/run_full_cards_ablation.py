from __future__ import annotations

import argparse

from llm_baseline_core import (
    DATASET_ROOT,
    LLM_ROOT,
    POLICY_VARIANTS,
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


ABLATIONS = ["wo_anchor", "wo_open_set", "wo_hierarchy", "wo_multi_event"]


def run_variant(variant: str) -> None:
    if variant not in ABLATIONS:
        raise ValueError(f"Unsupported ablation variant: {variant}")
    output_dir = LLM_ROOT / "full_cards_ablation" / variant / "outputs"
    raw_path = output_dir / "raw_responses.jsonl"
    data = load_benchmark_data(DATASET_ROOT)
    api_key = read_api_key()
    cards_text = compact_cards(data)
    done = load_done(raw_path)
    policy_text = POLICY_VARIANTS[variant]
    for _, row in data.gold.iterrows():
        sid = row["sample_id"]
        if sid in done:
            continue
        prompt = build_prompt(row.to_dict(), cards_text, f"full_cards_ablation_{variant}", policy_text=policy_text)
        raw = call_deepseek(api_key, prompt)
        obj, err = parse_json_object(raw)
        pred = normalize_prediction(obj)
        append_jsonl(
            raw_path,
            {
                "sample_id": sid,
                "mode": f"full_cards_ablation_{variant}",
                "parse_ok": err is None,
                "parse_error": err or "",
                "prediction": pred,
                "raw_response": raw,
            },
        )
        print(f"{variant} done {sid}")
    rows = read_raw_jsonl(raw_path)
    _, metrics = validate_and_convert(rows, output_dir, f"llm_full_cards_ablation_{variant}")
    print(metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=ABLATIONS + ["all"], default="all")
    args = parser.parse_args()
    variants = ABLATIONS if args.variant == "all" else [args.variant]
    for variant in variants:
        run_variant(variant)


if __name__ == "__main__":
    main()

