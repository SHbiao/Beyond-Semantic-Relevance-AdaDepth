# GA-HEL-R Repository Audit

## Data paths and schema

- `E:/blue_bird/download_data/gahel_release/datasets/pilot/gold/pilot_gold_v1.0.csv`: 200 rows; columns: sample_id, created_at, media_present, storyline_label, episode_label, atomic_event_label, assignment_level, factuality_flag, gold_source, adjudication_rationale, event_card_version, policy_version, tweet_id, text_sha256, sample_stratum, sample_reason, source_query_ids, original_annotation_round
- `E:/blue_bird/download_data/gahel_release/datasets/expansion/gold/expansion_clean_gold_v1_0.csv`: 497 rows; columns: clean_gold_candidate_id, public_clean_gold_id, tweet_id, text_sha256, primary_review_order, created_at, media_present, pool_storyline_id, is_hard_pool_source, annotation_provenance, gold_source_detail, gold_eligibility, exclusion_reason, gold_label, gold_storyline_id, gold_episode_id, gold_atomic_id, review_confidence, primary_reason_code, systematic_rule_defect

## Six frozen experts

### Pilot sanitized router inputs

- `bm25`: `datasets/pilot/router_inputs/bm25_pilot_predictions_sanitized.csv`
- `bge_small`: `datasets/pilot/router_inputs/bge_small_pilot_predictions_sanitized.csv`
- `cross_encoder`: `datasets/pilot/router_inputs/cross_encoder_pilot_predictions_sanitized.csv`
- `full_cards`: `datasets/pilot/router_inputs/full_cards_pilot_predictions_sanitized.csv`
- `gahel_s`: `datasets/pilot/router_inputs/gahel_s_pilot_predictions_sanitized.csv`
- `gahel_g`: `datasets/pilot/router_inputs/gahel_g_pilot_predictions_sanitized.csv`

### Expansion frozen blind predictions

- `bm25`: `datasets/expansion/blind_predictions/predictions/bm25_predictions_650.csv`
- `bge_small`: `datasets/expansion/blind_predictions/predictions/bge_predictions_650.csv`
- `cross_encoder`: `datasets/expansion/blind_predictions/predictions/cross_encoder_predictions_650.csv`
- `full_cards`: `datasets/expansion/blind_predictions/predictions/full_cards_llm_predictions_650.csv`
- `gahel_s`: `datasets/expansion/blind_predictions/predictions/gahel_s_predictions_650.csv`
- `gahel_g`: `datasets/expansion/blind_predictions/predictions/gahel_g_predictions_650.csv`

## Event Cards

- Pilot: `datasets/pilot/event_cards`
- Expansion v3.2 frozen: `datasets/expansion/event_cards_v3_2_frozen`

## Existing analysis and freeze mechanisms

- Candidate bootstrap/McNemar/HEM/Macro-F1 scripts: 17
  - `code/benchmark_shared/audit_episode_metric.py`
  - `code/benchmark_shared/benchmark_core.py`
  - `code/benchmark_shared/freeze_pilot_experiment.py`
  - `code/benchmark_shared/paper_level_analysis.py`
  - `code/benchmark_shared/reliability_and_fusion_analysis.py`
  - `code/benchmark_shared/summarize_baselines.py`
  - `code/benchmark_shared/unified_error_analysis.py`
  - `code/gahel_r/audit_repository.py`
  - `code/gahel_r/core.py`
  - `code/gahel_r/evaluate_frozen_gahel_r.py`
  - `code/llm/analyze_ablation_details.py`
  - `code/llm/llm_baseline_core.py`
  - `code/llm/summarize_ablation.py`
  - `code/pipeline_and_analysis_scripts/evaluate_expansion_predictions_v1_0.py`
  - `code/pipeline_and_analysis_scripts/expansion_final_supplementary_analyses_v1_0.py`
  - `code/pipeline_and_analysis_scripts/final_paper_analysis_v1_0.py`
  - `code/supplementary/hierarchical_cross_encoder/pipeline_v2.py`
- Release manifest: `release_manifest.json`
- Blind-prediction manifest: `datasets/expansion/blind_predictions/private/blind_predictions_manifest.json`

## Field availability

| Field family | Present in frozen public Expansion Gold | Notes |
|---|---:|---|
| duplicate_group | False | not present or not retained |
| source_query | False | not present or not retained |
| storyline | True | available for audit only |
| hard_pool | True | available for audit only |
| latency | False | not present or not retained |
| token | False | not present or not retained |
| api | False | not present or not retained |

## Runtime telemetry

Existing blind-prediction execution ledgers and runtime registry are present. Provider token/cost telemetry is not guaranteed; GA-HEL-R reports unavailable values as N/A rather than fabricating estimates.

## Recoverability

Pilot raw expert predictions were recovered from the prior internal frozen outputs and sanitized into `datasets/pilot/router_inputs/`. Public release copies retain no post text, raw LLM response, rationale, or Gold labels. Expansion Gold is intentionally unavailable to the development entry point.
