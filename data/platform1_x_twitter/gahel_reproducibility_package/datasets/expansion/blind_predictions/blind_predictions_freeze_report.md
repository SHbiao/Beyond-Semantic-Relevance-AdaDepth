# Blind Predictions v1.0

## Status

`frozen_before_human_gold`

Predictions are generated on the locked 650-record Expansion Clean Gold candidate queue before human Gold labels are available.

## Methods

- `bge`: 650 records, failed_before_gold=0
- `bm25`: 650 records, failed_before_gold=0
- `cross_encoder`: 650 records, failed_before_gold=0
- `full_cards_llm`: 650 records, failed_before_gold=0
- `gahel_g`: 650 records, failed_before_gold=0
- `gahel_s`: 650 records, failed_before_gold=0

## Guardrails

- Prediction files must not be included in reviewer packages.
- Prediction labels, paths, confidence, failures, and model agreement must not be used for candidate exclusion or sorting.
- Main metrics must not be computed until Clean Gold is frozen.
- LLM raw outputs are sanitized: no API key, authorization header, account metadata, or environment variable snapshot is stored.

## Hash

The authoritative `blind_predictions_file_hashes.csv` SHA-256 is recorded in
`private/blind_predictions_manifest.json`.
