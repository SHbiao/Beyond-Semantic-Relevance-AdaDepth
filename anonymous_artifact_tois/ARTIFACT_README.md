# Anonymized Reproducibility Artifact — Beyond Semantic Relevance (ACM TOIS)

This fully anonymized bundle accompanies our ACM TOIS submission. It contains zero author identifiers and zero raw X/Twitter source frames.

## Quick Verification (Zero Dependencies Beyond Python 3.9+)
```bash
python verify_sha256_seals.py
```
This verifies all **12/12** pre-Gold SHA-256 digests sealed prior to Stage-2 `Reserve-160` human dual annotation.

## Contents
- `event_cards/` — Frozen Event Cards & Incremental Assertions $\Delta(e,a)$ for Platform 1 (X/Twitter) and Platform 2 (HN Stories).
- `manifests/` — Protocol v2.1 specification, `METHOD_FREEZE_v2.1.json`, `PRE_GOLD_PREDICTION_FREEZE_MANIFEST.json`, `ADADEPTH_V1_FREEZE_MANIFEST.json`, `RESERVE_160_MASTER_PRE_GOLD_FREEZE.json`, and `RESERVE_160_ADJUDICATION_MEMO.json`.
- `frozen_predictions/` — Byte-exact frozen prediction outputs for `AdaDepth v1.0`, `Qwen2.5-7B`, `Phi-4-mini`, `DeBERTa-v3-large`, `BART-large-MNLI`, `BGE-large`, and `MiniLM-L6`.
- `gold_ledgers/` — Anonymized Gold evaluation ledgers across all 1,177 annotated items.
- `results/` — All paper benchmark tables (`tois_master_benchmark_table.csv`, `tois_stage2_reserve160_and_hn480.csv`, `p0_c2_cross_ablation_all_datasets.csv`, `p1_pi_L_tracking_error.csv`, `p1_alpha_sensitivity_envelope.csv`, `p1_batch_size_sensitivity.csv`, and R1–R5 causal/faithfulness CSVs).
