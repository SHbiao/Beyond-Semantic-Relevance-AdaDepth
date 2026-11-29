# Anonymized Reproducibility Artifact — Beyond Semantic Relevance (ACM TOIS)

This anonymized bundle accompanies our ACM TOIS submission.

## Quick Consistency Check (Python 3.9+)
```bash
python verify_sha256_seals.py
```
This checks exact file consistency across all 12 pre-annotation prediction files locked prior to Stage-2 `Reserve-160` dual human annotation.

## Contents
- `event_cards/` — Frozen Event Cards & Incremental Assertions $\Delta(e,a)$ for Platform 1 (X/Twitter) and Platform 2 (HN Stories).
- `manifests/` — Protocol v2.1 specification, method freeze, pre-annotation consistency manifests, and adjudication records.
- `frozen_predictions/` — Frozen prediction outputs for `AdaDepth v1.0`, `Qwen2.5-7B`, `Phi-4-mini`, `DeBERTa-v3-large`, `BART-large-MNLI`, `BGE-large`, and `MiniLM-L6`.
- `gold_ledgers/` — De-identified Gold evaluation ledgers across all 1,177 annotated items.
- `results/` — Paper benchmark tables (`tois_master_benchmark_table.csv`, `tois_stage2_reserve160_and_hn480.csv`, `p0_c2_cross_ablation_all_datasets.csv`, `p1_pi_L_tracking_error.csv`, `p1_alpha_sensitivity_envelope.csv`, `p1_batch_size_sensitivity.csv`, and R1–R5 causal/faithfulness CSVs).
