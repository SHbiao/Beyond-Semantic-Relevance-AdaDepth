# Beyond Semantic Relevance: Evidence-Supported Stopping Depth in Open-Set Hierarchical Event Linking

Anonymized reproducibility repository accompanying our ACM TOIS submission. It contains the two-platform benchmark datasets (1,177 annotated records across X/Twitter and Hacker News), frozen Event Cards and Incremental Assertions $\Delta(e,a)$, pre-annotation prediction freeze records, dual-review adjudication ledgers, experimental scripts and outputs (`EviLink`, `AdaDepth v1.0`, 15+ modern IR/NLI/selective-prediction baselines, causal ablations, and counterfactual faithfulness audits), and editable source figures.

## Repository Structure

- `anonymous_artifact_tois/` — Self-contained anonymized reproducibility bundle with Event Cards, pre-annotation consistency manifests, frozen predictions, de-identified Gold ledgers, and result CSVs.
- `data/platform1_x_twitter/` — **Platform 1 (X/Twitter)**: `X-Pilot-200` (Dev, 200 dual-adjudicated), `X-Expansion-497` (Held-Out, 497 items + 200 audited), Event Cards `v3.2`, upstream predictions, and source data.
- `data/platform2_hn_stories/` — **Platform 2 (Hacker News Stories)**: Frozen Event Cards & Incremental Assertions `v1.0`, cleaned pool (2,418 headlines), 480-item locked queue, frozen Golds (`HN-CP1-320`, `HN-Dual-160`, and dual-adjudicated `HN-Reserve-160`, $\kappa=0.852$), dual-review records, and pre-annotation frozen predictions.
- `experiments/protocol_v2.1/` — Frozen Protocol v2.1 documentation, templates, and reference evaluator.
- `experiments/platform1_x_calibration/` — X/Twitter stopping-depth calibration and causal sibling ablation scripts/outputs.
- `experiments/platform2_hn_blind/` — HN Stories collection, pre-annotation prediction freeze, blind evaluation, and paired statistical tests.
- `experiments/reinforcement_r1_to_r5/` — Counterfactual $\Delta$-span masking faithfulness, HN causal sibling ablation, layer/pooling ablation, BM25 baseline, and X Granularity-Gap stratification.
- `experiments/tois_upgrade/` — Frozen `AdaDepth v1.0` code and CSVs, modern GPU IR/NLI baselines (`DeBERTa-v3-large`, `BART-large-MNLI`, `BGE-large`, `MiniLM-L6`), master benchmark tables, Risk–Coverage & Accuracy–Specificity analysis, Stage-2 `Reserve-160` + `HN-All-480` evaluations, and batch-size sensitivity scripts.
- `manuscripts/acm_tois_flagship/` — ACM TOIS manuscript (`main.tex`, `main.pdf`, `references.bib`, vector figures) and `editable_figures/` (`.pptx`, `.svg`, `.pdf`, `.py`).
