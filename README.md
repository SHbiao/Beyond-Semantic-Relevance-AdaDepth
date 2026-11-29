# Beyond Semantic Relevance: Evidence-Supported Stopping Depth in Open-Set Hierarchical Event Linking

Private archival repository containing **all datasets (1,177 formally annotated records across X/Twitter and Hacker News)**, frozen Event Cards and Incremental Assertions $\Delta(e,a)$, SHA-256 pre-Gold prediction freezes, dual-review & adjudication records, all experimental code/outputs (`AdaDepth v1.0`, 15+ modern IR/NLI/selective-prediction baselines, causal ablations, counterfactual faithfulness), and both compiled manuscripts with live-text editable Hero figures.

## Repository Structure

- `data/platform1_x_twitter/` — **Platform 1 (X/Twitter)**: `X-Pilot-200` (Dev, 200 dual-adjudicated), `X-Expansion-497` (Held-Out, 497 items + 200 audited), Event Cards `v3.2`, GA-HEL predictions/code, and raw deduplicated source frames.
- `data/platform2_hn_stories/` — **Platform 2 (Hacker News Stories)**: Frozen Event Cards & Incremental Assertions `v1.0`, cleaned pool (2,418 headlines), 480-item locked queue, frozen Golds (`HN-CP1-320`, `HN-Dual-160`, and dual-adjudicated `HN-Reserve-160`, $\kappa=0.852$), dual-review workbooks, adjudication memos, and 12/12 SHA-256-verified pre-Gold predictions.
- `experiments/protocol_v2.1/` — Frozen Protocol v2.1 documentation, templates, and reference scorer.
- `experiments/platform1_x_calibration/` — X/Twitter stopping-depth calibration & causal sibling ablation code/outputs.
- `experiments/platform2_hn_blind/` — HN Stories collection, pre-Gold freezing, blind evaluation, and cross-platform statistical tests.
- `experiments/reinforcement_r1_to_r5/` — R1 counterfactual $\Delta$-span masking faithfulness, R2 HN causal sibling ablation, R3 layer/pooling ablation, R4 BM25 baseline, and R5 X Granularity-Gap stratification.
- `experiments/tois_upgrade/` — Frozen `AdaDepth v1.0` code/manifests/CSVs, modern GPU IR/NLI baselines (`DeBERTa-v3-large`, `BART-large-MNLI`, `BGE-large`, `MiniLM-L6`), master benchmark tables, Risk–Coverage & Accuracy–Specificity analysis, Stage-2 `Reserve-160` + `HN-All-480` evaluations, and Hero figure scripts.
- `manuscripts/acm_tois_flagship/` — Upgraded **ACM TOIS (`acmart` `acmsmall`)** manuscript (`main.tex`, `main.pdf`, `references.bib`, 8 vector PDFs) + `editable_figures/` (live-text `.svg`, `.pdf`, and `.py` for Fig. 1 & Fig. 2).
- `manuscripts/standalone_paper/` — Standalone calibration paper (`main.tex`, `main.pdf`, `references.bib`, figures).

## Integrity & Security Note
This repository is strictly **private** and includes complete un-dehydrated source text frames for internal reproducibility. Before any public release upon paper acceptance, strip `raw_source_frames/` in accordance with platform terms of service.
