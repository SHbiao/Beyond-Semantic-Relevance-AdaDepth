# GA-HEL source code

The repository is organized by experimental role rather than as a single training package.

- `benchmark_shared/`: shared candidate construction, decoding, metrics, and analysis helpers.
- `baselines/`: BM25, bi-encoder, and cross-encoder baselines.
- `llm/`: DeepSeek API baselines and GA-HEL decoders.
- `pipeline_and_analysis_scripts/`: frozen dataset-construction, annotation, evaluation, and paper-analysis scripts.
- `release_tools/`: deterministic public-release maintenance utilities.
- `supplementary/`: post-freeze supplementary analyses that are explicitly identified as such in the paper.

## Environment

Create a Python environment and install:

```bash
pip install -r requirements.txt
```

For CUDA execution, install a PyTorch build compatible with the local CUDA driver before installing `sentence-transformers`.

## Reproduction boundaries

The public datasets exclude source social-media text. Therefore, the included frozen predictions and evaluation scripts can be inspected and re-aggregated directly, but re-running text-dependent BM25, neural, or LLM inference requires lawful rehydration of source posts. See the repository-level `REHYDRATION.md`.

All scripts preserve their original experimental roles and paths where possible. The release is intended to audit the reported frozen experiment; it is not presented as a production package or as a guarantee that a hosted model provider will return an unchanged model snapshot.
