# Hierarchy-aware thresholded Cross-encoder

This supplementary baseline scores every post against Storyline, Episode, and active Atomic Event Cards with `cross-encoder/ms-marco-MiniLM-L6-v2` (revision `0ca1de533391bbd5d880bc89e4c0f19a4ee48368`). Thresholds were selected on the Pilot only and applied once to Expansion after the Gold freeze.

The resulting Pilot HEM was 0.330 and Expansion HEM was 0.215. The analysis is reported as a threshold-transfer diagnostic, not as an additional optimized primary method.

`pipeline_v2.py` is a patched reproducibility script. It requires lawfully rehydrated source text for a fresh inference run. The released `datasets/expansion/hierarchical_cross_encoder_v1_0/` directory contains the frozen threshold grid, scores, and non-text prediction outputs.
