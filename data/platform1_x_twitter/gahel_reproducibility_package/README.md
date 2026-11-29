# GA-HEL Anonymized Reproducibility Package

This package supports anonymous peer review of the accompanying manuscript. It
contains frozen Event Cards, derived annotations and provenance, pre-Gold blind
predictions, evaluation outputs, configurations, scripts, figures, and the
reported supplementary analyses.

## Contents

- `datasets/`: frozen Pilot and Expansion Event Cards, derived Gold labels,
  annotation provenance, text hashes, permitted identifiers, frozen predictions,
  and analysis artifacts.
- `code/`: construction, validation, evaluation, and supplementary-analysis
  scripts.
- `configs/`, `models/`, and `artifacts/`: frozen configuration and routing
  artifacts.
- `results/`, `reports/`, and `figures/`: tables, audit reports, and figures
  supporting the manuscript.
- `tests/`: release validation tests.

## Source-content policy

The package does not redistribute source social-media text, media, profiles,
raw crawler output, raw LLM responses, API credentials, or Git history.
Text-dependent inference requires lawful rehydration under the relevant
platform terms. The supplied derived artifacts allow the reported results to be
audited without rehydrating posts or calling external APIs.

## Review-use note

Public repository and author-identifying metadata are intentionally withheld
from this review package. File-level integrity information is recorded in
`ANONYMIZED_PACKAGE_FILE_HASHES.csv` and
`ANONYMIZATION_MANIFEST.json`.
