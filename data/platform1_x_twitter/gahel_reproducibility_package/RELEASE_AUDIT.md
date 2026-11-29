# Public Release Audit

This repository is a public, redacted research release. It contains code,
frozen derived artifacts, event registries, annotation provenance, predictions,
metrics, reports, and figures needed to inspect the reported experiments.

## Included experiment records

- Pilot and Expansion Event Cards and derived Gold artifacts.
- Frozen blind predictions and model-evaluation outputs for the reported
  baselines and GA-HEL variants.
- The final paper-analysis outputs, including significance, sensitivity, and
  source-group analyses.
- The GA-HEL-R Pilot-only development freeze, sanitized inputs, router artifact,
  frozen Expansion predictions, exploratory negative-transfer tables, and
  audit reports.

## Excluded material

The repository excludes source social-media text, media, user profiles, raw
crawler output, raw LLM responses, local credentials, and local runtime caches.
The policy is enforced through `.gitignore`, the redaction report, and the
release secret scan.

## Integrity procedure

`code/release_tools/finalize_public_release.py` regenerates the manifest,
file-level SHA-256 registry, and basic secret/text-column scan for the public
tree. The scan is intentionally run after all public artifacts are present.
It excludes `.git`, virtual environments, and Python bytecode caches from the
release inventory.

The published `release_manifest.json`, `release_file_hashes.csv`, and
`release_secret_scan.csv` are the authoritative package-integrity record.
