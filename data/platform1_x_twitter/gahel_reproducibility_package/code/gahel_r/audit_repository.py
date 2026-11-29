#!/usr/bin/env python3
"""Create a read-only GA-HEL-R repository audit report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from core import EXPERTS, sha256_file


def describe_csv(path: Path) -> str:
    """Return compact row and schema information without altering the file."""
    frame = pd.read_csv(path, nrows=5, dtype=str, keep_default_na=False)
    try:
        rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
    except UnicodeDecodeError:
        rows = -1
    return f"`{path.as_posix()}`: {rows} rows; columns: {', '.join(frame.columns)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args(); root = args.repo_root.resolve(); report_dir = root / "reports" / "gahel_r"; report_dir.mkdir(parents=True, exist_ok=True)
    pilot_gold = root / "datasets/pilot/gold/pilot_gold_v1.0.csv"
    expansion_gold = root / "datasets/expansion/gold/expansion_clean_gold_v1_0.csv"
    pilot_inputs = root / "datasets/pilot/router_inputs"
    expansion_predictions = root / "datasets/expansion/blind_predictions/predictions"
    pilot_cards = root / "datasets/pilot/event_cards"
    expansion_cards = root / "datasets/expansion/event_cards_v3_2_frozen"
    existing = [path for path in (root / "code").rglob("*.py")]
    bootstrap_scripts = [path.relative_to(root).as_posix() for path in existing if any(token in path.read_text(encoding="utf-8", errors="ignore").lower() for token in ("bootstrap", "mcnemar", "hierarchical_exact", "macro_f1"))]
    pilot_prediction_paths = {expert: (pilot_inputs / f"{expert}_pilot_predictions_sanitized.csv").relative_to(root).as_posix() for expert in EXPERTS}
    expansion_filename = {"bm25": "bm25_predictions_650.csv", "bge_small": "bge_predictions_650.csv", "cross_encoder": "cross_encoder_predictions_650.csv", "full_cards": "full_cards_llm_predictions_650.csv", "gahel_s": "gahel_s_predictions_650.csv", "gahel_g": "gahel_g_predictions_650.csv"}
    expansion_prediction_paths = {expert: (expansion_predictions / filename).relative_to(root).as_posix() for expert, filename in expansion_filename.items()}
    raw_schema = pd.read_csv(expansion_gold, nrows=1, dtype=str).columns.tolist()
    fields = {"duplicate_group": "duplicate_group_id" in raw_schema, "source_query": any("query" in name for name in raw_schema), "storyline": "pool_storyline_id" in raw_schema, "hard_pool": "is_hard_pool_source" in raw_schema, "latency": any("latency" in name for name in raw_schema), "token": any("token" in name for name in raw_schema), "api": any("api" in name for name in raw_schema)}
    report = ["# GA-HEL-R Repository Audit", "", "## Data paths and schema", "", "- " + describe_csv(pilot_gold), "- " + describe_csv(expansion_gold), "", "## Six frozen experts", "", "### Pilot sanitized router inputs", ""]
    report += [f"- `{expert}`: `{path}`" for expert, path in pilot_prediction_paths.items()]
    report += ["", "### Expansion frozen blind predictions", ""]
    report += [f"- `{expert}`: `{path}`" for expert, path in expansion_prediction_paths.items()]
    report += ["", "## Event Cards", "", f"- Pilot: `{pilot_cards.relative_to(root).as_posix()}`", f"- Expansion v3.2 frozen: `{expansion_cards.relative_to(root).as_posix()}`", "", "## Existing analysis and freeze mechanisms", "", f"- Candidate bootstrap/McNemar/HEM/Macro-F1 scripts: {len(bootstrap_scripts)}", *[f"  - `{path}`" for path in bootstrap_scripts[:20]], f"- Release manifest: `{(root / 'release_manifest.json').relative_to(root).as_posix()}`", f"- Blind-prediction manifest: `datasets/expansion/blind_predictions/private/blind_predictions_manifest.json`", "", "## Field availability", "", "| Field family | Present in frozen public Expansion Gold | Notes |", "|---|---:|---|", *[f"| {key} | {value} | {'available for audit only' if value else 'not present or not retained'} |" for key, value in fields.items()], "", "## Runtime telemetry", "", "Existing blind-prediction execution ledgers and runtime registry are present. Provider token/cost telemetry is not guaranteed; GA-HEL-R reports unavailable values as N/A rather than fabricating estimates.", "", "## Recoverability", "", "Pilot raw expert predictions were recovered from the prior internal frozen outputs and sanitized into `datasets/pilot/router_inputs/`. Public release copies retain no post text, raw LLM response, rationale, or Gold labels. Expansion Gold is intentionally unavailable to the development entry point."]
    out = report_dir / "00_repository_audit.md"; out.write_text("\n".join(report) + "\n", encoding="utf-8")
    machine = {"pilot_gold": str(pilot_gold.relative_to(root)), "expansion_gold": str(expansion_gold.relative_to(root)), "pilot_prediction_inputs": pilot_prediction_paths, "expansion_prediction_inputs": expansion_prediction_paths, "audit_report_sha256": sha256_file(out)}
    (report_dir / "00_repository_audit.json").write_text(json.dumps(machine, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
