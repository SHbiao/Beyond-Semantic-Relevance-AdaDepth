#!/usr/bin/env python3
"""Create sanitized, non-Gold Pilot router inputs from frozen expert outputs.

The output intentionally excludes post text, raw LLM responses, reasons, and
all Gold columns. It retains only deployable expert predictions, scores,
validation signals, media presence, and precomputed post length. Gold is joined
only later by the development entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


METHOD_SOURCES = {
    "bm25": "bm25",
    "bge_small": "biencoder",
    "cross_encoder": "cross_encoder",
    "full_cards": "LLM/direct_full_cards",
    "gahel_g": "LLM/scope_gated_full_cards",
    "gahel_s": "LLM/two_stage_structured",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: Any) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "null"} else value


def normalize_prediction(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return a privacy-preserving standardized prediction snapshot."""
    result = pd.DataFrame({"sample_id": frame["sample_id"].astype(str)})
    field_aliases = {
        "assignment_level": ["pred_assignment_level"],
        "storyline_id": ["pred_storyline_label"],
        "episode_id": ["pred_episode_label"],
        "atomic_id": ["pred_atomic_event_label"],
        "top_score": ["top_score"],
        "second_score": ["second_score"],
        "atomic_margin": ["atomic_margin"],
        "episode_margin": ["episode_margin"],
        "confidence": ["confidence"],
        "parse_ok": ["parse_ok"],
        "validation_errors": ["validation_errors"],
        "raw_validation_errors": ["raw_validation_errors"],
        "gate_source": ["gate_source"],
    }
    for field, aliases in field_aliases.items():
        source = next((name for name in aliases if name in frame.columns), None)
        result[field] = frame[source] if source else ""
    result["method"] = method
    if "text" in frame.columns:
        result["post_length"] = frame["text"].fillna("").astype(str).str.len()
    else:
        result["post_length"] = pd.NA
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Internal frozen Pilot output root.")
    parser.add_argument("--pilot-gold", type=Path, required=True, help="Pilot Gold CSV for non-label metadata only.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(args.pilot_gold, dtype=str, keep_default_na=False)
    metadata_columns = [column for column in ["sample_id", "created_at", "media_present", "tweet_id", "text_sha256", "sample_stratum", "source_query_ids"] if column in gold]
    metadata = gold.loc[:, metadata_columns].copy()
    metadata.to_csv(output_dir / "pilot_non_gold_metadata.csv", index=False, encoding="utf-8")

    inputs: dict[str, str] = {"pilot_gold_metadata_source": str(args.pilot_gold.resolve())}
    for method, relative in METHOD_SOURCES.items():
        source = args.source_root / relative / "outputs" / "predictions.csv"
        if not source.exists():
            raise FileNotFoundError(f"Missing frozen Pilot prediction file: {source}")
        raw = pd.read_csv(source, dtype=str, keep_default_na=False)
        snapshot = normalize_prediction(raw, method)
        target = output_dir / f"{method}_pilot_predictions_sanitized.csv"
        snapshot.to_csv(target, index=False, encoding="utf-8")
        inputs[method] = str(source.resolve())

    manifest = {
        "version": "gahel_r_pilot_inputs_v1.0",
        "privacy_policy": "no post text, raw response, rationale, or Gold labels retained",
        "methods": list(METHOD_SOURCES),
        "sources": inputs,
        "files": {
            path.name: sha256_file(path)
            for path in sorted(output_dir.glob("*.csv"))
        },
    }
    (output_dir / "pilot_router_inputs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote sanitized Pilot router inputs to {output_dir}")


if __name__ == "__main__":
    main()
