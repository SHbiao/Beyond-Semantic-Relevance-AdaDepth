#!/usr/bin/env python3
"""Measure local frozen-router CPU latency without reading Gold or calling APIs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core import build_features, load_expansion_inputs, predict_correctness, choose_expert, router_risk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--repo-root", type=Path, default=Path(".")); parser.add_argument("--repetitions", type=int, default=30); args = parser.parse_args()
    root = args.repo_root.resolve(); bundle = joblib.load(root / "models" / "gahel_r_v1" / "gahel_r_v1.joblib")
    wide = load_expansion_inputs(root); features = build_features(wide, root / "datasets" / "expansion" / "event_cards_v3_2_frozen" / "atomic_events_v3_2_frozen.csv")
    x = features.loc[:, bundle["feature_columns"]]; medians = pd.Series(bundle["feature_medians"])
    durations = []
    for _ in range(args.repetitions):
        start = time.perf_counter()
        probabilities = np.column_stack([predict_correctness(bundle["models"][expert], x, medians) for expert in bundle["experts"]])
        _ = choose_expert(probabilities); _ = router_risk(probabilities, features)
        durations.append((time.perf_counter() - start) / len(wide))
    row = {"component": "GA-HEL-R frozen local CPU router", "n_posts": len(wide), "repetitions": args.repetitions, "mean_latency_seconds_per_post": float(np.mean(durations)), "p50_latency_seconds_per_post": float(np.quantile(durations, 0.50)), "p95_latency_seconds_per_post": float(np.quantile(durations, 0.95)), "api_calls": 0, "provider_tokens_per_post": "N/A", "provider_cost_per_1000_posts": "N/A", "gold_read": False}
    out = root / "results" / "gahel_r" / "router_runtime_measurement.csv"; pd.DataFrame([row]).to_csv(out, index=False, encoding="utf-8")
    report = root / "reports" / "gahel_r" / "04_runtime_cost_analysis.md"
    report.write_text("# GA-HEL-R Runtime and Cost\n\nThe following timing is a direct local CPU measurement of the frozen router over 650 already-frozen expert outputs. It does not read Gold, invoke an API, or rerun an expert. Provider-side LLM token, latency, and cost telemetry were not recoverable from the original frozen logs and are therefore N/A rather than estimated.\n\n" + pd.DataFrame([row]).to_markdown(index=False) + "\n", encoding="utf-8")
    print(json.dumps(row, indent=2))


if __name__ == "__main__": main()
