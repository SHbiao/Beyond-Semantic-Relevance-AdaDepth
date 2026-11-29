#!/usr/bin/env python3
"""Freeze GA-HEL-R delivery metadata without reading Gold or rerunning models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--repo-root", type=Path, default=Path(".")); args = parser.parse_args()
    root = args.repo_root.resolve(); results = root / "results" / "gahel_r"; reports = root / "reports" / "gahel_r"; figures = root / "figures" / "gahel_r"
    tracked_roots = [root / "code" / "gahel_r", root / "configs" / "gahel_r_v1.yaml", root / "models" / "gahel_r_v1", root / "artifacts" / "gahel_r_freeze", root / "datasets" / "pilot" / "router_inputs", results, reports, figures, root / "requirements-gahel-r.txt"]
    report_path = reports / "GA_HEL_R_FINAL_REPORT.md"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else "# GA-HEL-R Final Report\n"
    if "## Delivery integrity" not in report:
        report += "\n## Delivery integrity\n\n"
        report += "- Delivery status: `FINAL_PAPER_ANALYSIS_FROZEN`.\n- SHA-256 registry: `results/gahel_r/gahel_r_delivery_file_hashes.csv`.\n- Delivery manifest: `results/gahel_r/gahel_r_delivery_manifest.json`.\n- Unit tests: `python -m unittest tests.test_gahel_r -v` (passed before delivery freeze).\n- The editable architecture source is `figures/gahel_r/gahel_r_system.drawio`; PNG/PDF exports are co-located.\n"
    report_path.write_text(report, encoding="utf-8")
    files: list[Path] = []
    for item in tracked_roots:
        if item.is_file(): files.append(item)
        elif item.exists(): files.extend(path for path in item.rglob("*") if path.is_file())
    excluded = {results / "gahel_r_delivery_file_hashes.csv", results / "gahel_r_delivery_manifest.json"}
    rows = [{"relative_path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(set(files)) if path not in excluded]
    hash_csv = results / "gahel_r_delivery_file_hashes.csv"
    with hash_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "bytes", "sha256"]); writer.writeheader(); writer.writerows(rows)
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip())
    except Exception:
        commit, dirty = "unavailable", True
    manifest = {"version": "gahel_r_delivery_v1.0", "status": "FINAL_PAPER_ANALYSIS_FROZEN", "created_at": datetime.now(timezone.utc).isoformat(), "git_commit": commit, "working_tree_had_uncommitted_delivery_files": dirty, "file_hashes_csv": str(hash_csv.relative_to(root).as_posix()), "file_hashes_csv_sha256": sha256(hash_csv), "notes": ["No base expert was re-run.", "No Expansion Gold was read by the development entry point.", "The Expansion evaluation used the pre-existing frozen prediction files.", "Original provider token/cost telemetry unavailable values are represented as N/A."]}
    manifest_path = results / "gahel_r_delivery_manifest.json"; manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("FINAL_PAPER_ANALYSIS_FROZEN")
    print(manifest_path)


if __name__ == "__main__": main()
