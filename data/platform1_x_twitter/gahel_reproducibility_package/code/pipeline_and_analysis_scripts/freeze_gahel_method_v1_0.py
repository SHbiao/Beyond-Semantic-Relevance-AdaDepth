import csv
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path


CODE_ROOT = Path(r"E:\blue_bird\download_data\code")
EXPANSION_ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
FREEZE_DIR = EXPANSION_ROOT / "25_method_freeze_v1_0"

PILOT_FREEZE = CODE_ROOT / "benchmark_shared" / "outputs" / "pilot_experiment_v1.0"

EXCLUDE_PARTS = {
    "__pycache__",
    "raw_responses.jsonl",
    "stage1_raw.jsonl",
    "stage2_raw.jsonl",
}
EXCLUDE_NAMES = {
    "DeepSeek V4 API.txt",
}
SOURCE_EXTENSIONS = {".py", ".md", ".txt"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pstr(path: Path) -> str:
    return str(path).replace("\\", "/")


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def should_copy_source(path: Path) -> bool:
    rel_parts = set(path.relative_to(CODE_ROOT).parts)
    if rel_parts & EXCLUDE_PARTS:
        return False
    if path.name in EXCLUDE_NAMES:
        return False
    if path.suffix.lower() not in SOURCE_EXTENSIONS:
        return False
    if "outputs" in rel_parts:
        return False
    return True


def copy_with_hash(src: Path, dst_root: Path, rel_base: Path, category: str, rows: list[dict]) -> None:
    rel = src.relative_to(rel_base)
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rows.append(
        {
            "category": category,
            "relative_path": str(rel).replace("\\", "/"),
            "source_path": pstr(src),
            "snapshot_path": pstr(dst),
            "bytes": src.stat().st_size,
            "sha256": sha256(src),
            "last_write_time": datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds"),
        }
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ensure_clean_dir(FREEZE_DIR)

    source_snapshot = FREEZE_DIR / "source_snapshot"
    pilot_reference = FREEZE_DIR / "pilot_method_reference"
    source_snapshot.mkdir(parents=True, exist_ok=True)
    pilot_reference.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for src in sorted(CODE_ROOT.rglob("*")):
        if src.is_file() and should_copy_source(src):
            copy_with_hash(src, source_snapshot, CODE_ROOT, "source_code", rows)

    pilot_files = [
        "pilot_experiment_v1.0_manifest.json",
        "prompt_snapshot_v1.0.md",
        "main_results_v1.0.csv",
        "exploratory_results_v1.0.csv",
        "file_hashes.json",
        "file_hashes.csv",
    ]
    for name in pilot_files:
        src = PILOT_FREEZE / name
        if src.exists():
            copy_with_hash(src, pilot_reference, PILOT_FREEZE, "pilot_method_reference", rows)

    key_metric_files = [
        CODE_ROOT / "bm25" / "outputs" / "metrics.json",
        CODE_ROOT / "biencoder" / "outputs" / "metrics.json",
        CODE_ROOT / "cross_encoder" / "outputs" / "metrics.json",
        CODE_ROOT / "LLM" / "direct_full_cards" / "outputs" / "metrics.json",
        CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "metrics.json",
        CODE_ROOT / "LLM" / "two_stage_structured" / "outputs" / "stage_metrics.json",
        CODE_ROOT / "LLM" / "scope_gated_full_cards" / "outputs" / "metrics.json",
        CODE_ROOT / "benchmark_shared" / "outputs" / "pilot_experiment_v1.0" / "main_results_v1.0.csv",
    ]
    metrics_dir = FREEZE_DIR / "pilot_metric_reference"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for src in key_metric_files:
        if src.exists():
            rel_base = CODE_ROOT
            copy_with_hash(src, metrics_dir, rel_base, "pilot_metric_reference", rows)

    file_hashes_csv = FREEZE_DIR / "method_freeze_file_hashes.csv"
    with file_hashes_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "relative_path",
                "source_path",
                "snapshot_path",
                "bytes",
                "sha256",
                "last_write_time",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    with file_hashes_csv.open("rb") as f:
        file_hashes_sha256 = hashlib.sha256(f.read()).hexdigest()

    pilot_manifest = read_json(PILOT_FREEZE / "pilot_experiment_v1.0_manifest.json")

    method_config = {
        "freeze_version": "gahel_method_freeze_v1.0",
        "status": "frozen_before_expansion_gold",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "code_root": pstr(CODE_ROOT),
        "expansion_root": pstr(EXPANSION_ROOT),
        "git_commit": None,
        "git_status_note": "No git repository detected at workspace or E:\\blue_bird\\download_data\\code; file-level SHA-256 snapshot is used instead.",
        "method_names": {
            "GA-HEL-G": "Scope gate -> Full-card global reasoning -> Hierarchy validation",
            "GA-HEL-S": "Scope gate -> Global Episode routing -> Episode-local Atomic assessment -> Anchor-count decoding",
        },
        "pilot_development_set": {
            "event_card_version": pilot_manifest.get("event_card_version"),
            "pilot_gold_version": pilot_manifest.get("pilot_gold_version"),
            "policy_version": pilot_manifest.get("policy_version"),
            "random_seed": pilot_manifest.get("random_seed"),
            "role": "development only; not merged into Expansion Clean Gold",
        },
        "llm": {
            "provider": pilot_manifest.get("llm_provider"),
            "requested_model_name": pilot_manifest.get("requested_model_name"),
            "observed_model_name_from_smoke_test": pilot_manifest.get("observed_model_name_from_smoke_test"),
            "temperature": 0,
            "api_key_file_excluded": True,
        },
        "expansion_gold_guardrails": [
            "Do not modify GA-HEL-G or GA-HEL-S prompts, decoding rules, thresholds, or source code based on Expansion labels.",
            "Do not use GA-HEL predictions, model confidence, assignment-level suggestions, or recommended Event paths in human annotation packages.",
            "Agent may perform cleaning, deduplication, neutral Event Card retrieval, format validation, manifest generation, and package creation only.",
            "Pilot 200 remains a development set; Expansion Clean Gold is a separately annotated held-out evaluation set.",
            "Annotation Boundary Challenge is diagnostic only and is not used for main accuracy, Macro-F1, or HEM.",
            "Multi-event remains a sparse exploratory diagnostic track, not a balanced primary task.",
        ],
        "frozen_file_count": len(rows),
        "file_hashes_csv": pstr(file_hashes_csv),
        "file_hashes_sha256": file_hashes_sha256,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cwd": pstr(Path.cwd()),
        },
    }

    manifest_path = FREEZE_DIR / "gahel_method_freeze_v1_0_manifest.json"
    manifest_path.write_text(json.dumps(method_config, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# GA-HEL Method Freeze v1.0

## Status

`frozen_before_expansion_gold`

This freeze was created before constructing Expansion Clean Gold. It locks the method assets used for later held-out Expansion evaluation.

## Frozen Methods

- `GA-HEL-G`: Scope gate -> Full-card global reasoning -> Hierarchy validation.
- `GA-HEL-S`: Scope gate -> Global Episode routing -> Episode-local Atomic assessment -> Anchor-count decoding.

## Pilot Reference

- Pilot Event Card: `{method_config['pilot_development_set']['event_card_version']}`
- Pilot Gold: `{method_config['pilot_development_set']['pilot_gold_version']}`
- Pilot policy: `{method_config['pilot_development_set']['policy_version']}`
- Pilot role: development only; not merged into Expansion Clean Gold.

## LLM Configuration

- Provider: `{method_config['llm']['provider']}`
- Requested model: `{method_config['llm']['requested_model_name']}`
- Observed model from smoke test: `{method_config['llm']['observed_model_name_from_smoke_test']}`
- Temperature: `0`
- API key file copied: `false`

## Git / Version Control

No git repository was detected at the workspace or `E:\\blue_bird\\download_data\\code`.
This freeze therefore uses a file-level SHA-256 snapshot.

## Annotation Guardrails

Agent may do:

- deduplication and near-duplicate detection;
- text and field cleaning;
- neutral Event Card retrieval;
- reviewer package generation;
- fixed double-review subset sampling;
- Event ID and hierarchy validation;
- exclusion log maintenance;
- hashes, manifests, and statistical reports.

Agent must not show human annotators:

- four-class label suggestions;
- deepest supported level suggestions;
- GA-HEL predictions;
- model confidence;
- recommended Event paths from the evaluated methods.

## Frozen Assets

- Source snapshot: `source_snapshot/`
- Pilot method reference: `pilot_method_reference/`
- Pilot metric reference: `pilot_metric_reference/`
- File hash table: `method_freeze_file_hashes.csv`
- Manifest: `gahel_method_freeze_v1_0_manifest.json`

Frozen file count: `{len(rows)}`

File hash table SHA-256:

```text
{file_hashes_sha256}
```

## Post-Freeze Policy

Expansion labels may be used for one-shot model evaluation and error analysis only. They must not be used to tune prompts, thresholds, fusion rules, Event Cards, or Protocol v1.1.
"""
    report_path = FREEZE_DIR / "gahel_method_freeze_v1_0_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(json.dumps({
        "freeze_dir": pstr(FREEZE_DIR),
        "manifest": pstr(manifest_path),
        "report": pstr(report_path),
        "file_hashes": pstr(file_hashes_csv),
        "frozen_file_count": len(rows),
        "file_hashes_sha256": file_hashes_sha256,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
