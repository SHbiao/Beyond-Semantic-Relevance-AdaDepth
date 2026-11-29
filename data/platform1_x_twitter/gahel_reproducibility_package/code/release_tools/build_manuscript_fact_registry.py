"""Build a traceable manuscript fact registry without changing frozen inputs.

The registry separates pre-Gold frozen evaluation facts from post-Gold
supplementary comparisons and records the formal v3 expert reannotation as the
current inter-annotator-agreement source.  It deliberately reads inputs only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_base(download: Path) -> Path:
    matches = sorted(download.rglob("event_cards_expansion_draft"))
    if not matches:
        raise FileNotFoundError("event_cards_expansion_draft was not found")
    return matches[0]


def metric(rows: list[dict[str, str]], method: str, field: str) -> float:
    row = next(item for item in rows if item["method"] == method)
    actual = next((key for key in row if key.lower() == field.lower()), None)
    if actual is None:
        raise KeyError(f"Metric field {field!r} not found; available: {list(row)}")
    return float(row[actual])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--download", type=Path, default=Path("E:/blue_bird/download_data"))
    args = parser.parse_args()

    manuscript = args.manuscript.resolve()
    base = find_base(args.download)
    paper_inputs = base / "35_final_paper_analysis_v1_0" / "paper_inputs"
    v3 = base / "36_secondary_reannotation_v3" / "secondary_reannotation_v3_validation_report.json"
    cards = base / "14_event_card_v3_2_frozen"
    full_metrics_path = paper_inputs / "main_expansion_results.csv"
    audited_metrics_path = paper_inputs / "audited_subset_results.csv"
    post_gold_metrics_path = base / "37_eswa_comparative_baselines_v1_0" / "evaluation" / "additional_baseline_metrics.csv"
    registry_path = manuscript / "manuscript_fact_registry.json"
    audit_path = manuscript / "manuscript_number_audit.md"
    tex_path = manuscript / "ESWA_main.tex"

    full = read_csv(full_metrics_path)
    audited = read_csv(audited_metrics_path)
    v3_report = json.loads(v3.read_text(encoding="utf-8"))
    source_files = [full_metrics_path, audited_metrics_path, v3, cards / "event_card_v3_2_frozen_manifest.json", tex_path, post_gold_metrics_path]

    facts = [
        {
            "id": "expansion_n",
            "value": 497,
            "source_file": str(paper_inputs / "paper_numbers_registry.json"),
            "source_field": "expansion_n",
            "status": "pre_gold_frozen",
            "allowed_use": "abstract_results",
        },
        {
            "id": "audited_subset_n",
            "value": 200,
            "source_file": str(paper_inputs / "paper_numbers_registry.json"),
            "source_field": "audited_subset_n",
            "status": "pre_gold_frozen",
            "allowed_use": "results",
        },
        {
            "id": "gahel_g_expansion_hem",
            "value": metric(full, "gahel_g", "hem"),
            "source_file": str(full_metrics_path),
            "source_field": "hem where method=gahel_g",
            "status": "pre_gold_frozen",
            "allowed_use": "abstract_results",
        },
        {
            "id": "full_cards_expansion_hem",
            "value": metric(full, "full_cards_llm", "hem"),
            "source_file": str(full_metrics_path),
            "source_field": "hem where method=full_cards_llm",
            "status": "pre_gold_frozen",
            "allowed_use": "abstract_results",
        },
        {
            "id": "gahel_g_expansion_none_f1",
            "value": metric(full, "gahel_g", "none_f1"),
            "source_file": str(full_metrics_path),
            "source_field": "none_f1 where method=gahel_g",
            "status": "pre_gold_frozen",
            "allowed_use": "abstract_results",
        },
        {
            "id": "formal_iaa_n",
            "value": 200,
            "source_file": str(v3),
            "source_field": "secondary_rows",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_eligibility_agreement",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["eligibility_agreement"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.eligibility_agreement",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_four_class_agreement",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["four_class_agreement_mutually_included"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.four_class_agreement_mutually_included",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_four_class_kappa",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["four_class_kappa_mutually_included"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.four_class_kappa_mutually_included",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_linkable_agreement",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["linkable_agreement_all_dual"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.linkable_agreement_all_dual",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_linkable_kappa",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["linkable_kappa_all_dual"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.linkable_kappa_all_dual",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "formal_iaa_path_agreement",
            "value": v3_report["raw_agreement_vs_primary_reannotated_v2"]["path_agreement_mutually_included"],
            "source_file": str(v3),
            "source_field": "raw_agreement_vs_primary_reannotated_v2.path_agreement_mutually_included",
            "status": "post_gold_independent_reannotation",
            "allowed_use": "data_annotation",
        },
        {
            "id": "event_card_version",
            "value": v3_report["event_card_version"],
            "source_file": str(v3),
            "source_field": "event_card_version",
            "status": "frozen",
            "allowed_use": "methods",
        },
        {
            "id": "protocol_version",
            "value": v3_report["protocol_version"],
            "source_file": str(v3),
            "source_field": "protocol_version",
            "status": "frozen",
            "allowed_use": "methods",
        },
    ]
    if post_gold_metrics_path.exists():
        post_gold = read_csv(post_gold_metrics_path)
        for method in ["flat_open_set_llm", "top_down_hierarchical_llm", "retrieve_then_reason_llm", "full_cards_hierarchy_validated"]:
            row = next(item for item in post_gold if item["method"] == method and item["split"] == "full_expansion")
            for field, suffix in [("HEM", "hem"), ("assignment_macro_f1", "macro_f1"), ("none_f1", "none_f1")]:
                facts.append({
                    "id": f"post_gold_{method}_{suffix}",
                    "value": float(row[field]),
                    "source_file": str(post_gold_metrics_path),
                    "source_field": f"{field} where method={method}, split=full_expansion",
                    "status": "post_gold_supplementary",
                    "allowed_use": "supplementary_results",
                })

    registry = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Single source of manuscript claims; frozen results are read-only.",
        "facts": facts,
        "source_hashes": {str(path): sha256(path) for path in source_files if path.exists()},
        "separation_policy": {
            "pre_gold_frozen": "May support primary experimental claims.",
            "post_gold_independent_reannotation": "May support annotation-reliability claims only; it does not alter Gold.",
            "post_gold_supplementary": "Must be labelled supplementary and cannot be represented as a pre-Gold blind comparison.",
        },
    }
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tex = tex_path.read_text(encoding="utf-8")
    number_tokens = sorted(set(re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?:%|/\d+)?", tex)))
    lines = [
        "# Manuscript Number Audit",
        "",
        "This audit is generated from `manuscript_fact_registry.json`. Frozen inputs were read only.",
        "",
        "## Verified primary results",
        "",
        "| Claim | Value | Source |",
        "| --- | ---: | --- |",
    ]
    for fact in facts:
        lines.append(f"| `{fact['id']}` | `{fact['value']}` | `{fact['source_file']}` / `{fact['source_field']}` |")
    lines += [
        "",
        "## TeX numeric-token inventory",
        "",
        "The tokens below are a mechanical inventory. Values used for empirical claims must be represented by a fact above; remaining tokens are section numbers, years, equation constants, or descriptive counts requiring editorial review.",
        "",
        ", ".join(f"`{token}`" for token in number_tokens),
        "",
        "## Editorial constraints",
        "",
        "- Do not state that GA-HEL-G is statistically significantly superior to Full Cards on Expansion.",
        "- Treat the v3 independent reannotation as formal IAA; retain earlier undergraduate review only as protocol-development history.",
        "- Label any new comparative baselines generated after Gold as post-Gold supplementary comparisons.",
    ]
    audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(registry_path)
    print(audit_path)


if __name__ == "__main__":
    main()
