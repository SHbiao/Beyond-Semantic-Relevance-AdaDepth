import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\24_final_gold_calibration_v1_2")
OUT = ROOT / "agreement_analysis"

MERGED = OUT / "final_gold_calibration_v1_2_merged_annotations.csv"
METRICS = OUT / "final_gold_calibration_v1_2_metrics.json"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def infer_boundary(row):
    a = row["A_label"]
    b = row["B_label"]
    labels = {a, b}
    if labels == {"atomic_exact", "episode_only"}:
        return "atomic_vs_episode"
    if labels == {"episode_only", "storyline_only"}:
        return "episode_vs_storyline"
    if "none" in labels and labels != {"none"}:
        return "scope_linkable_vs_none"
    if labels == {"storyline_only", "atomic_exact"}:
        return "storyline_vs_atomic_skip_episode"
    return "other_core_label_disagreement"


def rate(n, d):
    return 0.0 if d == 0 else n / d


def main():
    rows = read_csv(MERGED)
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))

    disagreements = [r for r in rows if str(r.get("label_agree", "")).lower() != "true"]
    agreements = [r for r in rows if str(r.get("label_agree", "")).lower() == "true"]

    confusion = Counter((r["A_label"], r["B_label"]) for r in rows)
    by_stratum = Counter((r["target_core_stratum"], r["A_label"], r["B_label"]) for r in disagreements)
    by_storyline = Counter((r["canonical_storyline_id"], r["A_label"], r["B_label"]) for r in disagreements)
    by_boundary = Counter(infer_boundary(r) for r in disagreements)

    diag_rows = []
    for r in disagreements:
        diag_rows.append({
            "calibration_id": r["calibration_id"],
            "tweet_id": r["tweet_id"],
            "text": r["text"],
            "created_at": r["created_at"],
            "media_present": r["media_present"],
            "canonical_storyline_id": r["canonical_storyline_id"],
            "target_core_stratum": r["target_core_stratum"],
            "candidate_episode_id": r["candidate_episode_id"],
            "candidate_atomic_id": r["candidate_atomic_id"],
            "A_label": r["A_label"],
            "B_label": r["B_label"],
            "A_confidence": r["A_confidence"],
            "B_confidence": r["B_confidence"],
            "A_reason_code": r["A_reason_code"],
            "B_reason_code": r["B_reason_code"],
            "A_evidence_span": r["A_evidence_span"],
            "B_evidence_span": r["B_evidence_span"],
            "disagreement_boundary": infer_boundary(r),
            "expert_final_label": "",
            "expert_root_cause": "",
            "sample_contamination": "",
            "protocol_v1_1_sufficient": "",
            "systematic_event_card_defect": "",
            "expert_notes": "",
        })

    write_csv(
        OUT / "final_gold_calibration_v1_2_disagreement_diagnostic_queue.csv",
        diag_rows,
        list(diag_rows[0].keys()) if diag_rows else [],
    )

    write_csv(
        OUT / "final_gold_calibration_v1_2_confusion_matrix.csv",
        [
            {"A_label": a, "B_label": b, "count": c}
            for (a, b), c in sorted(confusion.items(), key=lambda x: (-x[1], x[0]))
        ],
        ["A_label", "B_label", "count"],
    )

    write_csv(
        OUT / "final_gold_calibration_v1_2_disagreement_by_stratum.csv",
        [
            {"target_core_stratum": s, "A_label": a, "B_label": b, "count": c}
            for (s, a, b), c in sorted(by_stratum.items(), key=lambda x: (-x[1], x[0]))
        ],
        ["target_core_stratum", "A_label", "B_label", "count"],
    )

    write_csv(
        OUT / "final_gold_calibration_v1_2_disagreement_by_storyline.csv",
        [
            {"canonical_storyline_id": s, "A_label": a, "B_label": b, "count": c}
            for (s, a, b), c in sorted(by_storyline.items(), key=lambda x: (-x[1], x[0]))
        ],
        ["canonical_storyline_id", "A_label", "B_label", "count"],
    )

    top_conf = "\n".join(
        f"| `{a}` | `{b}` | {c} |"
        for (a, b), c in sorted(confusion.items(), key=lambda x: (-x[1], x[0]))
    )
    top_stratum = "\n".join(
        f"| `{s}` | `{a}` | `{b}` | {c} |"
        for (s, a, b), c in sorted(by_stratum.items(), key=lambda x: (-x[1], x[0]))[:10]
    )
    top_storyline = "\n".join(
        f"| `{s}` | `{a}` | `{b}` | {c} |"
        for (s, a, b), c in sorted(by_storyline.items(), key=lambda x: (-x[1], x[0]))[:10]
    )
    boundary_lines = "\n".join(
        f"| `{k}` | {v} | {rate(v, len(disagreements)):.3f} |"
        for k, v in sorted(by_boundary.items(), key=lambda x: (-x[1], x[0]))
    )

    pass_checks = metrics["pass_checks"]
    md = f"""# Final Gold Calibration v1.2 Go/No-Go Summary

Generated from frozen A/B reviewer outputs.

## Decision

**Final Gold Calibration v1.2: FAILED**

Do not adjudicate these 120 samples into Gold yet, and do not start bulk annotation from this result.

## Core Metrics

| Metric | Value | Pass |
|---|---:|---|
| Core four-class agreement | {metrics['core_four_agreement']:.4f} | {pass_checks['core_four_agreement']} |
| Core four-class Cohen's kappa | {metrics['core_four_kappa']:.4f} | {pass_checks['core_four_kappa']} |
| Linkable agreement | {metrics['linkable_agreement']:.4f} | {pass_checks['linkable_agreement']} |
| Hierarchical compatibility | {metrics['hierarchical_compatibility']:.4f} | {pass_checks['hierarchical_compatibility']} |
| Systematic rule defect total | {metrics['systematic_rule_defect_total']} | {pass_checks['systematic_rule_defect_total']} |

Agreed samples: {len(agreements)} / {len(rows)}

Disagreement samples: {len(disagreements)} / {len(rows)}

## Reviewer Label Distributions

| Label | Reviewer A | Reviewer B |
|---|---:|---:|
| `atomic_exact` | {metrics['label_distribution_A'].get('atomic_exact', 0)} | {metrics['label_distribution_B'].get('atomic_exact', 0)} |
| `episode_only` | {metrics['label_distribution_A'].get('episode_only', 0)} | {metrics['label_distribution_B'].get('episode_only', 0)} |
| `storyline_only` | {metrics['label_distribution_A'].get('storyline_only', 0)} | {metrics['label_distribution_B'].get('storyline_only', 0)} |
| `none` | {metrics['label_distribution_A'].get('none', 0)} | {metrics['label_distribution_B'].get('none', 0)} |

## Agreement by Sampling Stratum

| Stratum | Agreement | Total | Rate |
|---|---:|---:|---:|
""" + "\n".join(
        f"| `{r['target_core_stratum']}` | {r['agreement_n']} | {r['total_n']} | {float(r['agreement_rate']):.4f} |"
        for r in metrics["stratum_agreement"]
    ) + f"""

## Agreement by Storyline

| Storyline | Agreement | Total | Rate |
|---|---:|---:|---:|
""" + "\n".join(
        f"| `{r['canonical_storyline_id']}` | {r['agreement_n']} | {r['total_n']} | {float(r['agreement_rate']):.4f} |"
        for r in metrics["storyline_agreement"]
    ) + f"""

## A/B Confusion Matrix

| Reviewer A | Reviewer B | Count |
|---|---|---:|
{top_conf}

## Disagreement Boundary Types

| Boundary type | Count | Share of disagreements |
|---|---:|---:|
{boundary_lines}

## Top Disagreements by Stratum

| Stratum | Reviewer A | Reviewer B | Count |
|---|---|---|---:|
{top_stratum}

## Top Disagreements by Storyline

| Storyline | Reviewer A | Reviewer B | Count |
|---|---|---|---:|
{top_storyline}

## Interpretation

The failure is not caused by malformed labels, hierarchy violations, or declared systematic rule defects. The strongest instability is concentrated in `atomic_exact_candidate` and `SL24_CROWDSTRIKE_OUTAGE`, with major `atomic_exact` vs `episode_only` and `storyline_only` vs `episode_only` exchanges.

This result should be treated as a failed final calibration and a diagnostic signal. The next step should be expert review of the 59 disagreement cases, focusing on sample contamination, atomic evidence sufficiency, episode discriminator sufficiency, and scope/linkability errors.

## Generated Files

- `final_gold_calibration_v1_2_disagreement_diagnostic_queue.csv`
- `final_gold_calibration_v1_2_confusion_matrix.csv`
- `final_gold_calibration_v1_2_disagreement_by_stratum.csv`
- `final_gold_calibration_v1_2_disagreement_by_storyline.csv`
"""

    (OUT / "final_gold_calibration_v1_2_go_no_go_summary.md").write_text(md, encoding="utf-8")

    print(json.dumps({
        "summary_report": str(OUT / "final_gold_calibration_v1_2_go_no_go_summary.md"),
        "disagreement_queue": str(OUT / "final_gold_calibration_v1_2_disagreement_diagnostic_queue.csv"),
        "disagreement_count": len(disagreements),
        "agreement_count": len(agreements),
        "pass": metrics["final_gold_calibration_v1_2_pass"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
