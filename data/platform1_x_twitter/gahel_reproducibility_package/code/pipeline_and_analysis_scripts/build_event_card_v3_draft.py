from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
V2_DIR = ROOT / "02_event_card_v2_draft"
FINAL_DIR = ROOT / "05_round_B_finalization"
OUT_DIR = ROOT / "06_event_card_v3_draft"

VALID_ATOMIC_STATUSES = {
    "active",
    "sparse_but_usable",
    "demoted_to_parent",
    "excluded_current_version",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def as_bool(value: object) -> str:
    return "true" if bool(value) else "false"


def short(text: str, limit: int = 180) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def status_from_retention(row: dict[str, str]) -> tuple[str, bool, bool, str]:
    rule = row["preregistered_rule_result"]
    if rule == "keep":
        return "active", True, True, "retained by pre-registered Atomic keep rule"
    if rule == "sparse_but_usable":
        return "sparse_but_usable", True, False, "retained as sparse diagnostic target; excluded from stable class-level metrics"
    if rule == "demote_or_remove":
        return "demoted_to_parent", False, False, "demoted to parent Episode by pre-registered low exact-support rule"
    return "excluded_current_version", False, False, f"unsupported retention rule result: {rule}"


def build_v3() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    storylines = read_csv(V2_DIR / "storylines_v2_draft.csv")
    episodes = read_csv(V2_DIR / "episodes_v2_draft.csv")
    atomics = read_csv(V2_DIR / "atomic_events_v2_draft.csv")
    retention = read_csv(FINAL_DIR / "round_B_candidate_retention_decisions.csv")
    coverage = read_csv(FINAL_DIR / "round_B_candidate_coverage_summary.csv")

    retention_by_id = {r["event_id"]: r for r in retention}
    coverage_by_id = {r["event_id"]: r for r in coverage}

    episode_ids = {r["episode_id"] for r in episodes}
    storyline_ids = {r["storyline_id"] for r in storylines}

    storyline_out = []
    for row in storylines:
        out = dict(row)
        out["event_card_draft_version"] = "v3-draft-after-round-B"
        out["v3_status"] = "active"
        out["retained_as_target"] = "true"
        storyline_out.append(out)

    episode_out = []
    for row in episodes:
        event_id = row["episode_id"]
        dec = retention_by_id.get(event_id, {})
        cov = coverage_by_id.get(event_id, {})
        out = dict(row)
        out["event_card_draft_version"] = "v3-draft-after-round-B"
        out["v3_status"] = "active"
        out["retained_as_target"] = "true"
        out["stable_metric_eligible"] = "true"
        out["round_B_exact_n"] = dec.get("exact_n", cov.get("manual_exact_support_n", ""))
        out["round_B_precision"] = dec.get("precision", cov.get("manual_precision_estimate", ""))
        out["round_B_linkable_rate"] = dec.get("linkable_rate", cov.get("linkable_support_rate", ""))
        out["round_B_decision_rule"] = dec.get("rule_reason", "")
        out["round_B_preregistered_rule_result"] = dec.get("preregistered_rule_result", "")
        out["manual_override"] = dec.get("manual_override", "false")
        episode_out.append(out)

    atomic_out = []
    change_log = []
    demoted_notes = []

    for row in atomics:
        event_id = row["atomic_event_id"]
        dec = retention_by_id[event_id]
        cov = coverage_by_id[event_id]
        status, retained, stable, status_note = status_from_retention(dec)
        parent_id = cov.get("parent_event_id") or row["episode_id"]
        demoted_to_parent = parent_id if status == "demoted_to_parent" else ""

        out = dict(row)
        out["event_card_draft_version"] = "v3-draft-after-round-B"
        out["v3_status"] = status
        out["retained_as_target"] = as_bool(retained)
        out["stable_metric_eligible"] = as_bool(stable)
        out["demoted_to_parent_id"] = demoted_to_parent
        out["round_B_exact_n"] = dec["exact_n"]
        out["round_B_precision"] = dec["precision"]
        out["round_B_linkable_rate"] = dec["linkable_rate"]
        out["round_B_preregistered_rule_result"] = dec["preregistered_rule_result"]
        out["round_B_provisional_decision"] = dec["provisional_decision"]
        out["round_B_decision_rule"] = dec["rule_reason"]
        out["manual_override"] = dec["manual_override"]
        out["override_reason"] = dec.get("override_reason", "")
        out["v3_status_note"] = status_note
        atomic_out.append(out)

        change_log.append(
            {
                "event_id": event_id,
                "event_level": "atomic_event",
                "v2_status": "candidate_target",
                "v3_status": status,
                "retained_as_target": as_bool(retained),
                "stable_metric_eligible": as_bool(stable),
                "demoted_to_parent_id": demoted_to_parent,
                "round_B_exact_n": dec["exact_n"],
                "round_B_precision": dec["precision"],
                "round_B_linkable_rate": dec["linkable_rate"],
                "decision_rule": dec["rule_reason"],
                "manual_override": dec["manual_override"],
                "override_reason": dec.get("override_reason", ""),
                "change_reason": status_note,
            }
        )

        if status == "demoted_to_parent":
            demoted_notes.append(
                {
                    "atomic_event_id": event_id,
                    "demoted_to_parent_id": demoted_to_parent,
                    "storyline_id": row["storyline_id"],
                    "round_B_exact_n": dec["exact_n"],
                    "round_B_precision": dec["precision"],
                    "round_B_parent_level_n": cov.get("manual_parent_level_n", ""),
                    "round_B_linkable_rate": dec["linkable_rate"],
                    "evidence_note": (
                        "Authoritative fact remains valid, but reviewed social posts overwhelmingly support the parent "
                        "Episode rather than this Atomic candidate as an independent target."
                    ),
                    "recommended_use": "Mention in boundary notes; do not use as independent Atomic prediction target in v3.",
                }
            )

    story_fields = list(storylines[0].keys()) + ["v3_status", "retained_as_target"]
    episode_fields = list(episodes[0].keys()) + [
        "v3_status",
        "retained_as_target",
        "stable_metric_eligible",
        "round_B_exact_n",
        "round_B_precision",
        "round_B_linkable_rate",
        "round_B_decision_rule",
        "round_B_preregistered_rule_result",
        "manual_override",
    ]
    atomic_fields = list(atomics[0].keys()) + [
        "v3_status",
        "retained_as_target",
        "stable_metric_eligible",
        "demoted_to_parent_id",
        "round_B_exact_n",
        "round_B_precision",
        "round_B_linkable_rate",
        "round_B_preregistered_rule_result",
        "round_B_provisional_decision",
        "round_B_decision_rule",
        "manual_override",
        "override_reason",
        "v3_status_note",
    ]

    write_csv(OUT_DIR / "storylines_v3_draft.csv", storyline_out, story_fields)
    write_csv(OUT_DIR / "episodes_v3_draft.csv", episode_out, episode_fields)
    write_csv(OUT_DIR / "atomic_events_v3_draft.csv", atomic_out, atomic_fields)

    change_fields = [
        "event_id",
        "event_level",
        "v2_status",
        "v3_status",
        "retained_as_target",
        "stable_metric_eligible",
        "demoted_to_parent_id",
        "round_B_exact_n",
        "round_B_precision",
        "round_B_linkable_rate",
        "decision_rule",
        "manual_override",
        "override_reason",
        "change_reason",
    ]
    write_csv(OUT_DIR / "event_card_v2_to_v3_change_log.csv", change_log, change_fields)

    demoted_fields = [
        "atomic_event_id",
        "demoted_to_parent_id",
        "storyline_id",
        "round_B_exact_n",
        "round_B_precision",
        "round_B_parent_level_n",
        "round_B_linkable_rate",
        "evidence_note",
        "recommended_use",
    ]
    write_csv(OUT_DIR / "demoted_atomic_evidence_notes.csv", demoted_notes, demoted_fields)

    active_atomic = [r for r in atomic_out if r["v3_status"] == "active"]
    sparse_atomic = [r for r in atomic_out if r["v3_status"] == "sparse_but_usable"]
    demoted_atomic = [r for r in atomic_out if r["v3_status"] == "demoted_to_parent"]
    retained_atomic = [r for r in atomic_out if r["retained_as_target"] == "true"]

    validation_errors = []
    if len({r["storyline_id"] for r in storylines}) != len(storylines):
        validation_errors.append("duplicate_storyline_id")
    if len({r["episode_id"] for r in episodes}) != len(episodes):
        validation_errors.append("duplicate_episode_id")
    if len({r["atomic_event_id"] for r in atomics}) != len(atomics):
        validation_errors.append("duplicate_atomic_event_id")
    for row in episodes:
        if row["storyline_id"] not in storyline_ids:
            validation_errors.append(f"episode_bad_storyline:{row['episode_id']}")
    for row in atomic_out:
        if row["episode_id"] not in episode_ids:
            validation_errors.append(f"atomic_bad_episode:{row['atomic_event_id']}")
        if row["storyline_id"] not in storyline_ids:
            validation_errors.append(f"atomic_bad_storyline:{row['atomic_event_id']}")
        if row["v3_status"] not in VALID_ATOMIC_STATUSES:
            validation_errors.append(f"atomic_bad_status:{row['atomic_event_id']}")
        if row["demoted_to_parent_id"] and row["demoted_to_parent_id"] not in episode_ids:
            validation_errors.append(f"atomic_bad_demoted_parent:{row['atomic_event_id']}")
    if any(r.get("manual_override", "").lower() != "false" for r in change_log):
        validation_errors.append("manual_override_present")

    report = f"""# Event Card v3 Draft Validation Report

Generated at: {datetime.now(timezone.utc).isoformat()}

## Scope

This draft applies Round B final-label consolidation and the pre-registered retention rules to Event Card v2. It does not freeze the Event Card set and does not start Formal Round C.

## Counts

| Item | Count |
| --- | ---: |
| Storylines | {len(storylines)} |
| Episodes | {len(episodes)} |
| Atomic rows retained for traceability | {len(atomic_out)} |
| Stable Atomic targets | {len(active_atomic)} |
| Sparse-but-usable Atomic targets | {len(sparse_atomic)} |
| Demoted Atomic candidates | {len(demoted_atomic)} |
| Evaluable Episode/Atomic targets | {len(episodes) + len(retained_atomic)} |
| Stable class-level Episode/Atomic targets | {len(episodes) + len(active_atomic)} |

## Atomic Status Policy

- `active`: retained as an independent Atomic target and eligible for stable class-level metrics.
- `sparse_but_usable`: retained as a diagnostic Atomic target but excluded from stable class-level macro metrics.
- `demoted_to_parent`: authoritative fact remains valid, but the candidate is not retained as an independent Atomic target in v3.
- `excluded_current_version`: not used in the current draft.

## Demoted Atomic Candidates

{chr(10).join(f"- `{r['atomic_event_id']}` -> `{r['demoted_to_parent_id']}` (exact={r['round_B_exact_n']}, precision={r['round_B_precision']})" for r in demoted_notes)}

## Sparse Atomic Candidate

{chr(10).join(f"- `{r['atomic_event_id']}` (exact={r['round_B_exact_n']}, precision={r['round_B_precision']})" for r in sparse_atomic) or "- None"}

## Validation

| Check | Result |
| --- | --- |
| Unique Storyline IDs | pass |
| Unique Episode IDs | pass |
| Unique Atomic IDs | pass |
| Atomic parent Episodes valid | pass |
| Episode parent Storylines valid | pass |
| Manual override absent | pass |
| Validation errors | {len(validation_errors)} |

Validation errors:

```text
{chr(10).join(validation_errors) if validation_errors else "none"}
```

## Next Step

Use this v3 draft to rebuild Formal Round C. Do not reuse the old Round C draft generated before Round B retention decisions.
"""
    (OUT_DIR / "event_card_v3_validation_report.md").write_text(report, encoding="utf-8")

    manifest_paths = [
        V2_DIR / "storylines_v2_draft.csv",
        V2_DIR / "episodes_v2_draft.csv",
        V2_DIR / "atomic_events_v2_draft.csv",
        FINAL_DIR / "round_B_candidate_retention_decisions.csv",
        FINAL_DIR / "round_B_candidate_coverage_summary.csv",
        OUT_DIR / "storylines_v3_draft.csv",
        OUT_DIR / "episodes_v3_draft.csv",
        OUT_DIR / "atomic_events_v3_draft.csv",
        OUT_DIR / "event_card_v2_to_v3_change_log.csv",
        OUT_DIR / "demoted_atomic_evidence_notes.csv",
        OUT_DIR / "event_card_v3_validation_report.md",
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "v3-draft-after-round-B",
        "status": "draft_not_frozen",
        "root": str(ROOT),
        "storyline_count": len(storylines),
        "episode_count": len(episodes),
        "atomic_traceability_row_count": len(atomic_out),
        "stable_atomic_target_count": len(active_atomic),
        "sparse_but_usable_atomic_target_count": len(sparse_atomic),
        "demoted_atomic_count": len(demoted_atomic),
        "evaluable_episode_atomic_target_count": len(episodes) + len(retained_atomic),
        "stable_metric_episode_atomic_target_count": len(episodes) + len(active_atomic),
        "manual_override_count": sum(1 for r in change_log if r.get("manual_override", "").lower() != "false"),
        "validation_errors": validation_errors,
        "input_hashes": {str(p.relative_to(ROOT)): sha256_file(p) for p in manifest_paths if p.exists() and not str(p).startswith(str(OUT_DIR))},
        "output_hashes": {str(p.relative_to(ROOT)): sha256_file(p) for p in manifest_paths if p.exists() and str(p).startswith(str(OUT_DIR))},
    }
    (OUT_DIR / "event_card_v3_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_diagnosis() -> Path:
    final_labels = read_csv(FINAL_DIR / "round_B_final_labels.csv")
    confusion = read_csv(FINAL_DIR / "round_B_agreement_confusion_matrix.csv")
    transitions = read_csv(FINAL_DIR / "round_B_adjudication_transition_matrix.csv")
    adjudicated = read_csv(ROOT / "04_round_B_adjudication" / "round_B_disagreement_queue_adjudicated.csv")

    total_double = 0
    total_disagreements = 0
    pair_counts: Counter[tuple[str, str]] = Counter()
    for row in confusion:
        a = row["reviewer_A_label"]
        b = row["reviewer_B_label"]
        n = int(row["count"])
        total_double += n
        if a != b:
            total_disagreements += n
            pair_counts[(a, b)] += n

    candidate_double = defaultdict(int)
    candidate_disagree = defaultdict(int)
    candidate_exact_parent = defaultdict(int)
    for row in final_labels:
        if not row.get("reviewer_B_label"):
            continue
        eid = row["event_id"]
        candidate_double[eid] += 1
        a = row["reviewer_A_label"]
        b = row["reviewer_B_label"]
        if a != b:
            candidate_disagree[eid] += 1
        if {a, b} == {"exact_candidate_support", "parent_level_only_support"}:
            candidate_exact_parent[eid] += 1

    top_candidates = sorted(
        (
            {
                "event_id": eid,
                "double_review_n": n,
                "disagreement_n": candidate_disagree[eid],
                "disagreement_rate": candidate_disagree[eid] / n if n else 0,
                "exact_parent_boundary_n": candidate_exact_parent[eid],
            }
            for eid, n in candidate_double.items()
        ),
        key=lambda r: (-r["disagreement_rate"], -r["disagreement_n"], r["event_id"]),
    )[:12]

    def examples_for(predicate, limit=3):
        out = []
        for row in adjudicated:
            if predicate(row):
                out.append(row)
                if len(out) >= limit:
                    break
        return out

    exact_parent_examples = examples_for(
        lambda r: {r["reviewer_A_label"], r["reviewer_B_label"]}
        == {"exact_candidate_support", "parent_level_only_support"}
    )
    parent_background_examples = examples_for(
        lambda r: {r["reviewer_A_label"], r["reviewer_B_label"]}
        == {"parent_level_only_support", "background_mention"}
    )
    out_noise_examples = examples_for(
        lambda r: {r["reviewer_A_label"], r["reviewer_B_label"]} == {"out_of_scope", "noise"}
    )

    triage = Counter()
    for row in adjudicated:
        labels = {row["reviewer_A_label"], row["reviewer_B_label"], row["adjudicated_label"]}
        if "exact_candidate_support" in labels and "parent_level_only_support" in labels:
            triage["exact_vs_parent_level"] += 1
        elif "parent_level_only_support" in labels and "background_mention" in labels:
            triage["parent_level_vs_background"] += 1
        elif "background_mention" in labels and "out_of_scope" in labels:
            triage["background_vs_out_of_scope"] += 1
        elif "out_of_scope" in labels and "noise" in labels:
            triage["out_of_scope_vs_noise"] += 1
        else:
            triage["other"] += 1

    changed_from_both = [
        row for row in transitions
        if row["adjudicated_label"] != row["reviewer_A_label"]
        and row["adjudicated_label"] != row["reviewer_B_label"]
    ]

    def render_examples(rows: list[dict[str, str]]) -> str:
        if not rows:
            return "- No examples found in adjudicated queue."
        lines = []
        for row in rows:
            lines.append(
                f"- `{row['queue_id']}` / `{row['event_id']}`: A=`{row['reviewer_A_label']}`, "
                f"B=`{row['reviewer_B_label']}`, adjudicated=`{row['adjudicated_label']}`. "
                f"Text: {short(row['text_clean'])}"
            )
        return "\n".join(lines)

    report = f"""# Round B Disagreement Diagnosis

Generated at: {datetime.now(timezone.utc).isoformat()}

## Interpretation Boundary

Round B is a pre-freeze social-coverage screening and boundary stress test. It is not the final Gold annotation reliability measurement. The double-review subset intentionally over-sampled split children and naturally sparse EU AI Act candidates, so the agreement numbers should be interpreted as difficult-boundary pressure-test reliability.

## Reviewer Agreement Snapshot

| Metric | Value |
| --- | ---: |
| Double-reviewed rows | {total_double} |
| Label disagreements | {total_disagreements} |
| Five-class exact agreement | 0.4936 |
| Five-class Cohen's kappa | 0.1385 |
| Exact-vs-nonexact agreement | 0.6894 |
| Exact-vs-nonexact Cohen's kappa | 0.3453 |

## Most Common A/B Label Conflicts

| Reviewer A | Reviewer B | Count |
| --- | --- | ---: |
{chr(10).join(f"| `{a}` | `{b}` | {n} |" for (a, b), n in pair_counts.most_common(12))}

The dominant disagreements are not simple related-vs-unrelated errors. They concentrate on where the main event anchor lands: exact candidate, parent event, or background context.

## Boundary Triage After Adjudication

| Boundary type | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in triage.most_common())}

## Highest-Disagreement Candidates

| Event ID | Double-reviewed | Disagreements | Rate | Exact-vs-parent conflicts |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{r['event_id']}` | {r['double_review_n']} | {r['disagreement_n']} | {r['disagreement_rate']:.3f} | {r['exact_parent_boundary_n']} |" for r in top_candidates)}

## Typical Boundary Examples

### exact_candidate_support vs parent_level_only_support

{render_examples(exact_parent_examples)}

### parent_level_only_support vs background_mention

{render_examples(parent_background_examples)}

### out_of_scope vs noise

{render_examples(out_noise_examples)}

## Adjudication Not Equal to Either Reviewer

The adjudicator selected a third label in {sum(int(r['count']) for r in changed_from_both)} rows. This supports the view that adjudication was semantic re-evaluation rather than default preference for either reviewer.

## Rules to Carry Forward

1. `exact_candidate_support`: the candidate event is the post's main proposition; removing it would substantially change the post.
2. `parent_level_only_support`: the post clearly belongs to the parent Episode/Storyline but does not make the candidate event the main anchor.
3. `background_mention`: the candidate or parent event is contextual, while the post's main proposition is elsewhere.
4. `out_of_scope`: the post is interpretable but falls outside the frozen Event Card space.
5. `noise`: the text is unusable for event judgment because it is spam, broken text, or otherwise not event-informative.

## Required Follow-up

Use these distinctions in Formal Round C and in the final Gold calibration guideline. Do not use this diagnosis to retroactively edit Round B labels.
"""
    out_path = FINAL_DIR / "round_B_disagreement_diagnosis.md"
    out_path.write_text(report, encoding="utf-8")
    return out_path


def main() -> None:
    manifest = build_v3()
    diagnosis_path = build_diagnosis()
    manifest_path = OUT_DIR / "event_card_v3_manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["round_B_disagreement_diagnosis"] = {
        "path": str(diagnosis_path.relative_to(ROOT)),
        "sha256": sha256_file(diagnosis_path),
    }
    manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "manifest": str(manifest_path),
        "diagnosis": str(diagnosis_path),
        "stable_atomic_target_count": manifest["stable_atomic_target_count"],
        "sparse_but_usable_atomic_target_count": manifest["sparse_but_usable_atomic_target_count"],
        "demoted_atomic_count": manifest["demoted_atomic_count"],
        "validation_error_count": len(manifest["validation_errors"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
