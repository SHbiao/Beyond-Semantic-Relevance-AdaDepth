import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
V32 = BASE / "10_event_card_v3_2_fallback_rule_clarification"
C3 = BASE / "11_round_C3_IFT2_ambiguous_fallback_retest_package"
C3B = BASE / "12_round_C3b_IFT2_generic_loss_eligibility"
OUT = BASE / "13_event_card_v3_2_freeze_candidate"

STORY_IN = V32 / "storylines_v3_2_draft.csv"
EP_IN = V32 / "episodes_v3_2_draft.csv"
AE_IN = V32 / "atomic_events_v3_2_draft.csv"
C3B_METRICS = C3B / "round_C3b_eligibility_evaluation" / "round_C3b_eligibility_metrics.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> tuple[list[dict], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def add_fields(fields: list[str], extra: list[str]) -> list[str]:
    out = list(fields)
    for field in extra:
        if field not in out:
            out.append(field)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    story_rows, story_fields = read_csv(STORY_IN)
    ep_rows, ep_fields = read_csv(EP_IN)
    ae_rows, ae_fields = read_csv(AE_IN)
    metrics = json.loads(C3B_METRICS.read_text(encoding="utf-8"))

    for row in story_rows:
        row["event_card_candidate_version"] = "v3.2-freeze-candidate"
        row["freeze_candidate_status"] = "freeze_candidate"

    ep_extra = [
        "event_card_candidate_version",
        "freeze_candidate_status",
        "accepts_stage_unresolved_loss_mentions",
        "stage_unresolved_loss_policy",
    ]
    for row in ep_rows:
        row["event_card_candidate_version"] = "v3.2-freeze-candidate"
        row["freeze_candidate_status"] = "freeze_candidate"
        if row.get("episode_id") == "EP33_02_STARSHIP_IFT2":
            row["accepts_stage_unresolved_loss_mentions"] = "true"
            row["stage_unresolved_loss_policy"] = (
                "IFT2 loss proposition with insufficient stage-specific evidence is assigned to EP33_02 episode_only; "
                "general IFT2 launch/hot-staging discussion without loss proposition does not support AE33_04A/B."
            )
        else:
            row["accepts_stage_unresolved_loss_mentions"] = "false"
            row["stage_unresolved_loss_policy"] = ""

    ae_extra = [
        "event_card_candidate_version",
        "freeze_candidate_status",
        "boundary_validation_status",
        "generic_fallback_validation",
        "generic_fallback_policy",
        "stable_metric_eligibility_note",
    ]
    for row in ae_rows:
        row["event_card_candidate_version"] = "v3.2-freeze-candidate"
        row["freeze_candidate_status"] = "freeze_candidate"
        aeid = row.get("atomic_event_id")
        if aeid in {"AE33_04A_IFT2_SUPER_HEAVY_LOSS", "AE33_04B_IFT2_SHIP_LOSS"}:
            row["boundary_validation_status"] = "explicit_stage_validated"
            row["generic_fallback_validation"] = "insufficient_natural_samples"
            row["generic_fallback_policy"] = "parent_episode_only"
            row["stable_metric_eligibility_note"] = (
                "Explicit stage cases are validated; generic stage-unresolved IFT2 loss expressions are policy-defined "
                "and empirically sparse, not threshold-retest evaluated."
            )
        else:
            row["boundary_validation_status"] = row.get("boundary_validation_status", "")
            row["generic_fallback_validation"] = row.get("generic_fallback_validation", "")
            row["generic_fallback_policy"] = row.get("generic_fallback_policy", "")
            row["stable_metric_eligibility_note"] = row.get("stable_metric_eligibility_note", "")

    story_fields = add_fields(story_fields, ["event_card_candidate_version", "freeze_candidate_status"])
    ep_fields = add_fields(ep_fields, ep_extra)
    ae_fields = add_fields(ae_fields, ae_extra)

    story_out = OUT / "storylines_v3_2_freeze_candidate.csv"
    ep_out = OUT / "episodes_v3_2_freeze_candidate.csv"
    ae_out = OUT / "atomic_events_v3_2_freeze_candidate.csv"
    write_csv(story_out, story_rows, story_fields)
    write_csv(ep_out, ep_rows, ep_fields)
    write_csv(ae_out, ae_rows, ae_fields)

    policy = OUT / "IFT2_generic_loss_fallback_policy.md"
    policy.write_text(
        "\n".join(
            [
                "# IFT2 Generic Loss Fallback Policy",
                "",
                "Scope: AE33_04A_IFT2_SUPER_HEAVY_LOSS and AE33_04B_IFT2_SHIP_LOSS.",
                "",
                "Operational rules:",
                "",
                "1. Explicit `booster`, `Super Heavy`, `first stage`, or `lower stage` loss evidence -> AE33_04A.",
                "2. Explicit `Ship`, `upper stage`, `second stage`, `stage 2`, or Starship spacecraft loss/contact-loss evidence -> AE33_04B.",
                "3. Explicit loss of both stages -> multi-event / supports_both.",
                "4. IFT2 loss proposition is clear but stage-specific evidence is insufficient -> EP33_02 episode_only / supports_shared_parent_only.",
                "5. General IFT2, launch, liftoff, hot-staging, visual, or cadence discussion without a loss proposition -> does not support AE33_04A/B vehicle-loss boundaries.",
                "6. Do not infer the upper-stage Ship from the general `Starship` brand/system term alone.",
                "",
                "Validation status:",
                "",
                "The rule is operationally specified and conservative, but the generic stage-unresolved loss expression did not receive a threshold-based independent retest because strictly eligible natural posts were too sparse.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    c3b_note = OUT / "C3_invalidity_and_C3b_sparsity_note.md"
    c3b_note.write_text(
        "\n".join(
            [
                "# C3 Invalidity and C3b Sparsity Note",
                "",
                "## C3",
                "",
                "status = invalid_for_intended_fallback_test",
                "reason = sample_scope_contamination",
                "",
                "C3 selected generic Starship/IFT2 references without requiring a loss-event proposition. Most disagreements reflected general IFT2 launch, hot-staging, visual, or cadence discussion rather than generic stage-unresolved vehicle-loss expressions.",
                "",
                "C3 is therefore retained as a diagnostic that `belongs to IFT2 Episode` is not equivalent to `supports AE33_04A/B vehicle-loss parent boundary`, but it is not counted as an Event Card pass/fail gate.",
                "",
                "## C3b Eligibility Audit",
                "",
                f"- Candidate rows screened: {metrics['unique_ids']}",
                f"- Validation errors: {metrics['validation_error_count']}",
                f"- A/B jointly eligible rows: {metrics['both_eligible_for_C3b_n']}",
                f"- Reviewer A eligible rows: {metrics['reviewer_A_eligible_for_C3b_n']}",
                f"- Reviewer B eligible rows: {metrics['reviewer_B_eligible_for_C3b_n']}",
                f"- Maximum possible eligible rows after all disputes are included: {metrics['max_possible_after_eligibility_adjudication_n']}",
                "- Pre-registered minimum for threshold-based C3b retest: 8",
                "",
                "Decision: threshold-based C3b is not conducted. The strict natural sample pool is too sparse, and loosening the predicate would reintroduce sample-scope contamination.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    validation_rows = [
        {
            "event_id": "AE33_04A_IFT2_SUPER_HEAVY_LOSS",
            "event_level": "atomic_event",
            "boundary_validation_status": "explicit_stage_validated",
            "generic_fallback_validation": "insufficient_natural_samples",
            "generic_fallback_policy": "parent_episode_only",
            "threshold_based_C3b_conducted": "false",
            "C3_status": "invalid_for_intended_fallback_test",
            "C3b_jointly_eligible_n": metrics["both_eligible_for_C3b_n"],
            "C3b_max_possible_after_dispute_inclusion_n": metrics["max_possible_after_eligibility_adjudication_n"],
            "validation_note": "Keep Atomic for explicit Super Heavy/booster/first-stage loss mentions; generic IFT2 loss without stage evidence falls back to EP33_02.",
        },
        {
            "event_id": "AE33_04B_IFT2_SHIP_LOSS",
            "event_level": "atomic_event",
            "boundary_validation_status": "explicit_stage_validated",
            "generic_fallback_validation": "insufficient_natural_samples",
            "generic_fallback_policy": "parent_episode_only",
            "threshold_based_C3b_conducted": "false",
            "C3_status": "invalid_for_intended_fallback_test",
            "C3b_jointly_eligible_n": metrics["both_eligible_for_C3b_n"],
            "C3b_max_possible_after_dispute_inclusion_n": metrics["max_possible_after_eligibility_adjudication_n"],
            "validation_note": "Keep Atomic for explicit Ship/upper-stage/second-stage loss or contact-loss mentions; generic IFT2 loss without stage evidence falls back to EP33_02.",
        },
        {
            "event_id": "EP33_02_STARSHIP_IFT2",
            "event_level": "episode",
            "boundary_validation_status": "accepts_stage_unresolved_loss_mentions",
            "generic_fallback_validation": "policy_defined",
            "generic_fallback_policy": "episode_only",
            "threshold_based_C3b_conducted": "false",
            "C3_status": "invalid_for_intended_fallback_test",
            "C3b_jointly_eligible_n": metrics["both_eligible_for_C3b_n"],
            "C3b_max_possible_after_dispute_inclusion_n": metrics["max_possible_after_eligibility_adjudication_n"],
            "validation_note": "Accepts IFT2 loss propositions whose vehicle stage cannot be resolved; general IFT2 discussion without loss proposition remains non-support for AE33_04A/B.",
        },
    ]
    validation_status = OUT / "event_card_validation_status.csv"
    write_csv(
        validation_status,
        validation_rows,
        [
            "event_id",
            "event_level",
            "boundary_validation_status",
            "generic_fallback_validation",
            "generic_fallback_policy",
            "threshold_based_C3b_conducted",
            "C3_status",
            "C3b_jointly_eligible_n",
            "C3b_max_possible_after_dispute_inclusion_n",
            "validation_note",
        ],
    )

    report = OUT / "event_card_v3_2_freeze_candidate_report.md"
    report.write_text(
        "\n".join(
            [
                "# Event Card v3.2 Freeze Candidate Report",
                "",
                "## Scope",
                "",
                f"- Storylines: {len(story_rows)}",
                f"- Episodes: {len(ep_rows)}",
                f"- Atomic trace rows: {len(ae_rows)}",
                "- Event IDs changed: false",
                "- Candidate structure changed from v3.2 draft: false",
                "",
                "## IFT2 Boundary Decision",
                "",
                "AE33_04A and AE33_04B remain separate Atomic Events for explicit stage-specific loss mentions.",
                "Generic IFT2 loss expressions with unresolved stage evidence are assigned to the parent Episode EP33_02.",
                "General IFT2 launch, liftoff, hot-staging, visual, or cadence discussion without a loss proposition does not support the AE33_04A/B loss boundary.",
                "",
                "## Validation Evidence",
                "",
                "- Round C found one systematic boundary issue involving generic `rocket` references across AE33_04A/B.",
                "- v3.1 clarified explicit booster vs Ship stage wording.",
                "- C2 showed explicit-stage and both-stage cases are largely stable; remaining ambiguity concerns generic stage-unresolved references.",
                "- C3 was invalid for the intended fallback test because of sample-scope contamination.",
                f"- C3b eligibility audit screened {metrics['unique_ids']} strict candidates.",
                f"- Jointly eligible natural generic-loss rows: {metrics['both_eligible_for_C3b_n']}.",
                f"- Maximum possible after including all eligibility disputes: {metrics['max_possible_after_eligibility_adjudication_n']}.",
                "- Threshold-based C3b was not conducted because the strict natural sample pool is below the pre-registered minimum of 8.",
                "",
                "## Freeze-Candidate Conclusion",
                "",
                "No Event Card structural defect is identified. The low-frequency generic-loss fallback is policy-defined, empirically sparse, and handled conservatively by parent-Episode fallback rather than evidence-free Atomic downlinking.",
                "",
                "Recommended next step: optional final version-chain check, then freeze Event Card v3.2 and start final Gold calibration.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    output_files = [story_out, ep_out, ae_out, policy, c3b_note, validation_status, report]
    input_files = [
        STORY_IN, EP_IN, AE_IN, C3B_METRICS,
        C3B / "round_C3b_eligibility_evaluation" / "round_C3b_eligibility_evaluation_report.md",
        C3 / "round_C3_evaluation" / "round_C3_evaluation_report.md",
    ]
    manifest = {
        "version": "event_card_v3.2_freeze_candidate",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "freeze_candidate",
        "event_ids_changed": False,
        "candidate_structure_changed": False,
        "event_card_source_version": "v3.2-draft",
        "storyline_count": len(story_rows),
        "episode_count": len(ep_rows),
        "atomic_trace_row_count": len(ae_rows),
        "IFT2_generic_loss_policy": "parent_episode_only",
        "C3_status": "invalid_for_intended_fallback_test",
        "C3b_threshold_retest_conducted": False,
        "C3b_metrics": {
            "candidate_rows_screened": metrics["unique_ids"],
            "jointly_eligible": metrics["both_eligible_for_C3b_n"],
            "max_possible_after_dispute_inclusion": metrics["max_possible_after_eligibility_adjudication_n"],
            "pre_registered_minimum": 8,
        },
        "input_hashes": {p.name: sha256_file(p) for p in input_files if p.exists()},
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.exists()},
    }
    manifest_path = OUT / "event_card_v3_2_freeze_candidate_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
