import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
FC = BASE / "13_event_card_v3_2_freeze_candidate"
OUT = BASE / "14_event_card_v3_2_frozen"
PILOT_EVENT_CARDS = Path(r"E:\blue_bird\download_data\理论测试集\event_cards")

FC_FILES = {
    "storylines": "storylines_v3_2_freeze_candidate.csv",
    "episodes": "episodes_v3_2_freeze_candidate.csv",
    "atomic_events": "atomic_events_v3_2_freeze_candidate.csv",
    "policy": "IFT2_generic_loss_fallback_policy.md",
    "c3_note": "C3_invalidity_and_C3b_sparsity_note.md",
    "validation_status": "event_card_validation_status.csv",
    "report": "event_card_v3_2_freeze_candidate_report.md",
    "manifest": "event_card_v3_2_freeze_candidate_manifest.json",
}

FROZEN_NAMES = {
    "storylines": "storylines_v3_2_frozen.csv",
    "episodes": "episodes_v3_2_frozen.csv",
    "atomic_events": "atomic_events_v3_2_frozen.csv",
    "policy": "IFT2_generic_loss_fallback_policy.md",
    "c3_note": "C3_invalidity_and_C3b_sparsity_note.md",
    "validation_status": "event_card_validation_status_frozen.csv",
    "report": "event_card_v3_2_freeze_report.md",
}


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


def unique_check(rows: list[dict], field: str) -> list[str]:
    counts = Counter(r.get(field, "") for r in rows)
    return [k for k, v in counts.items() if not k or v > 1]


def add_fields(fields: list[str], extra: list[str]) -> list[str]:
    out = list(fields)
    for field in extra:
        if field not in out:
            out.append(field)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fc_manifest_path = FC / FC_FILES["manifest"]
    fc_manifest = json.loads(fc_manifest_path.read_text(encoding="utf-8"))

    errors = []
    file_hash_check = {}
    for key, name in FC_FILES.items():
        path = FC / name
        if not path.exists():
            errors.append(f"missing freeze candidate file: {name}")
            continue
        actual = sha256_file(path)
        expected = None
        if key == "manifest":
            expected = actual
        else:
            expected = fc_manifest.get("output_hashes", {}).get(name)
        ok = expected == actual
        file_hash_check[name] = {"expected": expected, "actual": actual, "ok": ok}
        if not ok:
            errors.append(f"hash mismatch: {name}")

    story_rows, story_fields = read_csv(FC / FC_FILES["storylines"])
    ep_rows, ep_fields = read_csv(FC / FC_FILES["episodes"])
    ae_rows, ae_fields = read_csv(FC / FC_FILES["atomic_events"])
    validation_rows, validation_fields = read_csv(FC / FC_FILES["validation_status"])

    story_id_field = "storyline_id"
    ep_id_field = "episode_id"
    ae_id_field = "atomic_event_id"

    for dup in unique_check(story_rows, story_id_field):
        errors.append(f"duplicate/missing storyline_id: {dup}")
    for dup in unique_check(ep_rows, ep_id_field):
        errors.append(f"duplicate/missing episode_id: {dup}")
    for dup in unique_check(ae_rows, ae_id_field):
        errors.append(f"duplicate/missing atomic_event_id: {dup}")

    story_ids = {r[story_id_field] for r in story_rows}
    ep_ids = {r[ep_id_field] for r in ep_rows}
    ae_ids = {r[ae_id_field] for r in ae_rows}
    for row in ep_rows:
        if row.get("storyline_id") not in story_ids:
            errors.append(f"episode parent storyline invalid: {row.get(ep_id_field)} -> {row.get('storyline_id')}")
    for row in ae_rows:
        if row.get("episode_id") not in ep_ids:
            errors.append(f"atomic parent episode invalid: {row.get(ae_id_field)} -> {row.get('episode_id')}")
        demoted_parent = row.get("demoted_to_parent_id", "")
        if demoted_parent and demoted_parent not in ep_ids:
            errors.append(f"demoted_to_parent invalid: {row.get(ae_id_field)} -> {demoted_parent}")

    allowed_status = {"active", "sparse_but_usable", "demoted_to_episode", "demoted_to_parent", "removed", "merged", ""}
    status_counts = Counter()
    manual_override_count = 0
    stable_atomic_targets = 0
    sparse_atomic = 0
    demoted_atomic = 0
    active_atomic = 0
    for row in ae_rows:
        status = row.get("v3_status", "")
        status_counts[status] += 1
        if status not in allowed_status:
            errors.append(f"illegal v3_status: {row.get(ae_id_field)} -> {status}")
        if (row.get("manual_override", "").strip().lower()) == "true":
            manual_override_count += 1
        if row.get("retained_as_target", "").strip().lower() == "true" and row.get("stable_metric_eligible", "").strip().lower() == "true":
            stable_atomic_targets += 1
        if status == "active":
            active_atomic += 1
        if status == "sparse_but_usable":
            sparse_atomic += 1
        if status in {"demoted_to_episode", "demoted_to_parent"}:
            demoted_atomic += 1
    if manual_override_count != 0:
        errors.append(f"manual_override_count != 0: {manual_override_count}")

    stable_episode_targets = len(ep_rows)
    evaluable_episode_atomic_targets = len(ep_rows) + active_atomic + sparse_atomic
    stable_metric_targets = len(ep_rows) + stable_atomic_targets
    expected_metrics = {
        "stable_episode_targets": 14,
        "active_atomic_targets": 16,
        "sparse_but_usable_atomic": 1,
        "demoted_atomic_candidates": 6,
        "evaluable_episode_atomic_targets": 31,
        "stable_metric_targets": 30,
    }
    actual_metrics = {
        "stable_episode_targets": stable_episode_targets,
        "active_atomic_targets": active_atomic,
        "sparse_but_usable_atomic": sparse_atomic,
        "demoted_atomic_candidates": demoted_atomic,
        "evaluable_episode_atomic_targets": evaluable_episode_atomic_targets,
        "stable_metric_targets": stable_metric_targets,
    }
    for key, expected in expected_metrics.items():
        if actual_metrics[key] != expected:
            errors.append(f"metric count mismatch {key}: expected {expected}, actual {actual_metrics[key]}")

    ae_by_id = {r[ae_id_field]: r for r in ae_rows}
    ep_by_id = {r[ep_id_field]: r for r in ep_rows}
    for aeid in ["AE33_04A_IFT2_SUPER_HEAVY_LOSS", "AE33_04B_IFT2_SHIP_LOSS"]:
        row = ae_by_id.get(aeid)
        if not row:
            errors.append(f"missing IFT2 atomic: {aeid}")
            continue
        checks = {
            "boundary_validation_status": "explicit_stage_validated",
            "generic_fallback_validation": "insufficient_natural_samples",
            "generic_fallback_policy": "parent_episode_only",
        }
        for field, expected in checks.items():
            if row.get(field) != expected:
                errors.append(f"IFT2 policy mismatch {aeid}.{field}: {row.get(field)} != {expected}")
    ep33 = ep_by_id.get("EP33_02_STARSHIP_IFT2")
    if not ep33:
        errors.append("missing EP33_02_STARSHIP_IFT2")
    elif ep33.get("accepts_stage_unresolved_loss_mentions") != "true":
        errors.append("EP33_02 accepts_stage_unresolved_loss_mentions != true")

    # Freeze files: copy candidate content into frozen names and set frozen status/version fields.
    story_extra = ["event_card_version", "freeze_status", "frozen_at"]
    ep_extra = ["event_card_version", "freeze_status", "frozen_at"]
    ae_extra = ["event_card_version", "freeze_status", "frozen_at"]
    frozen_at = datetime.now(timezone.utc).isoformat()
    for row in story_rows:
        row["event_card_version"] = "event_card_v3.2"
        row["freeze_status"] = "frozen"
        row["frozen_at"] = frozen_at
    for row in ep_rows:
        row["event_card_version"] = "event_card_v3.2"
        row["freeze_status"] = "frozen"
        row["frozen_at"] = frozen_at
    for row in ae_rows:
        row["event_card_version"] = "event_card_v3.2"
        row["freeze_status"] = "frozen"
        row["frozen_at"] = frozen_at
    story_fields = add_fields(story_fields, story_extra)
    ep_fields = add_fields(ep_fields, ep_extra)
    ae_fields = add_fields(ae_fields, ae_extra)

    story_out = OUT / FROZEN_NAMES["storylines"]
    ep_out = OUT / FROZEN_NAMES["episodes"]
    ae_out = OUT / FROZEN_NAMES["atomic_events"]
    validation_out = OUT / FROZEN_NAMES["validation_status"]
    write_csv(story_out, story_rows, story_fields)
    write_csv(ep_out, ep_rows, ep_fields)
    write_csv(ae_out, ae_rows, ae_fields)
    write_csv(validation_out, validation_rows, validation_fields)
    shutil.copy2(FC / FC_FILES["policy"], OUT / FROZEN_NAMES["policy"])
    shutil.copy2(FC / FC_FILES["c3_note"], OUT / FROZEN_NAMES["c3_note"])

    freeze_report = OUT / FROZEN_NAMES["report"]
    freeze_report.write_text(
        "\n".join(
            [
                "# Event Card v3.2 Freeze Report",
                "",
                "## Status",
                "",
                "version = event_card_v3.2",
                "status = frozen",
                f"frozen_at = {frozen_at}",
                "",
                "## Final Checks",
                "",
                f"- Freeze candidate hash mismatches: {sum(1 for v in file_hash_check.values() if not v['ok'])}",
                f"- Validation errors: {len(errors)}",
                f"- Storylines: {len(story_rows)}",
                f"- Episodes: {len(ep_rows)}",
                f"- Atomic trace rows: {len(ae_rows)}",
                f"- Active Atomic targets: {active_atomic}",
                f"- Sparse diagnostic Atomic targets: {sparse_atomic}",
                f"- Demoted Atomic candidates: {demoted_atomic}",
                f"- Manual overrides: {manual_override_count}",
                f"- Evaluable Episode/Atomic targets: {evaluable_episode_atomic_targets}",
                f"- Stable metric targets: {stable_metric_targets}",
                "",
                "## IFT2 Policy",
                "",
                "AE33_04A and AE33_04B remain separate Atomic Events for explicit stage-specific loss mentions. Generic IFT2 loss propositions with unresolved stage evidence fall back to EP33_02 episode_only. General IFT2 launch or hot-staging discussion without a loss proposition does not support the loss boundary.",
                "",
                "## Post-Freeze Policy",
                "",
                "After this freeze, Event IDs, parent-child relations, Atomic boundaries, candidate additions/removals, and Event Card semantics must not be changed in place. Any change requires a new version, e.g. v3.3, with changelog and affected annotation regeneration.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    output_files = [
        story_out,
        ep_out,
        ae_out,
        validation_out,
        OUT / FROZEN_NAMES["policy"],
        OUT / FROZEN_NAMES["c3_note"],
        freeze_report,
    ]
    frozen_manifest = {
        "version": "event_card_v3.2",
        "status": "frozen",
        "frozen_at": frozen_at,
        "event_ids_changed": False,
        "candidate_structure_changed": False,
        "semantic_changes_after_freeze": False,
        "change_policy": "version bump and changelog required; do not overwrite v3.2",
        "storyline_count": len(story_rows),
        "episode_count": len(ep_rows),
        "atomic_trace_row_count": len(ae_rows),
        "stable_episode_targets": stable_episode_targets,
        "active_atomic_targets": active_atomic,
        "sparse_but_usable_atomic": sparse_atomic,
        "demoted_atomic_candidates": demoted_atomic,
        "evaluable_episode_atomic_targets": evaluable_episode_atomic_targets,
        "stable_metric_targets": stable_metric_targets,
        "manual_override_count": manual_override_count,
        "IFT2_generic_loss_policy": "parent_episode_only",
        "C3_status": "invalid_for_intended_fallback_test",
        "C3b_threshold_retest_conducted": False,
        "C3b_jointly_eligible_n": 4,
        "C3b_max_possible_after_dispute_inclusion_n": 7,
        "freeze_candidate_file_hash_check": file_hash_check,
        "validation_error_count": len(errors),
        "validation_errors": errors,
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.exists()},
    }
    manifest_out = OUT / "event_card_v3_2_frozen_manifest.json"
    manifest_out.write_text(json.dumps(frozen_manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    # Registry for all six storylines. Pilot files are referenced only, not copied or edited.
    pilot_manifest = PILOT_EVENT_CARDS / "event_card_version.json"
    pilot_hash = sha256_file(pilot_manifest) if pilot_manifest.exists() else ""
    pilot_version = ""
    if pilot_manifest.exists():
        try:
            pilot_version = json.loads(pilot_manifest.read_text(encoding="utf-8")).get("version", "")
        except Exception:
            pilot_version = "unknown"
    registry_rows = [
        {
            "registry_scope": "pilot_frozen_registry",
            "storyline_id": "SL22_QATAR",
            "source_version": pilot_version or "v0.1-pilot",
            "source_directory": str(PILOT_EVENT_CARDS),
            "source_manifest": str(pilot_manifest),
            "source_manifest_sha256": pilot_hash,
            "copy_policy": "referenced_not_copied_or_edited",
        },
        {
            "registry_scope": "pilot_frozen_registry",
            "storyline_id": "SL26_USA",
            "source_version": pilot_version or "v0.1-pilot",
            "source_directory": str(PILOT_EVENT_CARDS),
            "source_manifest": str(pilot_manifest),
            "source_manifest_sha256": pilot_hash,
            "copy_policy": "referenced_not_copied_or_edited",
        },
    ]
    for sid in ["SL24_CROWDSTRIKE_OUTAGE", "SL23_VISION_PRO_ROLLOUT", "SL23_STARSHIP_FLIGHT_TESTS", "SL24_EU_AI_ACT"]:
        registry_rows.append(
            {
                "registry_scope": "expansion_frozen_registry",
                "storyline_id": sid,
                "source_version": "event_card_v3.2",
                "source_directory": str(OUT),
                "source_manifest": str(manifest_out),
                "source_manifest_sha256": sha256_file(manifest_out),
                "copy_policy": "frozen_expansion_event_cards",
            }
        )
    registry_fields = [
        "registry_scope",
        "storyline_id",
        "source_version",
        "source_directory",
        "source_manifest",
        "source_manifest_sha256",
        "copy_policy",
    ]
    registry_csv = OUT / "event_card_registry_6storyline_v1.0_frozen.csv"
    write_csv(registry_csv, registry_rows, registry_fields)
    registry_json = OUT / "event_card_registry_6storyline_v1.0_frozen.json"
    registry_json.write_text(
        json.dumps(
            {
                "version": "event_card_registry_6storyline_v1.0",
                "status": "frozen",
                "created_at": frozen_at,
                "pilot_storylines": ["SL22_QATAR", "SL26_USA"],
                "expansion_storylines": [
                    "SL24_CROWDSTRIKE_OUTAGE",
                    "SL23_VISION_PRO_ROLLOUT",
                    "SL23_STARSHIP_FLIGHT_TESTS",
                    "SL24_EU_AI_ACT",
                ],
                "records": registry_rows,
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Update manifest with registry hashes after registry creation.
    frozen_manifest["registry_hashes"] = {
        registry_csv.name: sha256_file(registry_csv),
        registry_json.name: sha256_file(registry_json),
    }
    manifest_out.write_text(json.dumps(frozen_manifest, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "validation_error_count": len(errors),
        **actual_metrics,
        "manual_override_count": manual_override_count,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
