import csv
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
C3_DIR = BASE / "11_round_C3_IFT2_ambiguous_fallback_retest_package"
OUT = BASE / "12_round_C3b_IFT2_generic_loss_eligibility"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
V32 = BASE / "10_event_card_v3_2_fallback_rule_clarification"


IFT2_QUERY_IDS = {
    "Q33-02A_STARSHIP_IFT2_EPISODE",
    "Q33-02B_STARSHIP_IFT2_HOT_STAGING_ATOMIC",
    "QH-04_Starship_Cross_Flight_Test_hard",
}

IFT2_PATTERNS = [
    r"\bift[-\s]?2\b",
    r"\bsecond integrated flight test\b",
    r"\bsecond test flight\b",
    r"\b2nd integrated flight test\b",
    r"\bnov(?:ember)?\s+18\b",
    r"\b11/18/2023\b",
    r"\bb9/s25\b",
    r"\bship\s*25\b",
    r"\bbooster\s*9\b",
]

LOSS_PATTERNS = [
    r"\bexplod(?:e|ed|es|ing)\b",
    r"\bblew up\b",
    r"\bblown up\b",
    r"\bwas lost\b",
    r"\blost\b",
    r"\bdestroy(?:ed|s|ing)?\b",
    r"\bdisintegrat(?:ed|es|ing|ion)\b",
    r"\bself[-\s]?destruct(?:ed|s|ion)?\b",
    r"\bflight terminat(?:ed|ion)\b",
    r"\bterminated\b",
    r"\blost contact\b",
    r"\bcontact (?:was )?lost\b",
    r"\bfailed after separation\b",
    r"\bending in an explosion\b",
    r"\bended in an explosion\b",
    r"\bended with an explosion\b",
    r"\bended in explosion\b",
    r"\bended with explosion\b",
    r"\bended in a .*explosion\b",
    r"\bending with an explosion\b",
    r"\bended .*explosion\b",
    r"\bending .*explosion\b",
    r"\brapid unscheduled disassembly\b",
    r"\brud\b",
    r"\bfailed\b",
    r"\bfailure\b",
]

BOOSTER_STAGE_PATTERNS = [
    r"\bsuper heavy\b",
    r"\bbooster\b",
    r"\bfirst stage\b",
    r"\blower stage\b",
    r"\bb9\b",
]

SHIP_STAGE_PATTERNS = [
    r"\bship\b",
    r"\bupper stage\b",
    r"\bsecond stage\b",
    r"\bstage 2\b",
    r"\bs25\b",
    r"\bstarship spacecraft\b",
]

GENERAL_IFT2_EXCLUSION_PATTERNS = [
    r"\blaunched\b",
    r"\bliftoff\b",
    r"\bhot[-\s]?stag(?:e|ing)\b",
    r"\bseparation\b",
    r"\bview\b",
    r"\brender\b",
    r"\bengine(?:s)? ignited\b",
    r"\bgap between\b",
    r"\bnext flight\b",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_patterns(text: str, patterns: list[str]) -> list[str]:
    low = text.lower()
    hits = []
    for pat in patterns:
        if re.search(pat, low, flags=re.I):
            hits.append(pat)
    return hits


def has_any_query(row: dict, query_ids: set[str]) -> bool:
    ids = set()
    primary = row.get("primary_query_id") or row.get("canonical_query_id") or ""
    if primary:
        ids.add(primary)
    for key in ("source_query_ids", "affected_query_ids"):
        value = row.get(key)
        if isinstance(value, list):
            ids.update(value)
    return bool(ids & query_ids)


def stage_resolution(text: str) -> tuple[bool, bool, list[str], list[str]]:
    booster_hits = find_patterns(text, BOOSTER_STAGE_PATTERNS)
    ship_hits = find_patterns(text, SHIP_STAGE_PATTERNS)
    # Avoid treating the brand/system word "Starship" as a Ship-stage cue.
    return bool(booster_hits), bool(ship_hits), booster_hits, ship_hits


def classify_candidate(row: dict) -> dict | None:
    text = row.get("text_clean") or row.get("text_raw") or ""
    if not text.strip():
        return None

    is_starship = row.get("canonical_storyline_id") == "SL23_STARSHIP_FLIGHT_TESTS" or "starship" in text.lower()
    if not is_starship:
        return None

    query_hit = has_any_query(row, IFT2_QUERY_IDS)
    ift2_hits = find_patterns(text, IFT2_PATTERNS)
    loss_hits = find_patterns(text, LOSS_PATTERNS)
    booster, ship, booster_hits, ship_hits = stage_resolution(text)
    general_hits = find_patterns(text, GENERAL_IFT2_EXCLUSION_PATTERNS)
    is_ift2_heuristic = query_hit or bool(ift2_hits)
    contains_loss_heuristic = bool(loss_hits)
    stage_is_unresolved_heuristic = not booster and not ship
    eligible_heuristic = is_ift2_heuristic and contains_loss_heuristic and stage_is_unresolved_heuristic

    # Keep a broader audit pool around the strict rule to support human eligibility screening.
    if not (eligible_heuristic or (is_ift2_heuristic and contains_loss_heuristic) or (is_ift2_heuristic and "explosion" in text.lower())):
        return None

    if eligible_heuristic:
        reason = "strict_candidate: IFT2 evidence + loss proposition + no explicit stage cue"
        priority = 1
    elif is_ift2_heuristic and contains_loss_heuristic and not stage_is_unresolved_heuristic:
        reason = "near_miss_stage_specific: IFT2 + loss proposition, but explicit stage cue exists"
        priority = 2
    else:
        reason = "near_miss_scope: possible IFT2/loss context but not strict generic-loss"
        priority = 3

    return {
        "tweet_id": row.get("tweet_id", ""),
        "created_at": row.get("created_at", ""),
        "text": text,
        "media_present": row.get("media_present", ""),
        "primary_query_id": row.get("primary_query_id") or row.get("canonical_query_id") or "",
        "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
        "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
        "is_IFT2_heuristic": str(is_ift2_heuristic).lower(),
        "contains_loss_proposition_heuristic": str(contains_loss_heuristic).lower(),
        "stage_is_unresolved_heuristic": str(stage_is_unresolved_heuristic).lower(),
        "eligible_for_C3b_heuristic": str(eligible_heuristic).lower(),
        "heuristic_priority": priority,
        "heuristic_reason": reason,
        "ift2_hits": "; ".join(ift2_hits),
        "loss_hits": "; ".join(loss_hits),
        "booster_stage_hits": "; ".join(booster_hits),
        "ship_stage_hits": "; ".join(ship_hits),
        "general_IFT2_discussion_hits": "; ".join(general_hits),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_reviewer_package(reviewer: str, base_rows: list[dict], shared_files: list[Path], protocol: Path) -> Path:
    pkg_dir = OUT / "reviewer_distribution" / f"Round_C3b_Eligibility_Reviewer_{reviewer}"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    (pkg_dir / "shared").mkdir(parents=True, exist_ok=True)
    (pkg_dir / f"reviewer_{reviewer}").mkdir(parents=True, exist_ok=True)
    for src in shared_files:
        shutil.copy2(src, pkg_dir / "shared" / src.name)
    shutil.copy2(protocol, pkg_dir / "shared" / protocol.name)

    reviewer_fields = [
        "eligibility_row_id",
        "tweet_id",
        "created_at",
        "text",
        "media_present",
        "candidate_pair_context",
        "is_IFT2",
        "contains_loss_proposition",
        "stage_is_unresolved",
        "eligible_for_C3b",
        "exclusion_reason",
        "evidence_span",
        "review_notes",
    ]
    reviewer_rows = []
    for row in base_rows:
        reviewer_rows.append(
            {
                "eligibility_row_id": row["eligibility_row_id"],
                "tweet_id": row["tweet_id"],
                "created_at": row["created_at"],
                "text": row["text"],
                "media_present": row["media_present"],
                "candidate_pair_context": "AE33_04A Super Heavy booster loss vs AE33_04B Starship upper-stage Ship loss during IFT2",
                "is_IFT2": "",
                "contains_loss_proposition": "",
                "stage_is_unresolved": "",
                "eligible_for_C3b": "",
                "exclusion_reason": "",
                "evidence_span": "",
                "review_notes": "",
            }
        )
    reviewer_csv = pkg_dir / f"reviewer_{reviewer}" / f"round_C3b_eligibility_reviewer_{reviewer}.csv"
    write_csv(reviewer_csv, reviewer_rows, reviewer_fields)

    zip_path = OUT / "reviewer_distribution" / f"Round_C3b_Eligibility_Reviewer_{reviewer}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in pkg_dir.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(pkg_dir.parent))
    return zip_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "archived_invalid_C3"
    archive.mkdir(parents=True, exist_ok=True)

    # Archive C3 as diagnostic, not as a freeze gate.
    invalid_report = archive / "C3_invalid_for_intended_fallback_test_report.md"
    invalid_report.write_text(
        "\n".join(
            [
                "# C3 Invalidity Assessment",
                "",
                "status = invalid_for_intended_fallback_test",
                "reason = sample_scope_contamination",
                "",
                "The C3 package was intended to test fallback behavior for IFT2 generic loss expressions.",
                "The reviewed rows instead included multiple general IFT2 launch, hot-staging, visual, or cadence discussions without a loss, explosion, disintegration, contact-loss, or flight-termination proposition.",
                "",
                "Interpretation:",
                "- C3 should not be counted as evidence that AE33_04A/AE33_04B boundaries failed.",
                "- C3 should not be used as an Event Card freeze gate.",
                "- The useful diagnostic is that belonging to EP33_02/IFT2 is not equivalent to supporting the AE33_04A/AE33_04B vehicle-loss parent boundary.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    rows = []
    with CANONICAL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            candidate = classify_candidate(item)
            if candidate:
                rows.append(candidate)

    # Deduplicate by tweet_id and prefer strict candidates.
    best = {}
    for row in rows:
        tid = row["tweet_id"]
        if tid not in best or row["heuristic_priority"] < best[tid]["heuristic_priority"]:
            best[tid] = row
    rows = sorted(best.values(), key=lambda r: (int(r["heuristic_priority"]), r["created_at"], r["tweet_id"]))

    for i, row in enumerate(rows, start=1):
        row["eligibility_row_id"] = f"C3B_ELIG_{i:03d}"

    fields = [
        "eligibility_row_id",
        "tweet_id",
        "created_at",
        "text",
        "media_present",
        "primary_query_id",
        "source_query_ids",
        "source_storyline_ids",
        "is_IFT2_heuristic",
        "contains_loss_proposition_heuristic",
        "stage_is_unresolved_heuristic",
        "eligible_for_C3b_heuristic",
        "heuristic_priority",
        "heuristic_reason",
        "ift2_hits",
        "loss_hits",
        "booster_stage_hits",
        "ship_stage_hits",
        "general_IFT2_discussion_hits",
    ]
    candidate_pool = OUT / "round_C3b_candidate_pool_internal.csv"
    write_csv(candidate_pool, rows, fields)

    strict_rows = [row for row in rows if row["eligible_for_C3b_heuristic"] == "true"]
    strict_csv = OUT / "round_C3b_strict_heuristic_candidates_for_review.csv"
    write_csv(strict_csv, strict_rows, fields)

    audit_fields = fields + [
        "reviewer_1_is_IFT2",
        "reviewer_1_contains_loss_proposition",
        "reviewer_1_stage_is_unresolved",
        "reviewer_1_eligible_for_C3b",
        "reviewer_1_exclusion_reason",
        "reviewer_2_is_IFT2",
        "reviewer_2_contains_loss_proposition",
        "reviewer_2_stage_is_unresolved",
        "reviewer_2_eligible_for_C3b",
        "reviewer_2_exclusion_reason",
        "final_eligible_for_C3b",
        "final_exclusion_reason",
    ]
    audit_rows = []
    for row in rows:
        audit = dict(row)
        for col in audit_fields:
            audit.setdefault(col, "")
        audit_rows.append(audit)
    audit_csv = OUT / "round_C3b_eligibility_audit.csv"
    write_csv(audit_csv, audit_rows, audit_fields)

    protocol = OUT / "round_C3b_eligibility_protocol.md"
    protocol.write_text(
        "\n".join(
            [
                "# Round C3b Eligibility Audit Protocol",
                "",
                "Goal: select only natural social-media posts that can validly test the v3.2 generic-loss fallback rule for IFT2.",
                "",
                "A row is eligible only if all three conditions are true:",
                "",
                "1. `is_IFT2 = true`: the text itself identifies IFT2 / second integrated flight test / Nov. 18, 2023 / B9-S25 context. Do not rely only on the folder or Query source.",
                "2. `contains_loss_proposition = true`: the text states or clearly implies loss, explosion, destruction, disintegration, flight termination, self-destruct, lost contact, or similar vehicle-loss outcome.",
                "3. `stage_is_unresolved = true`: the text does not clearly specify Super Heavy/booster/first stage/lower stage, and does not clearly specify Ship/upper stage/second stage/Starship spacecraft.",
                "",
                "Explicit exclusions:",
                "- pure launch, liftoff, successful hot-staging, visuals, renders, flight cadence, future plans, or general Starship/IFT2 discussion;",
                "- posts that clearly identify booster/Super Heavy/first stage;",
                "- posts that clearly identify Ship/upper stage/second stage;",
                "- posts where the event itself cannot be identified as IFT2.",
                "",
                "Allowed values:",
                "- Boolean fields: `true` or `false` only.",
                "- `exclusion_reason`: `not_IFT2`, `no_loss_proposition`, `stage_specific`, `general_IFT2_discussion`, `insufficient_text`, or a short free-text reason if none applies.",
                "",
                "Do not search externally, do not inspect media, and do not infer stage identity from general Starship knowledge.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Shared v3.2 rule file.
    fallback_rule = V32 / "AE33_04A_B_fallback_rule_v3_2.md"
    shared_files = [fallback_rule] if fallback_rule.exists() else []
    zip_a = make_reviewer_package("A", strict_rows, shared_files, protocol)
    zip_b = make_reviewer_package("B", strict_rows, shared_files, protocol)

    summary = {
        "strict_eligible_heuristic": sum(1 for r in rows if r["eligible_for_C3b_heuristic"] == "true"),
        "near_miss_stage_specific": sum(1 for r in rows if r["heuristic_priority"] == 2),
        "near_miss_scope": sum(1 for r in rows if r["heuristic_priority"] == 3),
        "total_candidate_pool": len(rows),
    }

    report = OUT / "round_C3b_eligibility_preparation_report.md"
    report.write_text(
        "\n".join(
            [
                "# Round C3b Eligibility Preparation Report",
                "",
                "## C3 Status",
                "",
                "`C3` is archived as `invalid_for_intended_fallback_test` because the sample predicate selected generic Starship/IFT2 references without requiring a vehicle-loss proposition.",
                "",
                "## C3b Candidate Pool",
                "",
                f"- Total candidate rows for eligibility audit: {summary['total_candidate_pool']}",
                f"- Strict heuristic candidates: {summary['strict_eligible_heuristic']}",
                f"- Near-miss rows with explicit stage cues: {summary['near_miss_stage_specific']}",
                f"- Near-miss scope rows: {summary['near_miss_scope']}",
                "",
                "The final C3b retest must be built only from rows where both eligibility reviewers mark all three screening fields true.",
                "",
                "## Output",
                "",
                "- `round_C3b_eligibility_audit.csv`: internal coordinator sheet with heuristic diagnostics and empty human-review fields.",
                "- `reviewer_distribution/Round_C3b_Eligibility_Reviewer_A.zip`: Reviewer A screening package.",
                "- `reviewer_distribution/Round_C3b_Eligibility_Reviewer_B.zip`: Reviewer B screening package.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    output_files = [candidate_pool, strict_csv, audit_csv, protocol, invalid_report, report, zip_a, zip_b]
    manifest = {
        "version": "round_C3b_eligibility_v1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_eligibility_review",
        "c3_status": "invalid_for_intended_fallback_test",
        "c3_invalid_reason": "sample_scope_contamination",
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": sha256_file(CANONICAL),
        "event_card_version": "v3.2-draft",
        "candidate_pool_counts": summary,
        "output_hashes": {p.name: sha256_file(p) for p in output_files if p.exists()},
    }
    manifest_path = OUT / "round_C3b_eligibility_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"out": str(OUT), **summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
