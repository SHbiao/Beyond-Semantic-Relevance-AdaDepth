from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DRAFT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
C2 = DRAFT / "09_round_C2_IFT2_boundary_retest_package"
C2_EVAL = C2 / "round_C2_evaluation"
C2_ADJ = C2_EVAL / "round_C2_adjudication_package" / "round_C2_disagreement_queue_adjudicated.csv"
V31 = DRAFT / "08_event_card_v3_1_boundary_clarification"
V32 = DRAFT / "10_event_card_v3_2_fallback_rule_clarification"
C3 = DRAFT / "11_round_C3_IFT2_ambiguous_fallback_retest_package"
CANONICAL = DRAFT.parent.parent / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"

AE_A = "AE33_04A_IFT2_SUPER_HEAVY_LOSS"
AE_B = "AE33_04B_IFT2_SHIP_LOSS"
EP = "EP33_02_STARSHIP_IFT2"
SEED = 20260724
LABELS = [
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
]
CONFIDENCE = ["high", "medium", "low"]

FALLBACK_RULE = (
    "If the post can be linked to IFT2 but uses only generic references such as 'the rocket', 'the vehicle', "
    "'Starship exploded', or 'the spacecraft failed' without explicitly identifying Super Heavy/booster/first stage "
    "or Ship/upper stage/second stage, assign the shared parent Episode rather than either Atomic target. "
    "Only use insufficient_context when the text does not provide enough evidence to identify IFT2 itself. "
    "Use supports_neither when the text clearly concerns another flight test or another event."
)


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
        writer.writerows(rows)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def norm(text: str, limit: int | None = None) -> str:
    text = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if limit and len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def finalize_c2() -> dict[str, object]:
    out_dir = C2 / "round_C2_finalization"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full = read_csv(C2_EVAL / "round_C2_full_comparison.csv")
    adj = read_csv(C2_ADJ)
    adj_by_id = {r["round_c2_id"]: r for r in adj}
    validation_errors = []
    if len(adj) != 3:
        validation_errors.append(f"adjudicated_row_count:{len(adj)}")
    for r in adj:
        qid = r["queue_id"]
        if r.get("adjudicated_label", "") not in LABELS:
            validation_errors.append(f"{qid}:illegal_adjudicated_label")
        if not r.get("adjudication_reason", "").strip():
            validation_errors.append(f"{qid}:missing_reason")
        if r.get("systematic_boundary_error_final", "") not in {"true", "false"}:
            validation_errors.append(f"{qid}:illegal_systematic_boundary_error_final")

    final = []
    for row in full:
        rid = row["round_c2_id"]
        if row["agreement"] == "true":
            final_label = row["reviewer_A_label"]
            source = "reviewer_consensus"
            reason = "Reviewer A and B agreed."
            sys_final = "true" if row["reviewer_A_systematic_boundary_error"] == "true" or row["reviewer_B_systematic_boundary_error"] == "true" else "false"
        else:
            a = adj_by_id.get(rid)
            if not a:
                validation_errors.append(f"{rid}:missing_adjudication")
                final_label = ""
                source = "missing_adjudication"
                reason = ""
                sys_final = ""
            else:
                final_label = a["adjudicated_label"]
                source = "adjudication"
                reason = a["adjudication_reason"]
                sys_final = a["systematic_boundary_error_final"]
        final.append({
            **row,
            "adjudicated_label": adj_by_id.get(rid, {}).get("adjudicated_label", ""),
            "adjudication_reason": adj_by_id.get(rid, {}).get("adjudication_reason", ""),
            "final_label": final_label,
            "final_label_source": source,
            "final_reason": reason,
            "systematic_boundary_error_final": sys_final,
        })
    write_csv(out_dir / "round_C2_final_labels.csv", final, list(final[0].keys()))
    dist = Counter(r["final_label"] for r in final)
    source = Counter(r["final_label_source"] for r in final)
    sys_count = sum(1 for r in final if r["systematic_boundary_error_final"] == "true")

    report = f"""# Round C2 Finalization Report

Generated at: {datetime.now(timezone.utc).isoformat()}

## Validation

| Check | Value |
| --- | ---: |
| Final rows | {len(final)} |
| Adjudicated rows | {len(adj)} |
| Validation errors | {len(validation_errors)} |
| Systematic boundary errors final | {sys_count} |

```text
{chr(10).join(validation_errors) if validation_errors else "none"}
```

## Final Label Distribution

| Label | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(dist.items()))}

## Final Source Distribution

| Source | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(source.items()))}

## Interpretation

C2 adjudication found no systematic boundary error. The remaining issue is not structural separation of AE33_04A and AE33_04B, but the need for a hard fallback rule for generic stage-ambiguous references.
"""
    (out_dir / "round_C2_finalization_report.md").write_text(report, encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "c2_finalized_v3_2_required",
        "final_rows": len(final),
        "adjudicated_rows": len(adj),
        "validation_errors": validation_errors,
        "systematic_boundary_error_final_count": sys_count,
        "final_label_distribution": dict(sorted(dist.items())),
        "final_label_source_distribution": dict(sorted(source.items())),
        "output_hashes": {
            "round_C2_final_labels.csv": sha256_file(out_dir / "round_C2_final_labels.csv"),
            "round_C2_finalization_report.md": sha256_file(out_dir / "round_C2_finalization_report.md"),
        },
    }
    (out_dir / "round_C2_finalization_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_v32() -> dict[str, object]:
    if V32.exists():
        shutil.rmtree(V32)
    V32.mkdir(parents=True, exist_ok=True)
    atomics = read_csv(V31 / "atomic_events_v3_1_draft.csv")
    out = []
    changes = []
    for row in atomics:
        new = dict(row)
        new["event_card_draft_version"] = "v3.2-draft-fallback-rule-clarification"
        new["fallback_rule_v3_2"] = ""
        if row["atomic_event_id"] in {AE_A, AE_B}:
            new["fallback_rule_v3_2"] = FALLBACK_RULE
            changes.append({
                "event_id": row["atomic_event_id"],
                "event_ids_changed": "false",
                "candidate_structure_changed": "false",
                "fallback_rule_changed": "true",
                "reason": "C2 ambiguous-stage agreement failed; adjudication showed generic references should fall back to shared parent when IFT2 is known but stage is unknown.",
                "new_fallback_rule": FALLBACK_RULE,
            })
        out.append(new)
    write_csv(V32 / "atomic_events_v3_2_draft.csv", out, list(out[0].keys()))
    shutil.copy2(V31 / "storylines_v3_1_draft.csv", V32 / "storylines_v3_2_draft.csv")
    shutil.copy2(V31 / "episodes_v3_1_draft.csv", V32 / "episodes_v3_2_draft.csv")
    write_csv(V32 / "event_card_v3_1_to_v3_2_change_log.csv", changes, ["event_id", "event_ids_changed", "candidate_structure_changed", "fallback_rule_changed", "reason", "new_fallback_rule"])
    note = f"""# AE33_04A/B v3.2 Fallback Rule

{FALLBACK_RULE}

## Decision tree

1. Explicit Super Heavy / booster / first stage / lower stage loss -> `{AE_A}`.
2. Explicit Ship / upper stage / second stage / Starship spacecraft loss or contact/telemetry loss -> `{AE_B}`.
3. Explicit loss/failure of both stages -> `supports_both`.
4. IFT2 is identifiable but stage is generic or unknown -> `supports_shared_parent_only`.
5. IFT2 itself is not identifiable -> `insufficient_context`.
6. The post clearly concerns another flight test or event -> `supports_neither`.

Do not infer upper-stage Ship from the brand/system term `Starship` alone.
"""
    (V32 / "AE33_04A_B_fallback_rule_v3_2.md").write_text(note, encoding="utf-8")
    report = f"""# Event Card v3.2 Fallback Rule Clarification Report

Generated at: {datetime.now(timezone.utc).isoformat()}

No Event IDs or structure changed. v3.2 adds a hard fallback rule for generic IFT2 stage references after C2 adjudication found no systematic boundary error but confirmed ambiguity in generic wording.

Event Card freeze remains pending C3 micro-retest.
"""
    (V32 / "fallback_rule_clarification_report.md").write_text(report, encoding="utf-8")
    paths = [
        V32 / "atomic_events_v3_2_draft.csv",
        V32 / "storylines_v3_2_draft.csv",
        V32 / "episodes_v3_2_draft.csv",
        V32 / "event_card_v3_1_to_v3_2_change_log.csv",
        V32 / "AE33_04A_B_fallback_rule_v3_2.md",
        V32 / "fallback_rule_clarification_report.md",
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "v3.2-draft-fallback-rule-clarification",
        "status": "draft_not_frozen",
        "event_ids_changed": False,
        "candidate_structure_changed": False,
        "fallback_rule_changed": True,
        "changed_event_ids": [AE_A, AE_B],
        "output_hashes": {str(p.relative_to(DRAFT)): sha256_file(p) for p in paths},
    }
    (V32 / "event_card_v3_2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def used_tweets() -> set[str]:
    used = set()
    for p in [
        DRAFT / "07_formal_round_C_package" / "private" / "formal_round_C_hidden_key.csv",
        C2 / "private" / "formal_round_C2_hidden_key.csv",
    ]:
        if p.exists():
            id_field = "tweet_id"
            for r in read_csv(p):
                if r.get(id_field):
                    used.add(r[id_field])
    return used


def build_c3() -> dict[str, object]:
    if C3.exists():
        shutil.rmtree(C3)
    for d in [C3 / "shared", C3 / "private", C3 / "reviewer_A", C3 / "reviewer_B", C3 / "reviewer_distribution"]:
        d.mkdir(parents=True, exist_ok=True)

    used = used_tweets()
    rows = []
    for r in load_jsonl(CANONICAL):
        txt = norm(r.get("text_clean") or r.get("text_raw") or "", 1200)
        qs = " ".join(r.get("source_query_ids") or [])
        if str(r.get("tweet_id")) in used:
            continue
        if r.get("canonical_storyline_id") != "SL23_STARSHIP_FLIGHT_TESTS":
            continue
        if "Q33-02" not in qs and not re.search(r"(?i)\b(ift-?2|second flight|second launch)\b", txt):
            continue
        # Generic wording only; avoid explicit stage markers.
        if re.search(r"(?i)\b(super heavy|booster|first[- ]stage|lower stage|upper[- ]stage|second[- ]stage|stage 2|ship\b)\b", txt):
            continue
        if not re.search(r"(?i)\b(rocket|vehicle|starship|spacecraft|flight|test)\b", txt):
            continue
        category = "generic_starship" if re.search(r"(?i)\bstarship\b", txt) else "generic_vehicle"
        if re.search(r"(?i)\bspacecraft\b", txt):
            category = "generic_spacecraft"
        if re.search(r"(?i)\b(rocket|vehicle)\b", txt):
            category = "generic_vehicle"
        rows.append({**r, "_text": txt, "_category": category})
    rng = random.Random(SEED)
    rng.shuffle(rows)
    selected = []
    quotas = {"generic_starship": 4, "generic_vehicle": 3, "generic_spacecraft": 3}
    counts = Counter()
    for r in rows:
        cat = r["_category"]
        if counts[cat] >= quotas.get(cat, 0):
            continue
        selected.append(r)
        counts[cat] += 1
        if sum(counts.values()) >= sum(quotas.values()):
            break
    # If exact category quotas are not available, top up with any generic items.
    for r in rows:
        if len(selected) >= 10:
            break
        if r in selected:
            continue
        selected.append(r)
        counts[r["_category"]] += 1

    public = []
    hidden = []
    for i, r in enumerate(selected, 1):
        swap = rng.random() < 0.5
        ca, cb = (AE_B, AE_A) if swap else (AE_A, AE_B)
        rid = f"C3_{i:03d}"
        public.append({
            "round_c3_id": rid,
            "sample_category": r["_category"],
            "text": r["_text"],
            "created_at": r.get("created_at", ""),
            "media_present": r.get("media_present", ""),
            "candidate_A_id": ca,
            "candidate_A_summary": "Super Heavy booster loss during IFT2; requires explicit booster/first-stage wording.",
            "candidate_B_id": cb,
            "candidate_B_summary": "Starship upper-stage Ship loss during IFT2; requires explicit Ship/upper-stage/second-stage wording.",
            "shared_parent_id": EP,
            "label_options": "|".join(LABELS),
            "confidence_options": "high|medium|low",
            "systematic_boundary_error_options": "true|false",
            "reviewer_label": "",
            "review_confidence": "",
            "evidence_span": "",
            "systematic_boundary_error": "",
            "review_notes": "",
        })
        hidden.append({
            "round_c3_id": rid,
            "tweet_id": r.get("tweet_id", ""),
            "sample_category": r["_category"],
            "expected_label_after_v3_2": "supports_shared_parent_only",
            "candidate_order_swapped": "true" if swap else "false",
        })

    fields = list(public[0].keys())
    write_csv(C3 / "formal_round_C3_base.csv", public, fields)
    write_csv(C3 / "private" / "formal_round_C3_hidden_key.csv", hidden, list(hidden[0].keys()))

    protocol = f"""# Formal Round C3 IFT2 Ambiguous Fallback Retest Protocol v1.0

This micro-retest only checks the v3.2 fallback rule for generic IFT2 references.

## Rule under test

{FALLBACK_RULE}

## Pass criteria

```text
ambiguous/generic sample agreement >= 0.80
systematic_boundary_error = 0
```

Kappa is reported but not the sole hard gate due to the small sample size.
"""
    (C3 / "shared" / "formal_round_C3_protocol_v1.0.md").write_text(protocol, encoding="utf-8")
    shutil.copy2(V32 / "AE33_04A_B_fallback_rule_v3_2.md", C3 / "shared" / "AE33_04A_B_fallback_rule_v3_2.md")

    for reviewer in ["A", "B"]:
        rows_out = [dict(r) for r in public]
        random.Random(SEED + (1 if reviewer == "A" else 2)).shuffle(rows_out)
        rows_out = [{"reviewer_id": reviewer, "review_order": i + 1, **r} for i, r in enumerate(rows_out)]
        write_csv(C3 / f"reviewer_{reviewer}" / f"formal_round_C3_reviewer_{reviewer}.csv", rows_out, ["reviewer_id", "review_order"] + fields)
        (C3 / f"reviewer_{reviewer}" / f"reviewer_{reviewer}_prompt.md").write_text(
            "Review only the C3 CSV using shared protocol. Fill reviewer_label, review_confidence, evidence_span, systematic_boundary_error, review_notes. Save as _completed.csv.\n",
            encoding="utf-8",
        )
        pkg = C3 / "reviewer_distribution" / f"Formal_Round_C3_Reviewer_{reviewer}"
        shutil.copytree(C3 / "shared", pkg / "shared")
        shutil.copytree(C3 / f"reviewer_{reviewer}", pkg / f"reviewer_{reviewer}")
        zip_path = C3 / "reviewer_distribution" / f"Formal_Round_C3_Reviewer_{reviewer}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in pkg.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(pkg.parent))

    write_csv(C3 / "formal_round_C3_sampling_summary.csv", [{"sample_category": k, "row_count": v} for k, v in sorted(Counter(r["_category"] for r in selected).items())], ["sample_category", "row_count"])
    paths = [
        C3 / "formal_round_C3_base.csv",
        C3 / "private" / "formal_round_C3_hidden_key.csv",
        C3 / "shared" / "formal_round_C3_protocol_v1.0.md",
        C3 / "formal_round_C3_sampling_summary.csv",
        C3 / "reviewer_distribution" / "Formal_Round_C3_Reviewer_A.zip",
        C3 / "reviewer_distribution" / "Formal_Round_C3_Reviewer_B.zip",
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "formal_round_C3_IFT2_ambiguous_fallback_v1.0",
        "status": "frozen_before_review",
        "row_count": len(public),
        "sample_distribution": dict(sorted(Counter(r["_category"] for r in selected).items())),
        "input_hashes": {
            str((V32 / "atomic_events_v3_2_draft.csv").relative_to(DRAFT)): sha256_file(V32 / "atomic_events_v3_2_draft.csv"),
            str(CANONICAL): sha256_file(CANONICAL),
        },
        "output_hashes": {str(p.relative_to(DRAFT)): sha256_file(p) for p in paths if p.exists()},
    }
    (C3 / "formal_round_C3_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def update_readme() -> None:
    readme = DRAFT / "README.md"
    if not readme.exists():
        return
    lines = readme.read_text(encoding="utf-8").splitlines()
    additions = [
        "- `10_event_card_v3_2_fallback_rule_clarification/`: v3.2 hard fallback rule for generic IFT2 stage-ambiguous references.",
        "- `11_round_C3_IFT2_ambiguous_fallback_retest_package/`: micro retest package for v3.2 generic-reference fallback.",
    ]
    for add in additions:
        if add not in lines:
            idx = next((i for i, line in enumerate(lines) if line.startswith("- `09_round_C2")), len(lines) - 1)
            lines.insert(idx + 1, add)
    text = "\n".join(lines)
    text = re.sub(
        r"## Current Status\n\n.*?\n\n## Reorganization Records",
        "## Current Status\n\nC2 is finalized and found no systematic boundary error, but generic-stage fallback still requires a C3 micro-retest. Event Card v3.2 fallback-rule clarification and C3 package have been generated; Event Card freeze remains pending C3 results.\n\n## Reorganization Records",
        text,
        flags=re.S,
    )
    readme.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    c2_manifest = finalize_c2()
    v32_manifest = build_v32()
    c3_manifest = build_c3()
    update_readme()
    print(json.dumps({
        "status": "complete",
        "c2_status": c2_manifest["status"],
        "v3_2_status": v32_manifest["status"],
        "c3_status": c3_manifest["status"],
        "c3_rows": c3_manifest["row_count"],
        "c3_distribution": c3_manifest["sample_distribution"],
        "reviewer_A_zip": str(C3 / "reviewer_distribution" / "Formal_Round_C3_Reviewer_A.zip"),
        "reviewer_B_zip": str(C3 / "reviewer_distribution" / "Formal_Round_C3_Reviewer_B.zip"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
