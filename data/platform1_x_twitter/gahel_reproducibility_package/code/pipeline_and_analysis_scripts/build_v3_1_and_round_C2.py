from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
DRAFT = ROOT / "annotation" / "event_cards_expansion_draft"
V3 = DRAFT / "06_event_card_v3_draft"
ROUND_C = DRAFT / "07_formal_round_C_package"
ROUND_C_HIDDEN = ROUND_C / "private" / "formal_round_C_hidden_key.csv"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
V31 = DRAFT / "08_event_card_v3_1_boundary_clarification"
C2 = DRAFT / "09_round_C2_IFT2_boundary_retest_package"

SEED = 20260721
AE_A = "AE33_04A_IFT2_SUPER_HEAVY_LOSS"
AE_B = "AE33_04B_IFT2_SHIP_LOSS"
EP = "EP33_02_STARSHIP_IFT2"

LABELS = [
    "supports_candidate_A",
    "supports_candidate_B",
    "supports_both",
    "supports_shared_parent_only",
    "supports_neither",
    "insufficient_context",
]
CONFIDENCE = ["high", "medium", "low"]

BOUNDARY_A = (
    "This Atomic target refers specifically to the loss or destruction of the Super Heavy booster following "
    "hot-stage separation during IFT2. Generic references to 'the rocket,' 'the vehicle,' or 'Starship exploded' "
    "are insufficient unless the surrounding context clearly identifies the booster or first stage."
)
BOUNDARY_B = (
    "This Atomic target refers specifically to the loss or destruction of the Starship upper-stage vehicle after "
    "stage separation during IFT2. Generic references to 'the rocket,' 'the vehicle,' or 'Starship exploded' are "
    "insufficient unless the text clearly identifies the Ship or upper stage."
)
GENERIC_RULE = (
    "Clear booster/first-stage reference -> AE33_04A; clear Ship/upper-stage/second-stage reference -> AE33_04B; "
    "clear reference to both stages being lost -> supports_both; generic 'rocket/vehicle/Starship exploded' without "
    "stage disambiguation -> supports_shared_parent_only; if IFT2 itself is unclear -> insufficient_context or supports_neither."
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


def norm(text: str, limit: int | None = None) -> str:
    text = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if limit and len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_v31() -> list[Path]:
    if V31.exists():
        shutil.rmtree(V31)
    V31.mkdir(parents=True, exist_ok=True)
    atomics = read_csv(V3 / "atomic_events_v3_draft.csv")
    out_rows = []
    change_rows = []
    for row in atomics:
        out = dict(row)
        out["event_card_draft_version"] = "v3.1-draft-boundary-clarification"
        out["boundary_clarification_v3_1"] = ""
        out["generic_reference_rule_v3_1"] = ""
        if row["atomic_event_id"] == AE_A:
            out["boundary_clarification_v3_1"] = BOUNDARY_A
            out["generic_reference_rule_v3_1"] = GENERIC_RULE
            changed = True
        elif row["atomic_event_id"] == AE_B:
            out["boundary_clarification_v3_1"] = BOUNDARY_B
            out["generic_reference_rule_v3_1"] = GENERIC_RULE
            changed = True
        else:
            changed = False
        out_rows.append(out)
        if changed:
            change_rows.append({
                "event_id": row["atomic_event_id"],
                "event_ids_changed": "false",
                "candidate_structure_changed": "false",
                "boundary_note_changed": "true",
                "reason": "ambiguous use of 'the rocket' across Super Heavy booster and Starship upper stage in Round C adjudication",
                "old_version": "v3-draft-after-round-B",
                "new_version": "v3.1-draft-boundary-clarification",
                "new_boundary_note": out["boundary_clarification_v3_1"],
            })

    atomic_fields = list(out_rows[0].keys())
    atomic_path = V31 / "atomic_events_v3_1_draft.csv"
    write_csv(atomic_path, out_rows, atomic_fields)
    shutil.copy2(V3 / "storylines_v3_draft.csv", V31 / "storylines_v3_1_draft.csv")
    shutil.copy2(V3 / "episodes_v3_draft.csv", V31 / "episodes_v3_1_draft.csv")

    change_path = V31 / "event_card_v3_to_v3_1_change_log.csv"
    write_csv(
        change_path,
        change_rows,
        ["event_id", "event_ids_changed", "candidate_structure_changed", "boundary_note_changed", "reason", "old_version", "new_version", "new_boundary_note"],
    )

    note = f"""# AE33_04A/B Boundary Clarification

## AE33_04A: Super Heavy booster loss

Only assign this Atomic target when the post clearly refers to:

```text
Super Heavy
booster
first stage
lower stage
booster destroyed / booster exploded
booster loss after hot-stage separation
```

Boundary note:

> {BOUNDARY_A}

## AE33_04B: Starship Ship loss

Only assign this Atomic target when the post clearly refers to:

```text
Ship
Starship upper stage
second stage
upper-stage vehicle
Ship self-destructed
Ship lost after continuing flight
```

Boundary note:

> {BOUNDARY_B}

## Generic reference rule

```text
{GENERIC_RULE}
```

Do not rely on outside knowledge to infer the stage. If the post text itself does not distinguish the booster from the Ship, do not force an Atomic-level label.
"""
    note_path = V31 / "AE33_04A_B_boundary_note.md"
    note_path.write_text(note, encoding="utf-8")

    report = f"""# Event Card v3.1 Boundary Clarification Report

Generated at: {datetime.now(timezone.utc).isoformat()}

## Scope

This version does not change Event IDs, candidate structure, parent-child links, or Round B/C labels. It only adds operational boundary clarification for the IFT2 Super Heavy booster loss and Starship upper-stage loss.

## Changes

| Item | Value |
| --- | --- |
| Event IDs changed | false |
| Candidate structure changed | false |
| Boundary note changed | true |
| Changed events | `{AE_A}`, `{AE_B}` |
| Reason | ambiguous use of `the rocket` across booster and upper stage |

## Freeze Status

Event Card freeze remains blocked until local Round C2 confirms that the revised boundary note resolves the IFT2 stage-reference ambiguity.
"""
    report_path = V31 / "boundary_clarification_report.md"
    report_path.write_text(report, encoding="utf-8")

    paths = [
        V3 / "atomic_events_v3_draft.csv",
        atomic_path,
        V31 / "storylines_v3_1_draft.csv",
        V31 / "episodes_v3_1_draft.csv",
        change_path,
        note_path,
        report_path,
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "v3.1-draft-boundary-clarification",
        "status": "draft_not_frozen",
        "event_ids_changed": False,
        "candidate_structure_changed": False,
        "boundary_note_changed": True,
        "changed_event_ids": [AE_A, AE_B],
        "reason": "ambiguous use of 'the rocket' across Super Heavy booster and Starship upper stage",
        "input_hashes": {str((V3 / "atomic_events_v3_draft.csv").relative_to(DRAFT)): sha256_file(V3 / "atomic_events_v3_draft.csv")},
        "output_hashes": {str(p.relative_to(DRAFT)): sha256_file(p) for p in paths if p.exists() and V31 in p.parents},
    }
    manifest_path = V31 / "event_card_v3_1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths + [manifest_path]


def used_round_c_tweets() -> set[str]:
    if not ROUND_C_HIDDEN.exists():
        return set()
    used = set()
    for r in read_csv(ROUND_C_HIDDEN):
        ids = {
            r.get("original_candidate_A_id", ""),
            r.get("original_candidate_B_id", ""),
            r.get("display_candidate_A_id", ""),
            r.get("display_candidate_B_id", ""),
        }
        if AE_A in ids and AE_B in ids and r.get("tweet_id"):
            used.add(r["tweet_id"])
    return used


def classify_ift2_pool() -> dict[str, list[dict[str, object]]]:
    used = used_round_c_tweets()
    rows = []
    for r in load_jsonl(CANONICAL):
        txt = r.get("text_clean") or r.get("text_raw") or ""
        qs = " ".join(r.get("source_query_ids") or [])
        if r.get("tweet_id") in used:
            continue
        if r.get("canonical_storyline_id") != "SL23_STARSHIP_FLIGHT_TESTS":
            continue
        if "Q33-02" not in qs and not re.search(r"(?i)\b(ift-?2|second flight|second launch)\b", txt):
            continue
        r["_text"] = norm(txt, 1200)
        rows.append(r)

    def has(pat: str, text: str) -> bool:
        return bool(re.search(pat, text, re.I))

    groups = {"booster": [], "ship": [], "ambiguous": [], "both": []}
    for r in rows:
        t = r["_text"]
        booster_ref = has(r"\b(super heavy|booster|first[- ]stage|first stage|lower stage)\b", t)
        ship_ref = has(r"\b(ship\b|upper[- ]stage|upper stage|second[- ]stage|second stage|starship upper|starship itself|actual space ?craft|spacecraft)\b", t)
        loss_ref = has(r"\b(explod|destroy|lost|loss|fail|self[- ]?destruct|terminated|blew up|rapid unscheduled)\b", t)
        booster_loss_ref = booster_ref and loss_ref
        ship_loss_ref = ship_ref and (
            loss_ref
            or has(r"\b(comms?|communication|telemetry|contact)\b.*\b(lost|silent|froze|stopped|ended)\b", t)
            or has(r"\b(went dark|signal lost|lost signal|contact being lost|lost contact)\b", t)
            or has(r"\bstage 2\b.*\b(contact|telemetry|signal)\b.*\b(lost|stopped|ended)\b", t)
            or has(r"\bspacecraft\b.*\b(detonated|explod|lost|self[- ]?destruct)\b", t)
        )
        both_ref = (
            has(r"\bboth stages\b", t)
            or (booster_loss_ref and ship_loss_ref)
            or has(r"\bboth\b.*\b(lost|failed|explod|terminated|self[- ]?destruct)\b", t)
        )
        generic_loss = has(r"\b(the rocket|the vehicle|starship|rocket|vehicle)\b.*\b(explod|destroy|lost|loss|fail|self[- ]?destruct|terminated|blew up)\b", t)
        if both_ref:
            groups["both"].append(r)
        elif booster_loss_ref:
            groups["booster"].append(r)
        elif ship_loss_ref:
            groups["ship"].append(r)
        elif generic_loss:
            groups["ambiguous"].append(r)

    return groups


def sample_group(groups: dict[str, list[dict[str, object]]], key: str, n: int, rng: random.Random, used: set[str]) -> list[dict[str, object]]:
    pool = groups[key][:]
    rng.shuffle(pool)
    out = []
    for r in pool:
        tid = str(r.get("tweet_id"))
        if tid in used:
            continue
        out.append(r)
        used.add(tid)
        if len(out) >= n:
            break
    return out


def card_summary(event_id: str) -> str:
    if event_id == AE_A:
        return f"Super Heavy booster loss during IFT2. {BOUNDARY_A}"
    if event_id == AE_B:
        return f"Starship upper-stage Ship loss during IFT2. {BOUNDARY_B}"
    return ""


def build_c2() -> list[Path]:
    if C2.exists():
        shutil.rmtree(C2)
    for d in [C2 / "shared", C2 / "private", C2 / "reviewer_A", C2 / "reviewer_B", C2 / "reviewer_distribution"]:
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED + 2)
    groups = classify_ift2_pool()
    used: set[str] = set()
    selections = []
    plan = [("booster", 6), ("ship", 3), ("ambiguous", 4), ("both", 5)]
    for key, n in plan:
        selected = sample_group(groups, key, n, rng, used)
        if len(selected) < n:
            raise RuntimeError(f"Insufficient C2 samples for {key}: {len(selected)} < {n}")
        selections.extend((key, r) for r in selected)
    rng.shuffle(selections)

    public_rows = []
    hidden_rows = []
    for idx, (category, r) in enumerate(selections, 1):
        swap = rng.random() < 0.5
        cand_a, cand_b = (AE_B, AE_A) if swap else (AE_A, AE_B)
        if category == "booster":
            expected = "supports_candidate_B" if swap else "supports_candidate_A"
        elif category == "ship":
            expected = "supports_candidate_A" if swap else "supports_candidate_B"
        elif category == "both":
            expected = "supports_both"
        else:
            expected = "supports_shared_parent_only"
        rid = f"C2_{idx:03d}"
        public_rows.append({
            "round_c2_id": rid,
            "conflict_type": "IFT2_booster_vs_ship_boundary_retest",
            "boundary_note": "Local C2 retest after v3.1 IFT2 boundary clarification.",
            "text": r["_text"],
            "created_at": r.get("created_at", ""),
            "media_present": r.get("media_present", ""),
            "candidate_A_id": cand_a,
            "candidate_A_level": "atomic_event",
            "candidate_A_summary": card_summary(cand_a),
            "candidate_B_id": cand_b,
            "candidate_B_level": "atomic_event",
            "candidate_B_summary": card_summary(cand_b),
            "shared_parent_id": EP,
            "diagnostic_only": "false",
            "stable_boundary_metric": "true",
            "label_options": "|".join(LABELS),
            "confidence_options": "|".join(CONFIDENCE),
            "systematic_boundary_error_options": "true|false",
            "reviewer_label": "",
            "review_confidence": "",
            "evidence_span": "",
            "systematic_boundary_error": "",
            "review_notes": "",
        })
        hidden_rows.append({
            "round_c2_id": rid,
            "tweet_id": r.get("tweet_id", ""),
            "source_query_ids": json.dumps(r.get("source_query_ids") or [], ensure_ascii=False),
            "sample_category": category,
            "candidate_order_swapped": "true" if swap else "false",
            "expected_label_from_heuristic": expected,
        })

    fields = list(public_rows[0].keys())
    hidden_fields = list(hidden_rows[0].keys())
    write_csv(C2 / "formal_round_C2_base.csv", public_rows, fields)
    write_csv(C2 / "private" / "formal_round_C2_hidden_key.csv", hidden_rows, hidden_fields)

    for reviewer in ["A", "B"]:
        rows = [dict(r) for r in public_rows]
        random.Random(SEED + (31 if reviewer == "A" else 47)).shuffle(rows)
        out = []
        for i, row in enumerate(rows, 1):
            row = {"reviewer_id": reviewer, "review_order": i, **row}
            out.append(row)
        write_csv(C2 / f"reviewer_{reviewer}" / f"formal_round_C2_reviewer_{reviewer}.csv", out, ["reviewer_id", "review_order"] + fields)

    protocol = f"""# Formal Round C2 IFT2 Boundary Retest Protocol v1.0

This is a local retest for the IFT2 boundary between:

- `{AE_A}`: Super Heavy booster loss
- `{AE_B}`: Starship upper-stage Ship loss

Use the v3.1 boundary clarification. Do not use outside knowledge, images, links, parent threads, hidden keys, or AI tools.

## Labels

```text
{chr(10).join(LABELS)}
```

## Boundary rules

{GENERIC_RULE}

## Local pass criteria

```text
six-class agreement >= 0.80
A/B direction agreement >= 0.85
ambiguous-stage sample agreement >= 0.80
systematic_boundary_error = 0
```

Kappa will be reported, but it is not the sole hard gate because this is a small local retest.

Note: available non-reused Ship-only records are naturally sparse. This C2 package preserves the available evidence instead of duplicating rows or relabeling both-stage posts as Ship-only posts.
"""
    (C2 / "shared" / "formal_round_C2_protocol_v1.0.md").write_text(protocol, encoding="utf-8")
    shutil.copy2(V31 / "AE33_04A_B_boundary_note.md", C2 / "shared" / "AE33_04A_B_boundary_note.md")
    shutil.copy2(V31 / "atomic_events_v3_1_draft.csv", C2 / "shared" / "atomic_events_v3_1_draft.csv")

    prompt = """这是Formal Round C2局部边界复测任务，只针对IFT2阶段中Super Heavy booster loss与Starship upper-stage Ship loss的区分。

请先阅读shared中的协议和边界说明，再填写自己的CSV。只填写人工字段：

reviewer_label
review_confidence
evidence_span
systematic_boundary_error
review_notes

不要搜索、不要看图片/链接、不要询问另一位审查员、不要使用AI工具。完成后另存为对应的_completed.csv。
"""
    for reviewer in ["A", "B"]:
        (C2 / f"reviewer_{reviewer}" / f"reviewer_{reviewer}_prompt.md").write_text(prompt, encoding="utf-8")

    # Distribution packages
    dist_paths = []
    for reviewer in ["A", "B"]:
        pkg = C2 / "reviewer_distribution" / f"Formal_Round_C2_Reviewer_{reviewer}"
        if pkg.exists():
            shutil.rmtree(pkg)
        shutil.copytree(C2 / "shared", pkg / "shared")
        shutil.copytree(C2 / f"reviewer_{reviewer}", pkg / f"reviewer_{reviewer}")
        readme = pkg / "README.md"
        readme.write_text(f"Use only shared/ and reviewer_{reviewer}/. Complete formal_round_C2_reviewer_{reviewer}.csv and save as formal_round_C2_reviewer_{reviewer}_completed.csv.\n", encoding="utf-8")
        zip_path = C2 / "reviewer_distribution" / f"Formal_Round_C2_Reviewer_{reviewer}.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in pkg.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(pkg.parent))
        dist_paths.append(zip_path)

    summary = []
    for key in ["booster", "ship", "ambiguous", "both"]:
        summary.append({
            "sample_category": key,
            "row_count": sum(1 for r in hidden_rows if r["sample_category"] == key),
        })
    write_csv(C2 / "formal_round_C2_sampling_summary.csv", summary, ["sample_category", "row_count"])

    paths = [
        C2 / "formal_round_C2_base.csv",
        C2 / "private" / "formal_round_C2_hidden_key.csv",
        C2 / "shared" / "formal_round_C2_protocol_v1.0.md",
        C2 / "shared" / "AE33_04A_B_boundary_note.md",
        C2 / "formal_round_C2_sampling_summary.csv",
        C2 / "reviewer_A" / "formal_round_C2_reviewer_A.csv",
        C2 / "reviewer_B" / "formal_round_C2_reviewer_B.csv",
        *dist_paths,
    ]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": "formal_round_C2_IFT2_boundary_retest_v1.0",
        "status": "frozen_before_review",
        "random_seed": SEED + 2,
        "row_count": len(public_rows),
        "sample_plan": {"booster": 6, "ship": 3, "ambiguous": 4, "both": 5},
        "sample_plan_note": "Ship-only non-reused records were naturally sparse; package does not duplicate rows or convert both-stage records into Ship-only records.",
        "excluded_formal_round_C_tweets": len(used_round_c_tweets()),
        "input_hashes": {
            str((V31 / "atomic_events_v3_1_draft.csv").relative_to(DRAFT)): sha256_file(V31 / "atomic_events_v3_1_draft.csv"),
            str(CANONICAL): sha256_file(CANONICAL),
            str(ROUND_C_HIDDEN.relative_to(DRAFT)): sha256_file(ROUND_C_HIDDEN),
        },
        "output_hashes": {str(p.relative_to(DRAFT)): sha256_file(p) for p in paths if p.exists()},
    }
    (C2 / "formal_round_C2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths + [C2 / "formal_round_C2_manifest.json"]


def update_readme() -> None:
    readme = DRAFT / "README.md"
    if not readme.exists():
        return
    lines = readme.read_text(encoding="utf-8").splitlines()
    additions = [
        "- `08_event_card_v3_1_boundary_clarification/`: v3.1 boundary-note clarification for IFT2 Super Heavy booster vs Ship loss; not frozen yet.",
        "- `09_round_C2_IFT2_boundary_retest_package/`: local Round C2 retest package for the AE33_04A/B boundary clarification.",
    ]
    for add in additions:
        if add not in lines:
            insert_after = next((i for i, line in enumerate(lines) if line.startswith("- `07_formal_round_C_package/`")), len(lines) - 1)
            lines.insert(insert_after + 1, add)
    text = "\n".join(lines)
    text = re.sub(
        r"## Current Status\n\n.*?\n\n## Reorganization Records",
        "## Current Status\n\nRound C is finalized, but Event Card freeze remains blocked by the IFT2 Super Heavy booster vs Ship boundary. Event Card v3.1 clarification and local Round C2 retest package have been generated; Round C2 review is pending.\n\n## Reorganization Records",
        text,
        flags=re.S,
    )
    readme.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    v31_paths = build_v31()
    c2_paths = build_c2()
    update_readme()
    print(json.dumps({
        "status": "complete",
        "v3_1_dir": str(V31),
        "round_C2_dir": str(C2),
        "v3_1_files": len(v31_paths),
        "round_C2_files": len(c2_paths),
        "reviewer_A_zip": str(C2 / "reviewer_distribution" / "Formal_Round_C2_Reviewer_A.zip"),
        "reviewer_B_zip": str(C2 / "reviewer_distribution" / "Formal_Round_C2_Reviewer_B.zip"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
