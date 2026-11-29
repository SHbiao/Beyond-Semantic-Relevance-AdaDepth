import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("E:/blue_bird/download_data/\u7406\u8bba\u6d4b\u8bd5\u96c6/annotation/event_cards_expansion_draft/24_final_gold_calibration_v1_2")
MANIFEST = ROOT / "private/final_gold_calibration_v1_2_manifest.json"
MASTER = ROOT / "master/final_gold_calibration_v1_2_120_master.csv"
PRIVATE = ROOT / "private/sampling_strata_private.csv"
A_CSV = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_A/reviewer_A/final_gold_calibration_v1_2_reviewer_A.csv"
B_CSV = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_B/reviewer_B/final_gold_calibration_v1_2_reviewer_B.csv"
A_ZIP = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_A.zip"
B_ZIP = ROOT / "reviewer_distribution/Final_Gold_Calibration_v1_2_Reviewer_B.zip"
REPORT = ROOT / "final_gold_calibration_v1_2_sendoff_check_report.md"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_names(path):
    with zipfile.ZipFile(path) as z:
        return sorted(z.namelist())


def count(rows, key):
    out = {}
    for row in rows:
        out[row.get(key, "")] = out.get(row.get(key, ""), 0) + 1
    return dict(sorted(out.items()))


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    master = read_csv(MASTER)
    private = read_csv(PRIVATE)
    a_rows = read_csv(A_CSV)
    b_rows = read_csv(B_CSV)
    a_ids = [r["calibration_id"] for r in a_rows]
    b_ids = [r["calibration_id"] for r in b_rows]
    master_ids = [r["calibration_id"] for r in master]

    visible_fields = list(a_rows[0].keys()) if a_rows else []
    forbidden = {
        "target_core_stratum",
        "atomic_exact_candidate",
        "episode_only_candidate",
        "storyline_only_candidate",
        "none_candidate",
        "candidate_episode_id",
        "candidate_atomic_id",
        "canonical_query_id",
        "source_query_ids",
        "source_storyline_ids",
        "url",
        "source_paths",
        "target_storyline_quota",
        "HARD_POOL",
    }
    leaked = [f for f in visible_fields if f in forbidden]

    lines = [
        "# Final Gold Calibration v1.2 Sendoff Check Report",
        "",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Fixed Status",
        "",
        "```text",
        "Event Card                    v3.2 frozen",
        "Annotation Protocol           v1.1 frozen",
        "Core task                     atomic_exact / episode_only / storyline_only / none",
        "Multi-event                   sparse diagnostic, not balanced calibration",
        "Final Gold Calibration        v1.2 frozen_before_dual_annotation",
        "Sample count                  120",
        "Protocol or label changes     forbidden",
        "Pre-statistics adjudication   forbidden",
        "```",
        "",
        "## Package Checks",
        "",
        f"- Reviewer A rows: {len(a_rows)}",
        f"- Reviewer B rows: {len(b_rows)}",
        f"- Master rows: {len(master)}",
        f"- A/B ID sets identical: {set(a_ids) == set(b_ids)}",
        f"- A IDs match master: {set(a_ids) == set(master_ids)}",
        f"- B IDs match master: {set(b_ids) == set(master_ids)}",
        f"- A/B deterministic order differs: {a_ids != b_ids}",
        f"- Reviewer visible forbidden fields leaked: {len(leaked)}",
    ]
    if leaked:
        lines.append(f"  - leaked_fields: {', '.join(leaked)}")

    lines.extend([
        "",
        "Reviewer visible fields:",
        "",
        "```text",
        *visible_fields,
        "```",
        "",
        "## Sampling Is Private, Not Gold",
        "",
        "The following counts are sampling strata only. They must not be described as Gold label distributions.",
        "",
        "### Target Core Strata",
        "",
        *[f"- {k}: {v}" for k, v in count(private, "target_core_stratum").items()],
        "",
        "### Source Distribution",
        "",
        *[f"- {k}: {v}" for k, v in count(private, "canonical_storyline_id").items()],
        "",
        "## Reviewer Zip Contents",
        "",
        "### Reviewer A",
        "",
        "```text",
        *zip_names(A_ZIP),
        "```",
        "",
        "### Reviewer B",
        "",
        "```text",
        *zip_names(B_ZIP),
        "```",
        "",
        "## Hashes",
        "",
        f"- Reviewer A zip SHA-256: `{sha256(A_ZIP)}`",
        f"- Reviewer B zip SHA-256: `{sha256(B_ZIP)}`",
        f"- Master SHA-256: `{sha256(MASTER)}`",
        f"- Private strata SHA-256: `{sha256(PRIVATE)}`",
        "",
        "## Go/No-Go Procedure",
        "",
        "```text",
        "dual independent annotation",
        "-> merge A/B raw results",
        "-> validation",
        "-> raw agreement statistics",
        "-> Go/No-Go decision",
        "-> adjudication queue only if passed",
        "```",
        "",
        "Fixed thresholds:",
        "",
        "```text",
        "core four-class agreement >= 0.80",
        "Cohen's kappa >= 0.60",
        "linkable agreement >= 0.90",
        "hierarchical compatibility >= 0.85",
        "systematic_rule_defect = 0",
        "```",
        "",
        "## Reporting Boundary",
        "",
        "If this calibration passes, the valid paper wording is:",
        "",
        "> Protocol v1.1 passed core four-class calibration on fresh CrowdStrike, Vision Pro, Starship, and independent Hard Pool samples.",
        "",
        "Do not claim that all six Storylines independently passed this calibration, because SL22_QATAR, SL26_USA, and SL24_EU_AI_ACT do not appear in this fresh-sample calibration after strict exclusion.",
        "",
        "## Manifest Cross-Check",
        "",
        f"- manifest version: `{manifest.get('version')}`",
        f"- manifest status: `{manifest.get('status')}`",
        f"- random seed: `{manifest.get('random_seed')}`",
        f"- protocol version: `{manifest.get('protocol_version')}`",
        f"- event card version: `{manifest.get('event_card_version')}`",
        f"- factorized_gold: `{manifest.get('factorized_gold')}`",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "report": str(REPORT),
        "reviewer_A_rows": len(a_rows),
        "reviewer_B_rows": len(b_rows),
        "id_sets_identical": set(a_ids) == set(b_ids),
        "orders_differ": a_ids != b_ids,
        "leaked_forbidden_fields": leaked,
        "sha256": sha256(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
