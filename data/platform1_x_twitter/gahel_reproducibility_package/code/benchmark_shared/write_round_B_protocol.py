from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
AUDIT_DIR = DATASET_ROOT / "annotation" / "event_cards_expansion_draft"
ROUND_B_V2 = AUDIT_DIR / "social_coverage_review_round_B_v2.csv"
SPLIT_AUDIT = AUDIT_DIR / "split_child_sampling_audit.csv"
PROTOCOL = AUDIT_DIR / "round_B_social_coverage_protocol_v1.0.md"
MANIFEST = AUDIT_DIR / "round_B_social_coverage_protocol_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    lines = [
        "# Round B Social Coverage Review Protocol v1.0",
        "",
        "## Scope",
        "",
        "Round B verifies whether an authoritative Event Card candidate has independently recognizable support in the current social-media data.",
        "",
        "Round B does not re-decide whether the real-world event exists; that was Round A.",
        "",
        "## Inputs",
        "",
        "- `social_coverage_review_round_B_v2.csv`",
        "- `event_card_coverage_matrix_v2.csv`",
        "- `storylines_v2_draft.csv`",
        "- `episodes_v2_draft.csv`",
        "- `atomic_events_v2_draft.csv`",
        "- `authoritative_sources_round_A.csv`",
        "",
        "## Labels",
        "",
        "Use exactly one label per row:",
        "",
        "- `exact_candidate_support`: the post mainly supports the candidate event itself.",
        "- `parent_level_only_support`: the post supports only the parent level, not this exact candidate.",
        "- `background_mention`: the candidate is mentioned only as background or context.",
        "- `out_of_scope`: the post is outside the current Event Card space.",
        "- `noise`: spam, malformed text, or irrelevant content.",
        "",
        "For Atomic candidates, the parent level is the Episode. For Episode candidates, the parent level is the Storyline.",
        "",
        "## Review Order",
        "",
        "1. All 10 split children.",
        "2. All EU AI Act candidates and samples.",
        "3. Remaining Atomic candidates.",
        "4. Episode candidates.",
        "",
        "## Reviewer Plan",
        "",
        "- Primary reviewer: all Round B rows.",
        "- Second reviewer: all split-child rows, all EU AI Act rows, and a 20% deterministic sample of the remaining rows.",
        "",
        "Report:",
        "",
        "- five-class agreement;",
        "- Cohen's kappa;",
        "- exact-vs-nonexact binary agreement;",
        "- candidate-retention decision agreement.",
        "",
        "## Pre-registered Candidate Retention Rules",
        "",
        "Atomic candidate:",
        "",
        "- `keep`: `manual_exact_support_n >= 5`, `manual_precision_estimate >= 0.20`, and no systematic boundary error.",
        "- `sparse_but_usable`: `manual_exact_support_n` in `[3, 4]`, Round A boundary is clear, and the candidate is not used as a stable class-level metric.",
        "- `demote/remove`: `manual_exact_support_n <= 2`, or most support is only parent-level, or errors are systematic.",
        "",
        "EU AI Act remains subject to the same boundary standard despite being naturally sparse.",
        "",
        "Episode candidate:",
        "",
        "- Keep when stable Episode-level expression exists and adjacent Episode boundaries remain distinguishable.",
        "- Revise or merge when posts only support the Storyline or the Episode boundary is query-created rather than evidence-supported.",
        "",
        "## Metrics Per Candidate",
        "",
        "- `manual_review_n`",
        "- `manual_exact_support_n`",
        "- `manual_parent_level_n`",
        "- `manual_background_n`",
        "- `manual_out_of_scope_n`",
        "- `manual_noise_n`",
        "- `manual_precision_estimate = exact_candidate_support / manual_review_n`",
        "- `linkable_support_rate = (exact_candidate_support + parent_level_only_support) / manual_review_n`",
        "- `second_reviewer_agreement`",
        "- `final_boundary_decision`",
        "- `review_reason`",
        "",
        "## Round C",
        "",
        "Do not start formal Round C until Round B is completed and candidate retention decisions are applied.",
    ]
    PROTOCOL.write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "version": "round_B_social_coverage_protocol_v1.0",
        "status": "frozen_before_round_B_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "round_B_v2": str(ROUND_B_V2),
        "round_B_v2_sha256": sha256_file(ROUND_B_V2),
        "split_child_sampling_audit": str(SPLIT_AUDIT),
        "split_child_sampling_audit_sha256": sha256_file(SPLIT_AUDIT),
        "protocol": str(PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
