import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
BRIDGE20 = BASE / "20_bridge_11_expert_review"
BRIDGE11_ANALYSIS = BRIDGE20 / "expert_review_analysis"
PREV_BRIDGE = BASE / "19_bridge_calibration_30_v1_1"
PROTO = BASE / "18_protocol_v1_1_final_and_bridge_prep"
FROZEN = BASE / "14_event_card_v3_2_frozen"
OUT = BASE / "21_cleaner_bridge_v1_1b_eligibility"

SEED = 20260722_2
TARGETS = {
    "atomic_vs_episode": 22,
    "episode_vs_storyline": 22,
    "storyline_vs_none": 14,
    "multi_event_or_ambiguous": 8,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def collect_seen(annotation_root: Path, output_root: Path) -> tuple[set[str], set[str], list[dict]]:
    seen_ids, seen_hashes = set(), set()
    ledger = []
    text_cols = ["text", "post_text", "tweet_text", "text_raw", "text_clean", "text_normalized", "mention_text"]
    id_cols = ["tweet_id", "source_tweet_id", "target_tweet_id"]
    for path in annotation_root.rglob("*"):
        if not path.is_file() or output_root in path.parents:
            continue
        if path.suffix.lower() not in {".csv", ".jsonl"}:
            continue
        source_ids, source_hashes = set(), set()
        try:
            if path.suffix.lower() == ".csv":
                rows = read_csv(path)
                for row in rows:
                    for col in id_cols:
                        if row.get(col):
                            source_ids.add(str(row[col]).strip())
                    for col in text_cols:
                        if row.get(col):
                            source_hashes.add(text_hash(row[col]))
            else:
                for row in load_jsonl(path):
                    for col in id_cols:
                        if row.get(col):
                            source_ids.add(str(row[col]).strip())
                    for col in text_cols:
                        if row.get(col):
                            source_hashes.add(text_hash(str(row[col])))
        except Exception as exc:
            ledger.append({
                "source_path": str(path),
                "tweet_id_count": 0,
                "text_hash_count": 0,
                "status": "read_failed",
                "note": repr(exc),
            })
            continue
        seen_ids.update(source_ids)
        seen_hashes.update(source_hashes)
        if source_ids or source_hashes:
            ledger.append({
                "source_path": str(path),
                "tweet_id_count": len(source_ids),
                "text_hash_count": len(source_hashes),
                "status": "included",
                "note": "",
            })
    return seen_ids, seen_hashes, ledger


def has_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(term.lower() in low for term in terms)


def add_candidate(candidates: list[dict], row: dict, family: str, side: str, score: int, reason: str) -> None:
    text = row.get("text_clean") or row.get("text_raw") or ""
    candidates.append({
        **row,
        "intended_boundary_family": family,
        "intended_candidate_side": side,
        "candidate_generation_score": score,
        "candidate_generation_reason": reason,
        "text_hash": text_hash(text),
    })


def generate_candidates(rows: list[dict], seen_ids: set[str], seen_hashes: set[str]) -> tuple[list[dict], list[dict], Counter, Counter, Counter]:
    raw_counts, seen_counts, eligible_counts = Counter(), Counter(), Counter()
    eligible = []
    excluded = []
    for row in rows:
        sl = row.get("canonical_storyline_id") or row.get("primary_storyline_id") or ""
        raw_counts[sl] += 1
        text = row.get("text_clean") or row.get("text_raw") or ""
        tid = str(row.get("tweet_id") or "")
        h = text_hash(text)
        reasons = []
        if tid in seen_ids:
            reasons.append("seen_tweet_id")
        if h in seen_hashes:
            reasons.append("seen_text_hash")
        if not norm_text(text):
            reasons.append("empty_text")
        if reasons:
            seen_counts[sl] += 1
            excluded.append({
                "tweet_id": tid,
                "text_hash": h,
                "canonical_storyline_id": sl,
                "canonical_query_id": row.get("canonical_query_id", ""),
                "exclusion_reason": "|".join(reasons),
            })
            continue
        eligible_counts[sl] += 1
        eligible.append(row)

    candidates = []
    for row in eligible:
        text = row.get("text_clean") or row.get("text_raw") or ""
        low = text.lower()
        sl = row.get("canonical_storyline_id", "")
        q = row.get("canonical_query_id", "")

        # Atomic vs Episode candidates.
        if sl == "SL24_CROWDSTRIKE_OUTAGE":
            if has_any(low, ["faulty update", "content update", "blue screen", "bsod", "c-00000291", "safe mode", "channel file", "workaround"]):
                add_candidate(candidates, row, "atomic_vs_episode", "atomic_or_episode", 90, "CrowdStrike atomic/episode evidence")
            elif has_any(low, ["global it outage", "largest it outage", "crowdstrike outage", "airlines", "cancelled flights", "delays"]):
                add_candidate(candidates, row, "atomic_vs_episode", "episode_side", 70, "CrowdStrike whole-episode evidence")
        if sl == "SL23_VISION_PRO_ROLLOUT":
            if has_any(low, ["visionos sdk", "developer tools", "xcode 15", "$3,499", "3499", "pre-order", "preorder", "developer kits", "developer labs"]):
                add_candidate(candidates, row, "atomic_vs_episode", "atomic_or_episode", 85, "Vision Pro atomic/episode evidence")
            elif has_any(low, ["apple unveiled", "apple vision pro", "spatial computer", "launch", "rollout"]):
                add_candidate(candidates, row, "atomic_vs_episode", "episode_side", 65, "Vision Pro episode-level discussion")
        if sl == "SL23_STARSHIP_FLIGHT_TESTS":
            if has_any(low, ["flight termination system", "fts", "hot-stage", "hot staging", "propellant transfer", "payload door", "reentry", "lost on reentry", "booster", "upper stage"]):
                add_candidate(candidates, row, "atomic_vs_episode", "atomic_or_episode", 90, "Starship atomic/episode evidence")
            elif has_any(low, ["integrated flight test", "flight test", "ift1", "ift2", "ift3", "test launch", "starship launch"]):
                add_candidate(candidates, row, "atomic_vs_episode", "episode_side", 70, "Starship episode-level discussion")

        # Episode vs Storyline candidates.
        if sl != "HARD_POOL" and has_any(low, ["ift1", "ift2", "ift3", "flight test", "preorder", "pre-order", "launch day", "developer tools", "blue screen", "bsod", "airlines", "recovery", "workaround"]):
            add_candidate(candidates, row, "episode_vs_storyline", "episode_side", 82, "Explicit episode discriminator candidate")
        elif sl != "HARD_POOL" and has_any(low, ["crowdstrike", "vision pro", "starship", "spacex"]):
            add_candidate(candidates, row, "episode_vs_storyline", "storyline_side", 58, "Broad storyline candidate")

        # Storyline vs None candidates. Include clean linkable and clean nonlinkable possibilities for screening.
        if q.startswith("QH-02") and has_any(low, ["microsoft outage", "azure outage", "windows outage"]) and not has_any(low, ["crowdstrike", "falcon"]):
            add_candidate(candidates, row, "storyline_vs_none", "clean_none_side", 88, "Non-CrowdStrike outage hard negative")
        if q.startswith("QH-03") and has_any(low, ["quest", "hololens", "meta quest", "mixed reality headset"]):
            add_candidate(candidates, row, "storyline_vs_none", "clean_none_side", 84, "Vision Pro competitor/background hard negative")
        if q.startswith("QH-05") and has_any(low, ["us executive order", "uk ai safety", "china ai", "ai safety summit"]) and not has_any(low, ["eu ai act"]):
            add_candidate(candidates, row, "storyline_vs_none", "clean_none_side", 82, "Non-EU AI regulation hard negative")
        if sl != "HARD_POOL" and has_any(low, ["crowdstrike", "vision pro", "starship"]) and has_any(low, ["consequence", "impact", "affected", "mocked", "reaction", "what does this mean", "survived"]):
            add_candidate(candidates, row, "storyline_vs_none", "event_anchored_reaction_watch", 86, "Event-anchored reaction watch candidate")

        # Multi / ambiguous candidates.
        if has_any(low, ["both", " and ", "as well as", "two", "multiple", "twice"]):
            if has_any(low, ["booster", "ship", "stage", "sdk", "developer labs", "political agreement", "parliament", "crowdstrike", "microsoft", "starship", "vision pro"]):
                add_candidate(candidates, row, "multi_event_or_ambiguous", "multi_or_ambiguous_candidate", 78, "Potential parallel event propositions")
        if len(text.split()) < 18 and has_any(low, ["crowdstrike", "vision pro", "starship", "microsoft outage"]):
            add_candidate(candidates, row, "multi_event_or_ambiguous", "low_context_candidate", 62, "Low-context boundary candidate")

    return candidates, excluded, raw_counts, seen_counts, eligible_counts


def select_candidate_pool(candidates: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    for row in candidates:
        row["_rand"] = rng.random()
    grouped = defaultdict(list)
    for row in candidates:
        grouped[(row["intended_boundary_family"], row["canonical_storyline_id"], row["intended_candidate_side"])].append(row)
    selected = []
    used_tweet, used_hash = set(), set()

    quotas = [
        ("atomic_vs_episode", "SL24_CROWDSTRIKE_OUTAGE", "atomic_or_episode", 4),
        ("atomic_vs_episode", "SL24_CROWDSTRIKE_OUTAGE", "episode_side", 3),
        ("atomic_vs_episode", "SL23_VISION_PRO_ROLLOUT", "atomic_or_episode", 4),
        ("atomic_vs_episode", "SL23_VISION_PRO_ROLLOUT", "episode_side", 3),
        ("atomic_vs_episode", "SL23_STARSHIP_FLIGHT_TESTS", "atomic_or_episode", 4),
        ("atomic_vs_episode", "SL23_STARSHIP_FLIGHT_TESTS", "episode_side", 4),
        ("episode_vs_storyline", "SL24_CROWDSTRIKE_OUTAGE", "episode_side", 4),
        ("episode_vs_storyline", "SL24_CROWDSTRIKE_OUTAGE", "storyline_side", 3),
        ("episode_vs_storyline", "SL23_VISION_PRO_ROLLOUT", "episode_side", 3),
        ("episode_vs_storyline", "SL23_VISION_PRO_ROLLOUT", "storyline_side", 4),
        ("episode_vs_storyline", "SL23_STARSHIP_FLIGHT_TESTS", "episode_side", 4),
        ("episode_vs_storyline", "SL23_STARSHIP_FLIGHT_TESTS", "storyline_side", 4),
        ("storyline_vs_none", "HARD_POOL", "clean_none_side", 7),
        ("storyline_vs_none", "SL24_CROWDSTRIKE_OUTAGE", "event_anchored_reaction_watch", 3),
        ("storyline_vs_none", "SL23_VISION_PRO_ROLLOUT", "event_anchored_reaction_watch", 2),
        ("storyline_vs_none", "SL23_STARSHIP_FLIGHT_TESTS", "event_anchored_reaction_watch", 2),
        ("multi_event_or_ambiguous", "HARD_POOL", "multi_or_ambiguous_candidate", 2),
        ("multi_event_or_ambiguous", "SL24_CROWDSTRIKE_OUTAGE", "multi_or_ambiguous_candidate", 2),
        ("multi_event_or_ambiguous", "SL23_VISION_PRO_ROLLOUT", "multi_or_ambiguous_candidate", 2),
        ("multi_event_or_ambiguous", "SL23_STARSHIP_FLIGHT_TESTS", "multi_or_ambiguous_candidate", 2),
    ]

    def take_from_pool(family: str, story: str, side: str, count: int) -> list[dict]:
        pool = sorted(
            grouped[(family, story, side)],
            key=lambda r: (-int(r["candidate_generation_score"]), r["_rand"]),
        )
        out = []
        for row in pool:
            tid = str(row.get("tweet_id") or "")
            h = row["text_hash"]
            if tid in used_tweet or h in used_hash:
                continue
            out.append(row)
            used_tweet.add(tid)
            used_hash.add(h)
            if len(out) == count:
                break
        if len(out) < count:
            raise RuntimeError(f"Insufficient candidates for {family}/{story}/{side}: {len(out)}/{count}")
        return out

    for family, story, side, count in quotas:
        selected.extend(take_from_pool(family, story, side, count))

    family_counts = Counter(row["intended_boundary_family"] for row in selected)
    for family, target in TARGETS.items():
        if family_counts[family] != target:
            raise RuntimeError(f"Quota mismatch for {family}: {family_counts[family]}/{target}")

    selected.sort(key=lambda r: (r["intended_boundary_family"], r["intended_candidate_side"], r["_rand"]))
    for i, row in enumerate(selected, 1):
        row["eligibility_id"] = f"CB11B_ELIG_{i:03d}"
    return selected


def write_screener_package(root: Path, screener: str, shared_files: list[Path], screener_csv: Path) -> Path:
    pkg_root = root / f"Cleaner_Bridge_Eligibility_Screener_{screener}"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    (pkg_root / "shared").mkdir(parents=True)
    (pkg_root / f"screener_{screener}").mkdir(parents=True)
    for file in shared_files:
        shutil.copy2(file, pkg_root / "shared" / file.name)
    shutil.copy2(screener_csv, pkg_root / f"screener_{screener}" / screener_csv.name)
    zip_path = root / f"Cleaner_Bridge_Eligibility_Screener_{screener}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in pkg_root.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(pkg_root.parent))
    return zip_path


def main() -> None:
    for sub in ["public_protocol", "candidate_pool", "eligibility_screening", "private", "screener_distribution"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(CANONICAL)
    seen_ids, seen_hashes, ledger = collect_seen(ROOT / "annotation", OUT)
    candidates, excluded, raw_counts, seen_counts, eligible_counts = generate_candidates(rows, seen_ids, seen_hashes)
    selected = select_candidate_pool(candidates)

    public_fields = [
        "eligibility_id",
        "text",
        "created_at",
        "media_present",
        "intended_boundary_family",
        "event_proposition_present",
        "relation_to_event",
        "intended_boundary_applicable",
        "candidate_side_identifiable",
        "requires_external_inference",
        "incidental_or_background_only",
        "eligible_for_clean_bridge",
        "eligibility_reason",
    ]
    private_fields = [
        "eligibility_id",
        "tweet_id",
        "text",
        "created_at",
        "media_present",
        "url",
        "author_handle",
        "canonical_storyline_id",
        "canonical_query_id",
        "source_storyline_ids",
        "source_query_ids",
        "source_paths",
        "intended_boundary_family",
        "intended_candidate_side",
        "candidate_generation_score",
        "candidate_generation_reason",
        "text_hash",
    ]
    public_rows = []
    private_rows = []
    for row in selected:
        text = row.get("text_clean") or row.get("text_raw") or ""
        public_rows.append({
            "eligibility_id": row["eligibility_id"],
            "text": text,
            "created_at": row.get("created_at", ""),
            "media_present": row.get("media_present", ""),
            "intended_boundary_family": row["intended_boundary_family"],
            "event_proposition_present": "",
            "relation_to_event": "",
            "intended_boundary_applicable": "",
            "candidate_side_identifiable": "",
            "requires_external_inference": "",
            "incidental_or_background_only": "",
            "eligible_for_clean_bridge": "",
            "eligibility_reason": "",
        })
        private_rows.append({
            "eligibility_id": row["eligibility_id"],
            "tweet_id": row.get("tweet_id", ""),
            "text": text,
            "created_at": row.get("created_at", ""),
            "media_present": row.get("media_present", ""),
            "url": row.get("url", ""),
            "author_handle": row.get("author_handle", ""),
            "canonical_storyline_id": row.get("canonical_storyline_id", ""),
            "canonical_query_id": row.get("canonical_query_id", ""),
            "source_storyline_ids": json.dumps(row.get("source_storyline_ids", []), ensure_ascii=False),
            "source_query_ids": json.dumps(row.get("source_query_ids", []), ensure_ascii=False),
            "source_paths": json.dumps(row.get("source_paths", []), ensure_ascii=False),
            "intended_boundary_family": row["intended_boundary_family"],
            "intended_candidate_side": row["intended_candidate_side"],
            "candidate_generation_score": row["candidate_generation_score"],
            "candidate_generation_reason": row["candidate_generation_reason"],
            "text_hash": row["text_hash"],
        })

    master_csv = OUT / "candidate_pool" / "cleaner_bridge_v1_1b_candidate_pool_66_master.csv"
    write_csv(master_csv, private_rows, private_fields)
    screener_a = OUT / "eligibility_screening" / "cleaner_bridge_v1_1b_screener_A.csv"
    screener_b = OUT / "eligibility_screening" / "cleaner_bridge_v1_1b_screener_B.csv"
    write_csv(screener_a, public_rows, public_fields)
    write_csv(screener_b, public_rows, public_fields)
    write_csv(OUT / "private" / "cleaner_bridge_v1_1b_private_strata.csv", private_rows, private_fields)
    write_csv(OUT / "private" / "exclusion_ledger.csv", ledger, ["source_path", "tweet_id_count", "text_hash_count", "status", "note"])
    write_csv(OUT / "private" / "canonical_excluded_candidates.csv", excluded[:5000], ["tweet_id", "text_hash", "canonical_storyline_id", "canonical_query_id", "exclusion_reason"])

    shutil.copy2(PROTO / "protocol" / "annotation_protocol_v1_1_final.md", OUT / "public_protocol" / "annotation_protocol_v1_1_final.md")
    shutil.copy2(PREV_BRIDGE / "public_protocol" / "frozen_registry_reference.json", OUT / "public_protocol" / "frozen_registry_reference.json")
    shutil.copy2(FROZEN / "IFT2_generic_loss_fallback_policy.md", OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md")

    schema = {
        "event_proposition_present": ["true", "false"],
        "relation_to_event": [
            "direct_event_support",
            "event_anchored_reaction",
            "incidental_background_mention",
            "unrelated",
            "ambiguous",
        ],
        "intended_boundary_applicable": ["true", "false"],
        "candidate_side_identifiable": ["true", "false"],
        "requires_external_inference": ["true", "false"],
        "incidental_or_background_only": ["true", "false"],
        "eligible_for_clean_bridge": ["true", "false"],
    }
    schema_path = OUT / "public_protocol" / "cleaner_bridge_eligibility_field_schema.json"
    schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    protocol_path = OUT / "public_protocol" / "cleaner_bridge_eligibility_screening_protocol.md"
    protocol_path.write_text(
        "\n".join([
            "# Cleaner Bridge v1.1b Eligibility Screening Protocol",
            "",
            "This screening decides whether candidate posts are clean enough to enter the final Cleaner Bridge annotation. It is not Gold annotation.",
            "",
            "Screen independently. Do not discuss rows with the other screener. Do not use external search, original links, images, AI tools, or query folders.",
            "",
            "## Required Fields",
            "",
            "- `event_proposition_present`: true if the post directly supports or is necessarily anchored by a registered event proposition. For clean None-side Storyline-vs-None candidates, this may be false only when the sample is clearly a non-event/background case.",
            "- `relation_to_event`: `direct_event_support`, `event_anchored_reaction`, `incidental_background_mention`, `unrelated`, or `ambiguous`.",
            "- `intended_boundary_applicable`: true if the post actually tests the displayed boundary family.",
            "- `candidate_side_identifiable`: true if the post clearly falls on one side of the intended boundary, even if that side is the clean None side.",
            "- `requires_external_inference`: true if the boundary can only be judged by outside facts, images, URLs, or hidden query context.",
            "- `incidental_or_background_only`: true if the registered event/entity is merely rhetorical, incidental, or removable without changing the main point.",
            "- `eligible_for_clean_bridge`: true only when the row cleanly tests the intended boundary.",
            "- `eligibility_reason`: concise reason.",
            "",
            "## Hard Eligibility Rule",
            "",
            "For Atomic-vs-Episode, Episode-vs-Storyline, and Multi/Ambiguous candidates, eligible rows should satisfy:",
            "",
            "```text",
            "event_proposition_present = true",
            "intended_boundary_applicable = true",
            "candidate_side_identifiable = true",
            "requires_external_inference = false",
            "incidental_or_background_only = false",
            "relation_to_event in {direct_event_support, event_anchored_reaction}",
            "```",
            "",
            "For Storyline-vs-None, clean None-side examples may be eligible when they are clearly non-event/background cases, but they must still have:",
            "",
            "```text",
            "intended_boundary_applicable = true",
            "candidate_side_identifiable = true",
            "requires_external_inference = false",
            "relation_to_event in {direct_event_support, event_anchored_reaction, incidental_background_mention, unrelated}",
            "```",
            "",
            "Do not mark ambiguous relation cases eligible.",
            "",
            "## Boundary Definitions",
            "",
            "### Atomic vs Episode",
            "",
            "Eligible only if the post clearly belongs to one Episode and the only intended dispute is whether sibling-Atomic discriminating evidence is sufficient.",
            "",
            "Reject product attributes, general reviews, broad industry talk, rhetorical examples, and incidental mentions.",
            "",
            "### Episode vs Storyline",
            "",
            "Eligible only if the post clearly supports the registered Storyline and the intended dispute is whether a unique Episode discriminator exists.",
            "",
            "### Storyline vs None",
            "",
            "Eligible Storyline-side rows require a registered event to be necessary to the main meaning. Eligible None-side rows must be clean product attributes, general reviews, rhetorical examples, or background mentions where deleting the event/entity leaves the main point intact.",
            "",
            "### Multi-event / Ambiguous",
            "",
            "Eligible only if the text genuinely contains multiple parallel event propositions or remains underdetermined after all rules. Listing multiple entities, products, or policy names is not enough.",
            "",
            "## Disagreement Rule",
            "",
            "A row enters the final Cleaner Bridge candidate pool only if both screeners agree on all hard eligibility fields and both mark `eligible_for_clean_bridge=true`. Any disagreement excludes the row; no eligibility adjudication is used.",
            "",
        ]),
        encoding="utf-8",
    )

    contamination_examples = OUT / "public_protocol" / "bridge_30_contamination_counterexamples.md"
    contamination_rows = read_csv(BRIDGE11_ANALYSIS / "bridge_11_contamination_cases.csv")
    contamination_examples.write_text(
        "\n".join([
            "# Bridge 30 Contamination Counterexamples",
            "",
            "These examples are for eligibility screening calibration only. They must not re-enter Cleaner Bridge.",
            "",
            *[
                f"- {r['bridge_sample_id']} ({r['intended_boundary_family']}): {r['expert_reason']}"
                for r in contamination_rows
            ],
            "",
        ]),
        encoding="utf-8",
    )

    shared_files = [
        OUT / "public_protocol" / "annotation_protocol_v1_1_final.md",
        OUT / "public_protocol" / "frozen_registry_reference.json",
        OUT / "public_protocol" / "IFT2_generic_loss_fallback_policy.md",
        schema_path,
        protocol_path,
        contamination_examples,
    ]
    zip_a = write_screener_package(OUT / "screener_distribution", "A", shared_files, screener_a)
    zip_b = write_screener_package(OUT / "screener_distribution", "B", shared_files, screener_b)

    boundary_counts = Counter(r["intended_boundary_family"] for r in private_rows)
    side_counts = Counter((r["intended_boundary_family"], r["intended_candidate_side"]) for r in private_rows)
    story_counts = Counter(r["canonical_storyline_id"] for r in private_rows)

    report_path = OUT / "cleaner_bridge_v1_1b_eligibility_preparation_report.md"
    report_path.write_text(
        "\n".join([
            "# Cleaner Bridge v1.1b Eligibility Preparation Report",
            "",
            "## Status",
            "",
            "Candidate pool and two independent eligibility screening packages are prepared. This is the final Bridge attempt for the six-class route unless the eligibility screen invalidates the candidate pool.",
            "",
            "## Counts",
            "",
            f"- candidate_pool_size: {len(private_rows)}",
            f"- random_seed: `{SEED}`",
            f"- canonical_input_records: {len(rows)}",
            f"- seen_tweet_ids_excluded: {len(seen_ids)}",
            f"- seen_text_hashes_excluded: {len(seen_hashes)}",
            "",
            "## Intended Boundary Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(boundary_counts.items())],
            "",
            "## Intended Candidate Side Counts",
            "",
            *[f"- {k[0]} / {k[1]}: {v}" for k, v in sorted(side_counts.items())],
            "",
            "## Storyline Counts",
            "",
            *[f"- {k}: {v}" for k, v in sorted(story_counts.items())],
            "",
            "## Eligible Pool by Storyline After Exclusions",
            "",
            *[
                f"- {k}: raw={raw_counts[k]}, excluded_seen={seen_counts[k]}, eligible={eligible_counts[k]}"
                for k in sorted(raw_counts)
            ],
            "",
            "Strict exclusions leave no unseen eligible posts for `SL22_QATAR`, `SL26_USA`, or `SL24_EU_AI_ACT`; Cleaner Bridge can only validate v1.1 on Storylines that still have unseen samples.",
            "",
            "## Next Step",
            "",
            "Two screeners independently complete the eligibility files. Only rows where both screeners agree on all hard fields and both mark `eligible_for_clean_bridge=true` can enter final Cleaner Bridge sampling.",
            "",
            "## Screener Packages",
            "",
            f"- Screener A: `{zip_a}`",
            f"- Screener B: `{zip_b}`",
            "",
        ]),
        encoding="utf-8",
    )

    manifest_path = OUT / "private" / "cleaner_bridge_v1_1b_eligibility_manifest.json"
    output_files = [p for p in OUT.rglob("*") if p.is_file() and p != manifest_path]
    manifest = {
        "version": "cleaner_bridge_v1.1b_eligibility",
        "status": "frozen_before_eligibility_screening",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "candidate_pool_size": len(private_rows),
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": sha256_file(CANONICAL),
        "event_card_version": "v3.2_frozen_unchanged",
        "protocol_version": "v1.1_unchanged",
        "bridge_30_status": "archived_as_contaminated",
        "factorized_gold": "watchlist_only_not_enabled",
        "boundary_counts": dict(boundary_counts),
        "storyline_counts": dict(story_counts),
        "eligible_pool_by_storyline": {
            k: {"raw": raw_counts[k], "excluded_seen": seen_counts[k], "eligible": eligible_counts[k]}
            for k in sorted(raw_counts)
        },
        "output_hashes": {str(p.relative_to(OUT)): sha256_file(p) for p in output_files},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "candidate_pool_size": len(private_rows),
        "boundary_counts": dict(boundary_counts),
        "storyline_counts": dict(story_counts),
        "screener_A_zip": str(zip_a),
        "screener_B_zip": str(zip_b),
        "status": manifest["status"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
