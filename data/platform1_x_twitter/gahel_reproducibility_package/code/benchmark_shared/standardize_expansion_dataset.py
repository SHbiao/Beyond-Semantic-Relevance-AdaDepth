from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


DATASET_ROOT = Path("E:/blue_bird/download_data") / "\u7406\u8bba\u6d4b\u8bd5\u96c6"
RAW_ROOT = DATASET_ROOT / "raw"
NORMALIZED_DIR = DATASET_ROOT / "normalized_expansion"
DEDUP_DIR = DATASET_ROOT / "deduplicated_expansion"
REPORT_DIR = DATASET_ROOT / "reports" / "expansion_standardization"

CSV_FIELDS = [
    "mention_id",
    "tweet_id",
    "text_raw",
    "text_clean",
    "created_at",
    "lang",
    "url",
    "author_handle",
    "media_present",
    "media_files",
    "media_urls",
    "reply_to_tweet_id",
    "quoted_tweet_id",
    "retweeted_tweet_id",
    "primary_storyline_id",
    "source_storyline_ids",
    "primary_query_id",
    "source_query_ids",
    "source_paths",
    "query_level_hint",
    "is_hard_pool_source",
    "duplicate_group_id",
    "duplicate_count",
    "exact_text_duplicate_group_id",
    "exact_text_duplicate_count",
    "tweet_id_text_variant",
    "text_variants",
    "cross_storyline_hit",
    "cross_query_count",
    "cross_storyline_count",
    "parse_status",
    "normalization_flags",
    "raw_record_hash",
]


def read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def short_hash(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="surrogatepass")).hexdigest()[:n]


def first_match(pattern: str, text: str, flags: int = re.MULTILINE) -> str | None:
    match = re.search(pattern, text, flags)
    return match.group(1).strip() if match else None


def parse_content(text: str) -> str:
    match = re.search(
        r"Content:\s*\r?\n-+\r?\n(?P<content>.*?)\r?\n-+\r?\n\r?\nStats:",
        text,
        flags=re.DOTALL,
    )
    if match:
        return re.sub(r"\r\n?", "\n", match.group("content")).strip()
    match = re.search(r"Content:\s*\r?\n-+\r?\n(?P<content>.*)", text, flags=re.DOTALL)
    return re.sub(r"\r\n?", "\n", match.group("content")).strip() if match else ""


def parse_media_urls(text: str) -> list[str]:
    section = re.search(r"=+\r?\nMEDIA\r?\n=+\r?\n(?P<section>.*)$", text, flags=re.DOTALL)
    if not section:
        return []
    urls = re.findall(r"\bURL:\s*(https?://\S+)", section.group("section"))
    return sorted(set(urls))


def normalize_text(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    clean = html.unescape(text)
    if clean != text:
        flags.append("html_unescaped")
    normalized = unicodedata.normalize("NFKC", clean)
    if normalized != clean:
        flags.append("unicode_nfkc")
    cleaned = normalized.replace("\u200b", "").replace("\ufeff", "")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
    if cleaned != normalized:
        flags.append("control_chars_removed")
    compact = re.sub(r"[ \t]+", " ", cleaned)
    compact = re.sub(r"\n{3,}", "\n\n", compact).strip()
    if compact != cleaned.strip():
        flags.append("whitespace_normalized")
    return compact, flags


def exact_text_key(text_clean: str) -> str:
    value = text_clean.lower()
    value = re.sub(r"https?://\S+", "<url>", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def query_level_hint(query_id: str) -> str:
    if query_id.startswith("QH-"):
        return "hard_pool"
    if re.match(r"^Q\d{2}-\d{2}A_", query_id):
        return "episode"
    if re.match(r"^Q\d{2}-\d{2}B_", query_id):
        return "atomic"
    return "unknown"


def query_prefix(query_id: str) -> str:
    match = re.match(r"^(QH-\d+|Q\d{2}-\d{2}[AB])", query_id)
    return match.group(1) if match else query_id


def query_priority(query_id: str) -> tuple[int, str]:
    level_rank = {"atomic": 0, "episode": 1, "hard_pool": 2}.get(query_level_hint(query_id), 3)
    return level_rank, query_prefix(query_id)


def associated_media_files(path: Path, tweet_id: str | None) -> list[str]:
    parent = path.parent
    stem = path.stem
    media = []
    for candidate in parent.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() == ".txt":
            continue
        if candidate.stem.startswith(stem) or (tweet_id and tweet_id in candidate.stem):
            media.append(str(candidate.relative_to(RAW_ROOT)))
    return sorted(set(media))


def parse_explicit_relation_ids(raw: str) -> tuple[bool | None, bool | None, bool | None, str | None, str | None, str | None]:
    reply_to = first_match(r"^(?:Reply To|In Reply To|Parent Tweet ID):\s*(\d+)\s*$", raw)
    quoted = first_match(r"^(?:Quoted Tweet ID|Quote Tweet ID):\s*(\d+)\s*$", raw)
    retweeted = first_match(r"^(?:Retweeted Tweet ID|Retweet Tweet ID):\s*(\d+)\s*$", raw)
    has_reply_marker = bool(re.search(r"^Reply To:\s*$", raw, flags=re.MULTILINE)) or reply_to is not None
    has_quote_marker = bool(re.search(r"^Flags:\s*Quote Tweet\s*$", raw, flags=re.MULTILINE)) or quoted is not None
    has_retweet_marker = bool(re.search(r"^Flags:\s*Retweet\s*$", raw, flags=re.MULTILINE)) or retweeted is not None
    return (
        True if has_reply_marker else None,
        True if has_quote_marker else None,
        True if has_retweet_marker else None,
        reply_to,
        quoted,
        retweeted,
    )


def story_query_from_path(path: Path) -> tuple[str, str]:
    rel = path.relative_to(RAW_ROOT)
    parts = rel.parts
    storyline = parts[0] if parts else ""
    query = parts[1] if len(parts) > 1 else "(story_root)"
    return storyline, query


def parse_record(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    raw_export = read_text(path)
    storyline, query_id = story_query_from_path(path)
    tweet_id = first_match(r"^Tweet ID:\s*(\S+)\s*$", raw_export)
    text_raw = parse_content(raw_export)
    text_clean, norm_flags = normalize_text(text_raw)
    created_at = first_match(r"^Created At:\s*(.+)\s*$", raw_export)
    media_urls = parse_media_urls(raw_export)
    media_files = associated_media_files(path, tweet_id)
    is_reply, is_quote, is_retweet, reply_to, quoted, retweeted = parse_explicit_relation_ids(raw_export)
    rel_path = str(path.relative_to(RAW_ROOT))
    parse_status = "ok"
    parse_flags = list(norm_flags)
    error = None
    if not tweet_id:
        parse_status = "warning"
        parse_flags.append("missing_tweet_id")
    if not text_raw:
        parse_status = "warning"
        parse_flags.append("missing_content")
    if "\ufffd" in raw_export or "\ufffd" in text_raw:
        parse_flags.append("replacement_character_present")
    if not created_at:
        parse_flags.append("missing_created_at")
    try:
        if created_at:
            datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        parse_flags.append("invalid_created_at_format")
    if parse_flags:
        error = {
            "source_path": rel_path,
            "tweet_id": tweet_id,
            "parse_status": parse_status,
            "normalization_flags": parse_flags,
        }
    record = {
        "mention_id": f"MENTION_{short_hash(rel_path)}",
        "tweet_id": tweet_id or "",
        "text_raw": text_raw,
        "text_clean": text_clean,
        "created_at": created_at or "",
        "lang": "en",
        "url": first_match(r"^URL:\s*(https?://\S+)\s*$", raw_export) or "",
        "author_handle": first_match(r"^Screen Name:\s*@?(.+)\s*$", raw_export) or "",
        "media_present": bool(media_files or media_urls),
        "media_files": media_files,
        "media_urls": media_urls,
        "reply_to_tweet_id": reply_to,
        "quoted_tweet_id": quoted,
        "retweeted_tweet_id": retweeted,
        "is_reply": is_reply,
        "is_quote": is_quote,
        "is_retweet": is_retweet,
        "primary_storyline_id": storyline,
        "source_storyline_ids": [storyline],
        "primary_query_id": query_id,
        "source_query_ids": [query_id],
        "source_paths": [rel_path],
        "query_level_hint": query_level_hint(query_id),
        "is_hard_pool_source": storyline == "HARD_POOL",
        "duplicate_group_id": None,
        "duplicate_count": 1,
        "exact_text_duplicate_group_id": None,
        "exact_text_duplicate_count": 1,
        "tweet_id_text_variant": False,
        "text_variants": [],
        "cross_storyline_hit": False,
        "cross_query_count": 1,
        "cross_storyline_count": 1,
        "parse_status": parse_status,
        "normalization_flags": sorted(set(parse_flags + ["lang_assumed_query_en"])),
        "raw_record_hash": sha256_text(raw_export),
    }
    return record, error


def json_default(value: Any) -> str:
    raise TypeError(f"Not serializable: {type(value)}")


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")


def csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write_csv(records: list[dict[str, Any]], path: Path, fields: list[str] = CSV_FIELDS) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({field: csv_value(record.get(field)) for field in fields})


def assign_exact_text_groups(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = exact_text_key(record["text_clean"])
        if key:
            groups[key].append(record)
    idx = 1
    duplicate_groups = {}
    for key in sorted(groups):
        group = groups[key]
        if len(group) <= 1:
            continue
        group_id = f"XTD_{idx:06d}_{short_hash(key, 8)}"
        idx += 1
        duplicate_groups[group_id] = group
        for record in group:
            record["exact_text_duplicate_group_id"] = group_id
            record["exact_text_duplicate_count"] = len(group)
    return duplicate_groups


def merge_tweet_id_groups(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing = []
    for record in records:
        if record["tweet_id"]:
            groups[record["tweet_id"]].append(record)
        else:
            missing.append(record)

    merged: list[dict[str, Any]] = []
    duplicate_groups: dict[str, list[dict[str, Any]]] = {}
    for tweet_id in sorted(groups):
        group = groups[tweet_id]
        primary = sorted(group, key=lambda r: (query_priority(r["primary_query_id"]), -len(r["text_raw"]), r["source_paths"][0]))[0].copy()
        story_ids = sorted({s for r in group for s in r["source_storyline_ids"]})
        query_ids = sorted({q for r in group for q in r["source_query_ids"]}, key=query_priority)
        paths = sorted({p for r in group for p in r["source_paths"]})
        text_variants = sorted({r["text_raw"] for r in group if r["text_raw"]}, key=lambda x: (-len(x), x))
        cleaned_variants = {exact_text_key(x) for x in text_variants}
        longest = text_variants[0] if text_variants else primary["text_raw"]
        clean, clean_flags = normalize_text(longest)
        media_files = sorted({m for r in group for m in r["media_files"]})
        media_urls = sorted({m for r in group for m in r["media_urls"]})
        flags = sorted({flag for r in group for flag in r["normalization_flags"]} | set(clean_flags))
        if len(group) > 1:
            flags.append("cross_query_duplicate" if len(query_ids) > 1 else "tweet_id_duplicate")
            duplicate_group_id = f"DUP_TWEET_{short_hash(tweet_id, 12)}"
            duplicate_groups[duplicate_group_id] = group
        else:
            duplicate_group_id = None
        if len(cleaned_variants) > 1:
            flags.append("tweet_id_text_variant")
        primary.update(
            {
                "mention_id": f"TWEET_{tweet_id}",
                "text_raw": longest,
                "text_clean": clean,
                "media_present": bool(media_files or media_urls),
                "media_files": media_files,
                "media_urls": media_urls,
                "primary_query_id": query_ids[0],
                "source_query_ids": query_ids,
                "primary_storyline_id": story_ids[0] if query_ids[0].startswith("QH-") else next((r["primary_storyline_id"] for r in group if r["primary_query_id"] == query_ids[0]), story_ids[0]),
                "source_storyline_ids": story_ids,
                "source_paths": paths,
                "query_level_hint": query_level_hint(query_ids[0]),
                "is_hard_pool_source": "HARD_POOL" in story_ids,
                "duplicate_group_id": duplicate_group_id,
                "duplicate_count": len(group),
                "tweet_id_text_variant": len(cleaned_variants) > 1,
                "text_variants": text_variants if len(cleaned_variants) > 1 else [],
                "cross_storyline_hit": len(story_ids) > 1,
                "cross_query_count": len(query_ids),
                "cross_storyline_count": len(story_ids),
                "parse_status": "warning" if any(r["parse_status"] != "ok" for r in group) else "ok",
                "normalization_flags": sorted(set(flags)),
            }
        )
        merged.append(primary)

    for record in missing:
        record = record.copy()
        record["duplicate_group_id"] = None
        merged.append(record)
    return sorted(merged, key=lambda r: (r["primary_storyline_id"], query_priority(r["primary_query_id"]), r["tweet_id"] or r["mention_id"])), duplicate_groups


def build_media_manifest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        for media_file in record["media_files"]:
            rows.append(
                {
                    "tweet_id": record["tweet_id"],
                    "mention_id": record["mention_id"],
                    "source_path": record["source_paths"][0] if record["source_paths"] else "",
                    "media_file": media_file,
                    "media_extension": Path(media_file).suffix.lower(),
                    "source_query_id": record["primary_query_id"],
                    "source_storyline_id": record["primary_storyline_id"],
                }
            )
        for media_url in record["media_urls"]:
            rows.append(
                {
                    "tweet_id": record["tweet_id"],
                    "mention_id": record["mention_id"],
                    "source_path": record["source_paths"][0] if record["source_paths"] else "",
                    "media_file": "",
                    "media_extension": "",
                    "media_url": media_url,
                    "source_query_id": record["primary_query_id"],
                    "source_storyline_id": record["primary_storyline_id"],
                }
            )
    return rows


def tweet_duplicate_group_rows(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for group_id, group in sorted(groups.items()):
        rows.append(
            {
                "duplicate_group_id": group_id,
                "tweet_id": group[0]["tweet_id"],
                "duplicate_count": len(group),
                "source_storyline_ids": sorted({s for r in group for s in r["source_storyline_ids"]}),
                "source_query_ids": sorted({q for r in group for q in r["source_query_ids"]}, key=query_priority),
                "source_paths": sorted({p for r in group for p in r["source_paths"]}),
                "tweet_id_text_variant": len({exact_text_key(r["text_clean"]) for r in group}) > 1,
            }
        )
    return rows


def exact_text_group_rows(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for group_id, group in sorted(groups.items()):
        rows.append(
            {
                "exact_text_duplicate_group_id": group_id,
                "duplicate_count": len(group),
                "unique_tweet_ids": len({r["tweet_id"] for r in group if r["tweet_id"]}),
                "source_storyline_ids": sorted({s for r in group for s in r["source_storyline_ids"]}),
                "source_query_ids": sorted({q for r in group for q in r["source_query_ids"]}, key=query_priority),
                "content_preview": group[0]["text_clean"][:300].replace("\n", " "),
            }
        )
    return rows


def cross_storyline_rows(dedup: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "tweet_id": r["tweet_id"],
            "mention_id": r["mention_id"],
            "primary_storyline_id": r["primary_storyline_id"],
            "source_storyline_ids": r["source_storyline_ids"],
            "primary_query_id": r["primary_query_id"],
            "source_query_ids": r["source_query_ids"],
            "cross_query_count": r["cross_query_count"],
            "cross_storyline_count": r["cross_storyline_count"],
            "is_hard_pool_source": r["is_hard_pool_source"],
            "text_clean_preview": r["text_clean"][:300].replace("\n", " "),
        }
        for r in dedup
        if r["cross_storyline_hit"] or r["cross_query_count"] > 1
    ]


def summarize_by_key(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    out = []
    for value in sorted({r[key] for r in records}):
        part = [r for r in records if r[key] == value]
        out.append(
            {
                key: value,
                "records": len(part),
                "unique_tweet_ids": len({r["tweet_id"] for r in part if r["tweet_id"]}),
                "hard_pool_records": sum(1 for r in part if r["is_hard_pool_source"]),
                "cross_query_records": sum(1 for r in part if r["cross_query_count"] > 1),
                "cross_storyline_records": sum(1 for r in part if r["cross_storyline_hit"]),
                "exact_text_duplicate_records": sum(1 for r in part if r["exact_text_duplicate_group_id"]),
                "media_present_records": sum(1 for r in part if r["media_present"]),
            }
        )
    return out


def warning_rows(raw_records: list[dict[str, Any]], dedup: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    query_counts = Counter(r["primary_query_id"] for r in raw_records)
    for query, count in sorted(query_counts.items()):
        if count > 1000:
            rows.append({"warning_type": "overrepresented_query", "id": query, "count": count, "note": "Do not delete raw; cap or stratify during sampling."})
        if count < 80:
            rows.append({"warning_type": "underrepresented_query", "id": query, "count": count, "note": "Do not supplement during standardization; review after Event Card coverage audit."})
    for r in dedup:
        if r["cross_storyline_hit"]:
            rows.append({"warning_type": "cross_storyline_duplicate", "id": r["tweet_id"], "count": r["cross_storyline_count"], "note": "|".join(r["source_storyline_ids"])})
    return rows


def write_report(raw_records: list[dict[str, Any]], dedup: list[dict[str, Any]], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> None:
    raw_by_story = Counter(r["primary_storyline_id"] for r in raw_records)
    dedup_by_story = Counter(r["primary_storyline_id"] for r in dedup)
    warning_counts = Counter(r["warning_type"] for r in warnings)
    parse_failures = sum(1 for r in raw_records if r["parse_status"] != "ok")
    normalization_flagged = len(errors)
    media_present = sum(1 for r in raw_records if r["media_present"])
    hard_pool_raw = sum(1 for r in raw_records if r["is_hard_pool_source"])
    hard_pool_dedup = sum(1 for r in dedup if "HARD_POOL" in r["source_storyline_ids"])
    tweet_duplicate_groups = len({r["duplicate_group_id"] for r in dedup if r["duplicate_count"] > 1})
    exact_text_groups = len({r["exact_text_duplicate_group_id"] for r in raw_records if r["exact_text_duplicate_group_id"]})
    cross_query_rows = sum(1 for r in dedup if r["cross_query_count"] > 1)
    cross_storyline_rows_n = sum(1 for r in dedup if r["cross_storyline_hit"])

    normalization_lines = [
        "# Expansion Normalization Report",
        "",
        "## Outputs",
        "",
        "- `normalized_expansion/all_mentions.jsonl`",
        "- `normalized_expansion/all_mentions.csv`",
        "- `normalized_expansion/media_manifest.csv`",
        "- `normalized_expansion/normalization_errors.jsonl`",
        "",
        "## Summary",
        "",
        f"- Raw text records: {len(raw_records)}",
        f"- Normalized records: {len(raw_records)}",
        f"- Parse failure records: {parse_failures}",
        f"- Normalization warning records: {normalization_flagged}",
        f"- Media-present records: {media_present}",
        f"- HARD_POOL source records: {hard_pool_raw}",
        "",
        "## Raw Storyline Counts",
        "",
        "| Storyline | Raw N |",
        "| --- | ---: |",
    ]
    for story in sorted(raw_by_story):
        normalization_lines.append(f"| {story} | {raw_by_story[story]} |")
    normalization_lines.extend(
        [
            "",
            "## Warning Counts",
            "",
        ]
    )
    for warning_type in ["overrepresented_query", "underrepresented_query", "cross_storyline_duplicate"]:
        normalization_lines.append(f"- {warning_type}: {warning_counts[warning_type]}")
    normalization_lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- No raw files were deleted or modified.",
            "- HARD_POOL remains a source attribute and is not converted into Gold negative labels.",
            "- Raw text is preserved in `text_raw`; normalized text is stored in `text_clean`.",
            "- User profile fields are not carried into the normalized dataset.",
        ]
    )

    dedup_lines = [
        "# Expansion Deduplication Report",
        "",
        "## Outputs",
        "",
        "- `deduplicated_expansion/dedup_mentions.jsonl`",
        "- `deduplicated_expansion/dedup_mentions.csv`",
        "- `deduplicated_expansion/tweet_duplicate_groups.csv`",
        "- `deduplicated_expansion/exact_text_duplicate_groups.csv`",
        "- `deduplicated_expansion/cross_storyline_hits.csv`",
        "",
        "## Summary",
        "",
        f"- Normalized input records: {len(raw_records)}",
        f"- Deduplicated Tweet-ID records: {len(dedup)}",
        f"- Tweet-ID duplicate groups: {tweet_duplicate_groups}",
        f"- Tweet-ID duplicate extra records merged from dedup view: {len(raw_records) - len(dedup)}",
        f"- Exact-text duplicate groups retained as separate Tweet records: {exact_text_groups}",
        f"- Cross-query dedup records: {cross_query_rows}",
        f"- Cross-storyline dedup records: {cross_storyline_rows_n}",
        f"- HARD_POOL records after Tweet-ID dedup by source attribute: {hard_pool_dedup}",
        "",
        "## Storyline Counts",
        "",
        "| Storyline | Raw N | Dedup N |",
        "| --- | ---: | ---: |",
    ]
    for story in sorted(set(raw_by_story) | set(dedup_by_story)):
        dedup_lines.append(f"| {story} | {raw_by_story[story]} | {dedup_by_story[story]} |")
    dedup_lines.extend(
        [
            "",
            "## Deduplication Boundary",
            "",
            "- Same `tweet_id` records are merged into one deduplicated record while preserving `source_query_ids`, `source_storyline_ids`, and `source_paths`.",
            "- Exact-text duplicates with different Tweet IDs are marked but retained.",
            "- Cross-storyline hits are marked for later scope-gate and sampling review; they are not converted into Gold labels.",
            "- CrowdStrike airline overrepresentation is preserved here and should be handled during sampling.",
            "- EU AI Act underrepresentation is preserved here and should be reviewed after Event Card coverage audit.",
        ]
    )
    (REPORT_DIR / "normalization_report.md").write_text("\n".join(normalization_lines), encoding="utf-8")
    (REPORT_DIR / "deduplication_report.md").write_text("\n".join(dedup_lines), encoding="utf-8")


def main() -> None:
    for directory in [NORMALIZED_DIR, DEDUP_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in RAW_ROOT.rglob("*.txt") if p.name.lower() != "query.txt")
    raw_records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for path in files:
        record, error = parse_record(path)
        raw_records.append(record)
        if error:
            errors.append(error)

    exact_groups = assign_exact_text_groups(raw_records)
    dedup_records, tweet_groups = merge_tweet_id_groups(raw_records)
    # Propagate exact text groups to dedup view after choosing the retained Tweet-ID rows.
    assign_exact_text_groups(dedup_records)

    media_manifest = build_media_manifest(raw_records)
    tweet_group_table = tweet_duplicate_group_rows(tweet_groups)
    exact_group_table = exact_text_group_rows(exact_groups)
    cross_rows = cross_storyline_rows(dedup_records)
    warnings = warning_rows(raw_records, dedup_records)

    write_jsonl(raw_records, NORMALIZED_DIR / "all_mentions.jsonl")
    write_csv(raw_records, NORMALIZED_DIR / "all_mentions.csv")
    write_csv(media_manifest, NORMALIZED_DIR / "media_manifest.csv", fields=sorted({k for r in media_manifest for k in r.keys()}) if media_manifest else ["tweet_id"])
    write_jsonl(errors, NORMALIZED_DIR / "normalization_errors.jsonl")

    write_jsonl(dedup_records, DEDUP_DIR / "dedup_mentions.jsonl")
    write_csv(dedup_records, DEDUP_DIR / "dedup_mentions.csv")
    write_csv(tweet_group_table, DEDUP_DIR / "tweet_duplicate_groups.csv", fields=list(tweet_group_table[0].keys()) if tweet_group_table else ["duplicate_group_id"])
    write_csv(exact_group_table, DEDUP_DIR / "exact_text_duplicate_groups.csv", fields=list(exact_group_table[0].keys()) if exact_group_table else ["exact_text_duplicate_group_id"])
    write_csv(cross_rows, DEDUP_DIR / "cross_storyline_hits.csv", fields=list(cross_rows[0].keys()) if cross_rows else ["tweet_id"])

    write_csv(summarize_by_key(dedup_records, "primary_storyline_id"), REPORT_DIR / "storyline_post_dedup_summary.csv", fields=["primary_storyline_id", "records", "unique_tweet_ids", "hard_pool_records", "cross_query_records", "cross_storyline_records", "exact_text_duplicate_records", "media_present_records"])
    write_csv(summarize_by_key(dedup_records, "primary_query_id"), REPORT_DIR / "query_post_dedup_summary.csv", fields=["primary_query_id", "records", "unique_tweet_ids", "hard_pool_records", "cross_query_records", "cross_storyline_records", "exact_text_duplicate_records", "media_present_records"])
    write_csv(warnings, REPORT_DIR / "coverage_warning_report.csv", fields=["warning_type", "id", "count", "note"])
    write_report(raw_records, dedup_records, errors, warnings)

    print(json.dumps({
        "raw_text_records": len(raw_records),
        "normalized_records": len(raw_records),
        "dedup_unique_tweet_records": len(dedup_records),
        "parse_warning_records": len(errors),
        "tweet_duplicate_groups": len(tweet_groups),
        "exact_text_duplicate_groups": len(exact_groups),
        "cross_rows": len(cross_rows),
        "warnings": Counter(r["warning_type"] for r in warnings),
    }, ensure_ascii=False, default=dict, indent=2))


if __name__ == "__main__":
    main()
