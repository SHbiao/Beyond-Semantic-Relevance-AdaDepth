"""Collect and deduplicate homogeneous-genre Hacker News story submissions (tags=story ONLY)
for 3 new Storylines + Hard-Negative Pool via official HN Algolia API.
Strictly non-Gold cleaning & URL/title deduplication.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

OUT_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUERY_PLAN = [
    # 1. DeepSeek-R1 Release & Market Shock (Jan 18 - Mar 31, 2025)
    ("SL25_DEEPSEEK_R1", "QS_DS_01", "DeepSeek", 1737158400, 1743465600, 10),
    ("SL25_DEEPSEEK_R1", "QS_DS_02", "DeepSeek Nvidia", 1737676800, 1740787200, 4),
    ("SL25_DEEPSEEK_R1", "QS_DS_03", "DeepSeek OpenAI", 1737676800, 1743465600, 4),
    ("SL25_DEEPSEEK_R1", "QS_DS_04", "Nvidia stock AI", 1737849600, 1738454400, 4),

    # 2. US TikTok Ban, Shutdown & Restoration (Jan 1 - Apr 15, 2025)
    ("SL25_TIKTOK_US_BAN", "QS_TT_01", "TikTok", 1735689600, 1744761600, 8),
    ("SL25_TIKTOK_US_BAN", "QS_TT_02", "TikTok Supreme Court", 1735689600, 1740787200, 4),
    ("SL25_TIKTOK_US_BAN", "QS_TT_03", "TikTok Trump", 1737072000, 1744761600, 4),

    # 3. Boeing Starliner CFT & Crew-9 Return (Jun 1, 2024 - Apr 15, 2025)
    ("SL24_STARLINER_CFT", "QS_ST_01", "Starliner", 1717200000, 1744761600, 10),
    ("SL24_STARLINER_CFT", "QS_ST_02", "Sunita Williams", 1717200000, 1744761600, 4),
    ("SL24_STARLINER_CFT", "QS_ST_03", "Crew-9 Dragon", 1722470400, 1744761600, 4),

    # 4. Hard-Negative Pool (same entities outside registered windows/topics)
    ("HARD_POOL", "QS_HP_01", "DeepSeek", 1704067200, 1733011200, 4),         # 2024 pre-R1
    ("HARD_POOL", "QS_HP_02", "Nvidia", 1704067200, 1735603200, 5),           # 2024 general Nvidia
    ("HARD_POOL", "QS_HP_03", "TikTok", 1704067200, 1711929600, 5),           # Jan-Mar 2024 pre-PAFACA
    ("HARD_POOL", "QS_HP_04", "Boeing 737", 1704067200, 1735603200, 5),       # 2024 Boeing non-Starliner
    ("HARD_POOL", "QS_HP_05", "SpaceX Dragon", 1704067200, 1717113600, 4),    # Jan-May 2024 pre-Starliner
]


def fetch_page(query: str, t0: int, t1: int, page: int) -> dict[str, Any]:
    url = (
        "https://hn.algolia.com/api/v1/search?query=" + urllib.parse.quote(query)
        + f"&tags=story&numericFilters=created_at_i>{t0},created_at_i<{t1}"
        + f"&hitsPerPage=100&page={page}"
    )
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AcademicEventBenchCollector/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise last_err


def clean_title(raw_title: str) -> str:
    s = html.unescape(raw_title or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_url(u: str) -> str:
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = u.split("?")[0].rstrip("/")
    return u


def token_set(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main() -> None:
    raw_by_id: dict[str, dict[str, Any]] = {}
    qstats = []
    for sl, qid, q, t0, t1, max_pages in QUERY_PLAN:
        fetched = 0
        nb_hits = 0
        for page in range(max_pages):
            try:
                d = fetch_page(q, t0, t1, page)
            except Exception as e:
                print(f"[warn] {qid} p{page}: {e}")
                break
            nb_hits = d.get("nbHits", 0)
            hits = d.get("hits", [])
            if not hits:
                break
            fetched += len(hits)
            for h in hits:
                oid = str(h.get("objectID", "")).strip()
                if not oid:
                    continue
                if oid not in raw_by_id:
                    raw_by_id[oid] = {
                        "object_id": oid,
                        "created_at": str(h.get("created_at", "")),
                        "created_at_i": int(h.get("created_at_i", 0) or 0),
                        "title_raw": str(h.get("title", "") or ""),
                        "url": str(h.get("url", "") or ""),
                        "points": int(h.get("points", 0) or 0),
                        "num_comments": int(h.get("num_comments", 0) or 0),
                        "source_storyline_ids": [sl],
                        "source_query_ids": [qid],
                    }
                else:
                    if sl not in raw_by_id[oid]["source_storyline_ids"]:
                        raw_by_id[oid]["source_storyline_ids"].append(sl)
                    if qid not in raw_by_id[oid]["source_query_ids"]:
                        raw_by_id[oid]["source_query_ids"].append(qid)
            if page + 1 >= int(d.get("nbPages", 1)):
                break
            time.sleep(0.12)
        qstats.append({"storyline_id": sl, "query_id": qid, "query": q, "nb_hits": nb_hits, "fetched": fetched})
        print(f"Fetched {qid:8s} ({sl:18s}): nbHits={nb_hits:5d}, fetched={fetched:3d}")

    # Sort by points desc then earliest timestamp so when deduplicating duplicate URLs/headlines we keep the canonical submission
    items = sorted(raw_by_id.values(), key=lambda r: (-r["points"], r["created_at_i"], r["object_id"]))

    drops = {"len_out_of_range": 0, "non_english": 0, "dup_url": 0, "dup_title": 0, "near_dup_title": 0}
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    by_pool_tokens: dict[str, list[set[str]]] = {}
    rows = []

    for r in items:
        title = clean_title(r["title_raw"])
        if not (25 <= len(title) <= 180):
            drops["len_out_of_range"] += 1
            continue
        # Basic ASCII/English ratio check
        ascii_ratio = sum(1 for c in title if ord(c) < 128) / max(len(title), 1)
        if ascii_ratio < 0.85:
            drops["non_english"] += 1
            continue

        nu = norm_url(r["url"])
        if nu and nu in seen_urls:
            drops["dup_url"] += 1
            continue

        norm_t = re.sub(r"[^a-z0-9 ]+", "", title.lower()).strip()
        if norm_t in seen_titles:
            drops["dup_title"] += 1
            continue

        sls = r["source_storyline_ids"]
        non_hp = [s for s in sls if s != "HARD_POOL"]
        primary_sl = non_hp[0] if non_hp else "HARD_POOL"

        ts = token_set(title)
        is_nd = False
        for prev in by_pool_tokens.get(primary_sl, []):
            inter = len(ts & prev)
            if inter > 0 and (inter / len(ts | prev)) >= 0.75:
                is_nd = True
                break
        if is_nd:
            drops["near_dup_title"] += 1
            continue

        if nu:
            seen_urls.add(nu)
        seen_titles.add(norm_t)
        by_pool_tokens.setdefault(primary_sl, []).append(ts)

        rows.append({
            "object_id": r["object_id"],
            "created_at": r["created_at"],
            "created_at_i": r["created_at_i"],
            "primary_pool": primary_sl,
            "is_hard_pool_source": primary_sl == "HARD_POOL",
            "cross_storyline_hit": len(non_hp) > 1,
            "source_query_ids": "|".join(r["source_query_ids"]),
            "points": r["points"],
            "num_comments": r["num_comments"],
            "char_len": len(title),
            "word_len": len(title.split()),
            "text_clean": title,
            "text_sha256": hashlib.sha256(title.encode("utf-8")).hexdigest(),
            "url_audit_only": r["url"],
        })

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "hn_stories_cleaned_pool.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    manifest = {
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "genre": "homogeneous_hn_story_submissions_only",
        "raw_unique_object_ids": len(raw_by_id),
        "cleaned_total": len(df),
        "drops": drops,
        "query_stats": qstats,
        "out_csv_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "hn_stories_collection_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nRaw unique story objectIDs: {len(raw_by_id)} -> Cleaned unique stories: {len(df)}")
    print("Drops:", json.dumps(drops))
    print("\n=== CLEANED STORIES BY PRIMARY POOL ===")
    for p, grp in df.groupby("primary_pool"):
        print(f"  {p:20s}: total={len(grp):4d} | median_chars={int(grp['char_len'].median()):2d} | median_words={int(grp['word_len'].median()):2d} | points>=3: {int((grp['points']>=3).sum()):4d}")


if __name__ == "__main__":
    main()
