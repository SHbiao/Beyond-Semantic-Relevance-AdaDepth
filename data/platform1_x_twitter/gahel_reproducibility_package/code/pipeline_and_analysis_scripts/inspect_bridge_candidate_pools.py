import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(r"E:\blue_bird\download_data\理论测试集")
BASE = ROOT / "annotation" / "event_cards_expansion_draft"
CANONICAL = ROOT / "deduplicated_expansion" / "dedup_mentions_placement_corrected.jsonl"
OUT = BASE / "19_bridge_calibration_30_v1_1"


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_seen() -> tuple[set[str], set[str]]:
    seen_ids, seen_hashes = set(), set()
    text_cols = ["text", "post_text", "tweet_text", "text_raw", "text_clean", "text_normalized", "mention_text"]
    for path in (ROOT / "annotation").rglob("*"):
        if not path.is_file() or OUT in path.parents or path.suffix.lower() not in {".csv", ".jsonl"}:
            continue
        try:
            if path.suffix.lower() == ".csv":
                for row in read_csv(path):
                    if row.get("tweet_id"):
                        seen_ids.add(str(row["tweet_id"]))
                    for col in text_cols:
                        if row.get(col):
                            seen_hashes.add(text_hash(row[col]))
            else:
                for row in load_jsonl(path):
                    if row.get("tweet_id"):
                        seen_ids.add(str(row["tweet_id"]))
                    for col in text_cols:
                        if row.get(col):
                            seen_hashes.add(text_hash(str(row[col])))
        except Exception:
            pass
    return seen_ids, seen_hashes


def match(text: str, *terms: str) -> bool:
    low = text.lower()
    return all(any(t.lower() in low for t in group.split("|")) for group in terms)


def main() -> None:
    seen_ids, seen_hashes = collect_seen()
    rows = []
    for row in load_jsonl(CANONICAL):
        text = row.get("text_clean") or row.get("text_raw") or ""
        if str(row.get("tweet_id")) in seen_ids or text_hash(text) in seen_hashes:
            continue
        rows.append(row)
    pools = {
        "sports_atomic": lambda r,t: r.get("canonical_storyline_id") in {"SL22_QATAR","SL26_USA"} and match(t, "goal|penalty|save|scored|scores|montiel|mbappe|messi|di maria|hat-trick|hattrick"),
        "sports_episode": lambda r,t: r.get("canonical_storyline_id") in {"SL22_QATAR","SL26_USA"} and match(t, "final|semifinal|semi-final|quarter|match|beat|won|hat-trick|hattrick|argentina"),
        "euai_stage": lambda r,t: r.get("canonical_storyline_id") == "SL24_EU_AI_ACT" and match(t, "ai act|trilogue|parliament|council|commission|entry into force|political agreement|adopted|approved"),
        "euai_story": lambda r,t: (r.get("canonical_storyline_id") == "SL24_EU_AI_ACT" or "QH-05" in str(r.get("canonical_query_id"))) and match(t, "ai regulation|ai act|ai law|ai rules"),
        "crowd_atomic_episode": lambda r,t: r.get("canonical_storyline_id") == "SL24_CROWDSTRIKE_OUTAGE" and match(t, "crowdstrike|outage|falcon|content update|blue screen|bsod|airline|flight|workaround|channel file|recovery"),
        "vision_atomic_episode": lambda r,t: r.get("canonical_storyline_id") == "SL23_VISION_PRO_ROLLOUT" and match(t, "vision pro|visionos|preorder|pre-order|launch|price|developer|sdk|app store"),
        "starship_atomic_episode": lambda r,t: r.get("canonical_storyline_id") == "SL23_STARSHIP_FLIGHT_TESTS" and match(t, "starship|ift|flight test|booster|ship|hot staging|payload|propellant|reentry|lost"),
        "hard_none": lambda r,t: r.get("canonical_storyline_id") == "HARD_POOL" and match(t, "quest|azure|microsoft outage|ai regulation|us executive order|uk ai safety|china ai|hololens|meta quest"),
        "multi": lambda r,t: match(t, " and |both|twice|two|multiple|2022|2026|ift1|ift2|ift3|political agreement|parliament|council"),
    }
    for name, fn in pools.items():
        print(f"\n=== {name} ===")
        n = 0
        for row in rows:
            text = row.get("text_clean") or row.get("text_raw") or ""
            if fn(row, text):
                print(row.get("tweet_id"), row.get("canonical_storyline_id"), row.get("canonical_query_id"), text.replace("\n", " ")[:260])
                n += 1
                if n >= 25:
                    break


if __name__ == "__main__":
    main()
