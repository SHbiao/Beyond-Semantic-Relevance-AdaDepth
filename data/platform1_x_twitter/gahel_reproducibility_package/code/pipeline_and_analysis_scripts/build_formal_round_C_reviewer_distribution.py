from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft")
ROUND_C = ROOT / "07_formal_round_C_package"
V3 = ROOT / "06_event_card_v3_draft"
DIST = ROUND_C / "reviewer_distribution"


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


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_event_card_views(shared_dir: Path) -> list[Path]:
    storylines = read_csv(V3 / "storylines_v3_draft.csv")
    episodes = read_csv(V3 / "episodes_v3_draft.csv")
    atomics = read_csv(V3 / "atomic_events_v3_draft.csv")

    story_fields = ["storyline_id", "storyline_name", "description", "density_type"]
    episode_fields = ["episode_id", "storyline_id", "episode_title", "canonical_event_date", "boundary_note"]
    atomic_fields = [
        "atomic_event_id",
        "episode_id",
        "storyline_id",
        "event_type",
        "canonical_event_date",
        "canonical_summary",
        "v3_status",
        "diagnostic_only",
        "stable_boundary_metric",
    ]

    story_rows = [{k: row.get(k, "") for k in story_fields} for row in storylines]
    episode_rows = [{k: row.get(k, "") for k in episode_fields} for row in episodes]
    atomic_rows = []
    for row in atomics:
        if row.get("retained_as_target", "").lower() != "true":
            continue
        out = {k: row.get(k, "") for k in atomic_fields}
        out["diagnostic_only"] = "true" if row.get("v3_status") == "sparse_but_usable" else "false"
        out["stable_boundary_metric"] = row.get("stable_metric_eligible", "")
        atomic_rows.append(out)

    paths = [
        shared_dir / "storylines_round_C_view.csv",
        shared_dir / "episodes_round_C_view.csv",
        shared_dir / "atomic_events_round_C_view.csv",
    ]
    write_csv(paths[0], story_rows, story_fields)
    write_csv(paths[1], episode_rows, episode_fields)
    write_csv(paths[2], atomic_rows, atomic_fields)
    return paths


def prompt_text(reviewer: str) -> str:
    completed = f"formal_round_C_reviewer_{reviewer}_completed.csv"
    return f"""# Formal Round C Reviewer {reviewer} Prompt

这是层级事件链接数据集的Formal Round C边界审查任务，共100条。每条记录提供一段社交媒体文本和两个候选事件A、B，请根据帖子主要表达的事件判断其与两个候选之间的关系。

请完全独立完成，不与其他审查员讨论具体样本，也不要猜测样本构造意图。

`reviewer_label`只能选择以下一个：

- `supports_candidate_A`：帖子主要支持候选A；
- `supports_candidate_B`：帖子主要支持候选B；
- `supports_both`：帖子明确同时支持A和B；
- `supports_shared_parent_only`：帖子只支持两个候选的共同父级，不能具体落到A或B；
- `supports_neither`：帖子可以理解，但不支持A或B；
- `insufficient_context`：文本信息不足，无法稳定判断。

判断“主要支持”时采用以下标准：删除该候选所对应的事实后，帖子的主要命题是否会发生实质变化。

只填写文件中预留的人工字段：

- `reviewer_label`
- `review_confidence`
- `evidence_span`
- `systematic_boundary_error`
- `review_notes`

`review_confidence`只能填写`high`、`medium`或`low`。

`evidence_span`填写支撑判断的最短原文片段。若没有明确片段，可以留空。

`systematic_boundary_error`只能填写`true`或`false`。只有认为候选A/B本身的定义存在持续性结构问题时才填`true`；单条帖子困难不属于系统性错误。

不得修改Row ID、候选A/B、帖子文本、样本顺序、字段名称或任何非人工填写字段。

不得使用搜索引擎、社交平台、外部网页、图片/视频内容、父帖上下文、ChatGPT/DeepSeek等AI工具，或脚本自动匹配答案。

完成后将文件保存为：

```text
{completed}
```
"""


def package_for_reviewer(reviewer: str) -> tuple[Path, list[Path]]:
    package_name = f"Formal_Round_C_Reviewer_{reviewer}"
    package_dir = DIST / package_name
    shared_dir = package_dir / "shared"
    reviewer_dir = package_dir / f"reviewer_{reviewer}"
    package_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)
    reviewer_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for src_name in ["formal_round_C_protocol_v1.0.md", "formal_round_C_guideline_examples.csv"]:
        dst = shared_dir / src_name
        copy_file(ROUND_C / "shared" / src_name, dst)
        copied.append(dst)

    copied.extend(write_event_card_views(shared_dir))

    reviewer_csv = reviewer_dir / f"formal_round_C_reviewer_{reviewer}.csv"
    copy_file(ROUND_C / f"reviewer_{reviewer}" / f"formal_round_C_reviewer_{reviewer}.csv", reviewer_csv)
    copied.append(reviewer_csv)

    prompt_path = reviewer_dir / f"reviewer_{reviewer}_prompt.md"
    prompt_path.write_text(prompt_text(reviewer), encoding="utf-8")
    copied.append(prompt_path)

    readme = package_dir / "README.md"
    readme.write_text(
        f"""# Formal Round C Reviewer {reviewer}

Use only this folder's `shared/` directory and `reviewer_{reviewer}/formal_round_C_reviewer_{reviewer}.csv`.

Do not use external search, AI tools, image/video content, links, parent threads, or another reviewer's files.

Fill only the manual review columns and save the completed file as:

```text
formal_round_C_reviewer_{reviewer}_completed.csv
```
""",
        encoding="utf-8",
    )
    copied.append(readme)

    zip_path = DIST / f"{package_name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in package_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(package_dir.parent))
    return zip_path, copied + [zip_path]


def main() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True, exist_ok=True)

    zip_a, paths_a = package_for_reviewer("A")
    zip_b, paths_b = package_for_reviewer("B")
    all_paths = sorted(set(paths_a + paths_b), key=lambda p: str(p))

    forbidden = ["hidden_key", "manifest", "reviewer_B/formal_round_C_reviewer_B.csv", "reviewer_A/formal_round_C_reviewer_A.csv"]
    zip_checks = {}
    for reviewer, zip_path in [("A", zip_a), ("B", zip_b)]:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
        other = "B" if reviewer == "A" else "A"
        zip_checks[reviewer] = {
            "entries": names,
            "contains_hidden_key": any("hidden_key" in n for n in names),
            "contains_manifest": any("manifest" in n for n in names),
            "contains_other_reviewer_csv": any(f"reviewer_{other}/formal_round_C_reviewer_{other}.csv" in n for n in names),
        }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_package": str(ROUND_C),
        "distribution_root": str(DIST),
        "status": "ready_to_send",
        "reviewer_A_zip": str(zip_a),
        "reviewer_B_zip": str(zip_b),
        "zip_checks": zip_checks,
        "output_hashes": {str(p.relative_to(DIST)): sha256_file(p) for p in all_paths if p.exists() and p.is_file()},
        "withheld_internal_files": [
            "private/formal_round_C_hidden_key.csv",
            "formal_round_C_manifest.json",
            "other reviewer CSV",
            "Round B review/adjudication outputs",
        ],
    }
    manifest_path = DIST / "reviewer_distribution_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": "complete",
        "distribution_root": str(DIST),
        "reviewer_A_zip": str(zip_a),
        "reviewer_B_zip": str(zip_b),
        "zip_A_entries": len(zip_checks["A"]["entries"]),
        "zip_B_entries": len(zip_checks["B"]["entries"]),
        "zip_checks": zip_checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
