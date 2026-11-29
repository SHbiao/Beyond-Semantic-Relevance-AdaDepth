"""Build locked 480-item homogeneous HN Stories queue and model-blind Annotator A/B Excel packages."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

SRC_CARDS = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_blind\event_cards_v1_frozen")
SRC_GUIDE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_blind\annotation_packages_v2.1\shared\标注员快速指南_v2.1.md")

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = BASE_DIR / "event_cards_v1_frozen"
PRIVATE_DIR = BASE_DIR / "private_master"
PKG_DIR = BASE_DIR / "annotation_packages_v2.2_stories"
ANN_A_DIR = PKG_DIR / "annotator_A"
ANN_B_DIR = PKG_DIR / "annotator_B"
SHARED_DIR = PKG_DIR / "shared"

for d in [CARDS_DIR, PRIVATE_DIR, ANN_A_DIR, ANN_B_DIR, SHARED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 20261128


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stratified_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    df = df.copy()
    df["_len_bin"] = pd.qcut(df["char_len"].rank(method="first"), q=3, labels=["short", "med", "long"])
    base_k = n // 3
    rem = n - 3 * base_k
    parts = []
    for idx, b in enumerate(["short", "med", "long"]):
        sub = df[df["_len_bin"] == b]
        take = min(base_k + (1 if idx < rem else 0), len(sub))
        chosen = rng.choice(sub.index.to_numpy(), size=take, replace=False)
        parts.append(df.loc[chosen])
    out = pd.concat(parts, ignore_index=False)
    if len(out) < n:
        leftover = df.drop(index=out.index)
        extra = rng.choice(leftover.index.to_numpy(), size=n - len(out), replace=False)
        out = pd.concat([out, leftover.loc[extra]], ignore_index=False)
    return out.drop(columns=["_len_bin"])


def write_annotation_xlsx(
    df: pd.DataFrame,
    xlsx_path: Path,
    storyline_ids: list[str],
    episode_ids: list[str],
    atomic_ids: list[str],
    annotator_tag: str,
) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Annotation_Sheet"

    cols = list(df.columns)
    ws.append(cols)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    input_fill = PatternFill("solid", fgColor="2E75B6")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    readonly_cols = {"candidate_id", "created_at", "text_clean"}

    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx)
        cell.font = header_font
        cell.fill = header_fill if col_name in readonly_cols else input_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    body_font = Font(name="Calibri", size=10.5)
    for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, col_name in enumerate(cols, start=1):
            val = annotator_tag if col_name == "annotator_id" else row[col_name]
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            cell.alignment = Alignment(
                horizontal="left" if col_name in {"text_clean", "incremental_evidence_span", "notes"} else "center",
                vertical="top",
                wrap_text=True,
            )
        ws.row_dimensions[r_idx].height = 34

    widths = {
        "candidate_id": 13,
        "created_at": 21,
        "text_clean": 62,
        "eligibility": 12,
        "exclusion_reason": 20,
        "assignment_level": 17,
        "storyline_id": 22,
        "episode_id": 34,
        "atomic_event_id": 34,
        "supports_incremental_assertion": 16,
        "incremental_evidence_span": 42,
        "parent_framing_cue": 22,
        "annotator_confidence": 14,
        "annotator_id": 13,
        "notes": 26,
    }
    for c_idx, col_name in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = widths.get(col_name, 16)

    ws_ref = wb.create_sheet(title="Dropdown_Lists")
    ws_ref.sheet_state = "hidden"
    lists = {
        "A": ["include", "exclude"],
        "B": ["atomic_exact", "episode_only", "storyline_only", "none"],
        "C": storyline_ids + ["NONE"],
        "D": episode_ids + ["N/A", "NONE"],
        "E": atomic_ids + ["N/A", "NONE"],
        "F": ["yes", "no", "N/A"],
        "G": ["broad_reaction", "multi_impact_summary", "background_mention", "speculation_or_opinion", "sibling_ambiguous", "N/A"],
        "H": ["high", "medium", "low"],
    }
    for col_let, items in lists.items():
        for i, v in enumerate(items, start=1):
            ws_ref[f"{col_let}{i}"] = v

    n_rows = len(df) + 1
    dv_map = {
        "eligibility": ("A", len(lists["A"])),
        "assignment_level": ("B", len(lists["B"])),
        "storyline_id": ("C", len(lists["C"])),
        "episode_id": ("D", len(lists["D"])),
        "atomic_event_id": ("E", len(lists["E"])),
        "supports_incremental_assertion": ("F", len(lists["F"])),
        "parent_framing_cue": ("G", len(lists["G"])),
        "annotator_confidence": ("H", len(lists["H"])),
    }
    for col_name, (ref_col, cnt) in dv_map.items():
        if col_name in cols:
            col_let = get_column_letter(cols.index(col_name) + 1)
            dv = DataValidation(type="list", formula1=f"=Dropdown_Lists!${ref_col}$1:${ref_col}${cnt}", allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col_let}2:{col_let}{n_rows}")

    ws.freeze_panes = "D2"
    wb.save(xlsx_path)


def main() -> None:
    # Copy frozen Event Cards & shared reference workbook/guide
    for f in SRC_CARDS.glob("*.csv"):
        shutil.copy2(f, CARDS_DIR / f.name)
    shutil.copy2(SRC_CARDS / "card_incremental_assertion_hn_v1.0_frozen.csv",
                 SHARED_DIR / "Event_Cards_and_Incremental_Assertions_v1.0.csv")
    shutil.copy2(
        Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_blind\annotation_packages_v2.1\shared\Event_Cards_and_Incremental_Assertions_v1.0.xlsx"),
        SHARED_DIR / "Event_Cards_and_Incremental_Assertions_v1.0.xlsx",
    )
    shutil.copy2(SRC_GUIDE, SHARED_DIR / "标注员快速指南_v2.1.md")

    sl_df = pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)
    ep_df = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False)
    at_df = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False)

    pool = pd.read_csv(BASE_DIR / "hn_stories_cleaned_pool.csv", keep_default_na=False)
    rng = np.random.default_rng(SEED)

    # Checkpoint 1 (1..320)
    cp1_quotas = {
        "SL25_DEEPSEEK_R1": 85,
        "SL25_TIKTOK_US_BAN": 85,
        "SL24_STARLINER_CFT": 85,
        "HARD_POOL": 65,
    }
    cp1_parts = []
    used_ids: set[str] = set()
    for p_name, q in cp1_quotas.items():
        sub = pool[pool["primary_pool"] == p_name]
        assert len(sub) >= q, f"Not enough stories for {p_name}: {len(sub)} < {q}"
        chosen = stratified_sample(sub, q, rng)
        cp1_parts.append(chosen)
        used_ids.update(chosen["object_id"].tolist())

    cp1_df = pd.concat(cp1_parts, ignore_index=True)
    cp1_df = cp1_df.iloc[rng.permutation(len(cp1_df))].reset_index(drop=True)
    cp1_df["queue_segment"] = "checkpoint1_1_320"

    # Pre-fixed Dual-160 subset
    dual_quotas = {"SL25_DEEPSEEK_R1": 42, "SL25_TIKTOK_US_BAN": 42, "SL24_STARLINER_CFT": 42, "HARD_POOL": 34}
    dual_ids: set[str] = set()
    for p_name, q in dual_quotas.items():
        chosen = stratified_sample(cp1_df[cp1_df["primary_pool"] == p_name], q, rng)
        dual_ids.update(chosen["object_id"].tolist())
    cp1_df["is_dual_160"] = cp1_df["object_id"].isin(dual_ids)

    # Reserve (321..480)
    res_parts = []
    for p_name in ["SL25_DEEPSEEK_R1", "SL25_TIKTOK_US_BAN", "SL24_STARLINER_CFT", "HARD_POOL"]:
        rem = pool[(pool["primary_pool"] == p_name) & (~pool["object_id"].isin(used_ids))]
        chosen = stratified_sample(rem, 40, rng)
        res_parts.append(chosen)
        used_ids.update(chosen["object_id"].tolist())

    res_df = pd.concat(res_parts, ignore_index=True)
    res_df = res_df.iloc[rng.permutation(len(res_df))].reset_index(drop=True)
    res_df["queue_segment"] = "reserve_321_480"
    res_df["is_dual_160"] = False

    master_df = pd.concat([cp1_df, res_df], ignore_index=True)
    master_df.insert(0, "candidate_id", [f"HNS_{i + 1:04d}" for i in range(len(master_df))])
    master_df.insert(1, "review_order", list(range(1, len(master_df) + 1)))
    master_df.to_csv(PRIVATE_DIR / "hns_locked_queue_480_master.csv", index=False, encoding="utf-8-sig")

    def make_blind(src: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "candidate_id": src["candidate_id"],
            "created_at": src["created_at"],
            "text_clean": src["text_clean"],
            "eligibility": "include",
            "exclusion_reason": "",
            "assignment_level": "",
            "storyline_id": "",
            "episode_id": "",
            "atomic_event_id": "",
            "supports_incremental_assertion": "",
            "incremental_evidence_span": "",
            "parent_framing_cue": "",
            "annotator_confidence": "",
            "annotator_id": "",
            "notes": "",
        })

    sl_ids, ep_ids, at_ids = sl_df["storyline_id"].tolist(), ep_df["episode_id"].tolist(), at_df["atomic_event_id"].tolist()

    a_cp1 = make_blind(master_df.iloc[:320])
    a_res = make_blind(master_df.iloc[320:])
    a_cp1.to_csv(ANN_A_DIR / "annotator_A_stories_cp1_320.csv", index=False, encoding="utf-8-sig")
    a_res.to_csv(ANN_A_DIR / "annotator_A_stories_reserve_321_480.csv", index=False, encoding="utf-8-sig")
    write_annotation_xlsx(a_cp1, ANN_A_DIR / "annotator_A_stories_cp1_320.xlsx", sl_ids, ep_ids, at_ids, "ANN_A")
    write_annotation_xlsx(a_res, ANN_A_DIR / "annotator_A_stories_reserve_321_480.xlsx", sl_ids, ep_ids, at_ids, "ANN_A")

    b_src = master_df[master_df["is_dual_160"]].copy()
    b_src = b_src.iloc[rng.permutation(len(b_src))].reset_index(drop=True)
    b_dual = make_blind(b_src)
    b_dual.to_csv(ANN_B_DIR / "annotator_B_stories_dual_160.csv", index=False, encoding="utf-8-sig")
    write_annotation_xlsx(b_dual, ANN_B_DIR / "annotator_B_stories_dual_160.xlsx", sl_ids, ep_ids, at_ids, "ANN_B")

    # Sanitized JSONL for Pre-Gold Remote Candidate Generator + Dual-Model Scorer Freeze
    with (PRIVATE_DIR / "hns_queue_480_sanitized.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for _, r in master_df.iterrows():
            f.write(json.dumps({
                "uid": r["candidate_id"],
                "ts": r["created_at"],
                "has_media": False,
                "text": r["text_clean"],
            }, ensure_ascii=False) + "\n")

    # Zero-leakage check
    for p in [ANN_A_DIR / "annotator_A_stories_cp1_320.csv", ANN_B_DIR / "annotator_B_stories_dual_160.csv"]:
        cols_in = list(pd.read_csv(p, nrows=1).columns)
        for bad in ["primary_pool", "source_query_ids", "is_hard_pool_source", "url_audit_only", "points", "object_id"]:
            assert bad not in cols_in, f"LEAKED {bad} in {p}!"

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "genre": "homogeneous_hn_story_submissions_only",
        "seed": SEED,
        "total_queue": len(master_df),
        "checkpoint1_counts": master_df.iloc[:320]["primary_pool"].value_counts().to_dict(),
        "dual160_counts": master_df[master_df["is_dual_160"]]["primary_pool"].value_counts().to_dict(),
        "reserve_counts": master_df.iloc[320:]["primary_pool"].value_counts().to_dict(),
        "file_sha256": {
            str(p.relative_to(BASE_DIR)).replace("\\", "/"): sha256_file(p)
            for p in sorted(BASE_DIR.rglob("*"))
            if p.is_file() and p.suffix in {".csv", ".xlsx", ".jsonl"} and "manifest" not in p.name
        },
    }
    (PRIVATE_DIR / "LOCKED_STORIES_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUCCESS! Homogeneous HN Stories 480-item queue & Annotator A/B packages built.")
    print("Checkpoint 1 (1..320):", manifest["checkpoint1_counts"])
    print("Dual-160:             ", manifest["dual160_counts"])
    print("Reserve (321..480):   ", manifest["reserve_counts"])
    print("\n10 sample titles from HNS_0001..HNS_0010 (non-Gold check):")
    for _, r in master_df.head(10).iterrows():
        print(f"  {r['candidate_id']} [{r['created_at'][:10]}]: {r['text_clean']}")


if __name__ == "__main__":
    main()
