"""Build strictly model-blind 30-item A/B Disagreement Adjudication Excel/CSV package."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

BASE_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories")
CARDS_DIR = BASE_DIR / "event_cards_v1_frozen"
PKG_DIR = BASE_DIR / "annotation_packages_v2.2_stories"
ADJ_DIR = BASE_DIR / "adjudication_v2.2"
ADJ_DIR.mkdir(parents=True, exist_ok=True)


def clean(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def classify_disagreement(r: pd.Series) -> str:
    la, lb = clean(r["assignment_level_a"]), clean(r["assignment_level_b"])
    if la != lb:
        pair = sorted([la, lb])
        return f"level:{pair[0]}__vs__{pair[1]}"
    if clean(r["storyline_id_a"]) != clean(r["storyline_id_b"]):
        return "path:diff_storyline"
    if clean(r["episode_id_a"]) != clean(r["episode_id_b"]):
        return "path:diff_episode"
    if clean(r["atomic_event_id_a"]) != clean(r["atomic_event_id_b"]):
        return "path:diff_atomic"
    return "other"


def main() -> None:
    a = pd.read_excel(PKG_DIR / "annotator_A/annotator_A_stories_cp1_320.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    b = pd.read_excel(PKG_DIR / "annotator_B/annotator_B_stories_dual_160_completed.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)

    sl_ids = pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)["storyline_id"].tolist()
    ep_ids = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False)["episode_id"].tolist()
    at_ids = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False)["atomic_event_id"].tolist()

    m = a.merge(b, on=["candidate_id", "created_at", "text_clean"], suffixes=("_a", "_b"))
    dis_mask = (
        (m["eligibility_a"].str.strip() != m["eligibility_b"].str.strip())
        | (m["assignment_level_a"].str.strip() != m["assignment_level_b"].str.strip())
        | (m["storyline_id_a"].str.strip() != m["storyline_id_b"].str.strip())
        | (m["episode_id_a"].str.strip() != m["episode_id_b"].str.strip())
        | (m["atomic_event_id_a"].str.strip() != m["atomic_event_id_b"].str.strip())
    )
    dis = m[dis_mask].copy().sort_values("candidate_id").reset_index(drop=True)
    dis["disagreement_type"] = dis.apply(classify_disagreement, axis=1)

    out_df = pd.DataFrame({
        "candidate_id": dis["candidate_id"],
        "created_at": dis["created_at"],
        "text_clean": dis["text_clean"],
        "disagreement_type": dis["disagreement_type"],
        # Annotator A summary
        "A_level": dis["assignment_level_a"],
        "A_path": dis.apply(lambda r: f"{clean(r['storyline_id_a'])} | {clean(r['episode_id_a'])} | {clean(r['atomic_event_id_a'])}", axis=1),
        "A_span_or_cue": dis.apply(lambda r: clean(r["incremental_evidence_span_a"]) if clean(r["assignment_level_a"]) == "atomic_exact" else clean(r["parent_framing_cue_a"]), axis=1),
        "A_notes": dis["notes_a"],
        # Annotator B summary
        "B_level": dis["assignment_level_b"],
        "B_path": dis.apply(lambda r: f"{clean(r['storyline_id_b'])} | {clean(r['episode_id_b'])} | {clean(r['atomic_event_id_b'])}", axis=1),
        "B_span_or_cue": dis.apply(lambda r: clean(r["incremental_evidence_span_b"]) if clean(r["assignment_level_b"]) == "atomic_exact" else clean(r["parent_framing_cue_b"]), axis=1),
        "B_notes": dis["notes_b"],
        # Adjudication inputs
        "final_eligibility": "include",
        "final_assignment_level": "",
        "final_storyline_id": "",
        "final_episode_id": "",
        "final_atomic_event_id": "",
        "final_supports_incremental_assertion": "",
        "final_incremental_evidence_span": "",
        "final_parent_framing_cue": "",
        "adjudication_source": "",
        "adjudication_rationale": "",
    })

    csv_path = ADJ_DIR / "adjudication_30_disagreements.csv"
    xlsx_path = ADJ_DIR / "adjudication_30_disagreements.xlsx"
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Build formatted Excel workbook with dropdowns
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Adjudication_Sheet"
    cols = list(out_df.columns)
    ws.append(cols)

    fill_ctx = PatternFill("solid", fgColor="1F4E78")
    fill_a = PatternFill("solid", fgColor="385723")
    fill_b = PatternFill("solid", fgColor="7F6000")
    fill_fin = PatternFill("solid", fgColor="833C0C")
    hfont = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    bfont = Font(name="Calibri", size=10.5)

    for ci, cname in enumerate(cols, start=1):
        c = ws.cell(row=1, column=ci)
        c.font = hfont
        if cname.startswith("A_"):
            c.fill = fill_a
        elif cname.startswith("B_"):
            c.fill = fill_b
        elif cname.startswith("final_") or cname.startswith("adjudication_"):
            c.fill = fill_fin
        else:
            c.fill = fill_ctx
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for ri, (_, r) in enumerate(out_df.iterrows(), start=2):
        for ci, cname in enumerate(cols, start=1):
            c = ws.cell(row=ri, column=ci, value=r[cname])
            c.font = bfont
            c.alignment = Alignment(
                horizontal="left" if any(k in cname for k in ["text", "path", "span", "notes", "rationale"]) else "center",
                vertical="top",
                wrap_text=True,
            )
        ws.row_dimensions[ri].height = 48

    widths = {
        "candidate_id": 12, "created_at": 20, "text_clean": 50, "disagreement_type": 26,
        "A_level": 14, "A_path": 36, "A_span_or_cue": 22, "A_notes": 24,
        "B_level": 14, "B_path": 36, "B_span_or_cue": 22, "B_notes": 24,
        "final_eligibility": 12, "final_assignment_level": 16, "final_storyline_id": 22,
        "final_episode_id": 34, "final_atomic_event_id": 34,
        "final_supports_incremental_assertion": 14, "final_incremental_evidence_span": 36,
        "final_parent_framing_cue": 22, "adjudication_source": 18, "adjudication_rationale": 30,
    }
    for ci, cname in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(ci)].width = widths.get(cname, 18)

    ws_ref = wb.create_sheet(title="Dropdown_Lists")
    ws_ref.sheet_state = "hidden"
    lists = {
        "A": ["include", "exclude"],
        "B": ["atomic_exact", "episode_only", "storyline_only", "none"],
        "C": sl_ids + ["NONE"],
        "D": ep_ids + ["N/A", "NONE"],
        "E": at_ids + ["N/A", "NONE"],
        "F": ["yes", "no", "N/A"],
        "G": ["broad_reaction", "multi_impact_summary", "background_mention", "speculation_or_opinion", "sibling_ambiguous", "N/A"],
        "H": ["follow_A", "follow_B", "independent_override"],
    }
    for col_let, items in lists.items():
        for i, v in enumerate(items, start=1):
            ws_ref[f"{col_let}{i}"] = v

    n_rows = len(out_df) + 1
    dv_map = {
        "final_eligibility": ("A", len(lists["A"])),
        "final_assignment_level": ("B", len(lists["B"])),
        "final_storyline_id": ("C", len(lists["C"])),
        "final_episode_id": ("D", len(lists["D"])),
        "final_atomic_event_id": ("E", len(lists["E"])),
        "final_supports_incremental_assertion": ("F", len(lists["F"])),
        "final_parent_framing_cue": ("G", len(lists["G"])),
        "adjudication_source": ("H", len(lists["H"])),
    }
    for cname, (rc, cnt) in dv_map.items():
        cl = get_column_letter(cols.index(cname) + 1)
        dv = DataValidation(type="list", formula1=f"=Dropdown_Lists!${rc}$1:${rc}${cnt}", allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{cl}2:{cl}{n_rows}")

    ws.freeze_panes = "D2"
    wb.save(xlsx_path)

    print(f"Adjudication package built: {len(out_df)} disagreements -> {xlsx_path}")
    print("Disagreement type breakdown:")
    print(out_df["disagreement_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
