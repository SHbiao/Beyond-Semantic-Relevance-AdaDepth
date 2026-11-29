"""Automated structural validator & Protocol v2.1 IAA calculator for returned annotator sheets.
Usage:
  python validate_annotator_submission.py --file path/to/annotator_A_checkpoint1_320.xlsx
  python validate_annotator_submission.py --file-a path/to/A.xlsx --file-b path/to/B.xlsx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

CARDS_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\event_cards_v1_frozen")


def clean(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def load_table(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".xlsx":
        return pd.read_excel(p, sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def validate_one(path: Path) -> pd.DataFrame:
    sl_df = pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)
    ep_df = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False)
    at_df = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False)

    valid_sl = set(sl_df["storyline_id"])
    ep_to_sl = ep_df.set_index("episode_id")["storyline_id"].to_dict()
    at_to_ep = at_df.set_index("atomic_event_id")["episode_id"].to_dict()

    df = load_table(path)
    errors = []
    for idx, r in df.iterrows():
        cid = clean(r["candidate_id"])
        elig = clean(r["eligibility"]).lower()
        lvl = clean(r["assignment_level"]).lower()
        sid = clean(r["storyline_id"])
        eid = clean(r["episode_id"])
        aid = clean(r["atomic_event_id"])
        sup = clean(r["supports_incremental_assertion"]).lower()
        span = clean(r["incremental_evidence_span"])
        txt = clean(r["text_clean"])

        if elig not in {"include", "exclude"}:
            errors.append((cid, f"invalid eligibility={elig}"))
            continue
        if elig == "exclude":
            continue
        if lvl not in {"atomic_exact", "episode_only", "storyline_only", "none"}:
            errors.append((cid, f"missing/invalid assignment_level={lvl}"))
            continue

        if lvl == "none":
            if (sid, eid, aid) != ("NONE", "NONE", "NONE"):
                errors.append((cid, f"none requires NONE/NONE/NONE, got {sid}/{eid}/{aid}"))
        elif lvl == "storyline_only":
            if sid not in valid_sl or eid not in {"N/A", ""} or aid not in {"N/A", ""}:
                errors.append((cid, f"invalid storyline_only tuple {sid}/{eid}/{aid}"))
        elif lvl == "episode_only":
            if eid not in ep_to_sl or ep_to_sl[eid] != sid or aid not in {"N/A", ""}:
                errors.append((cid, f"invalid episode_only parent/path {sid}/{eid}/{aid}"))
            if sup != "no":
                errors.append((cid, f"episode_only should have supports_incremental_assertion=no, got {sup}"))
        elif lvl == "atomic_exact":
            if aid not in at_to_ep or at_to_ep[aid] != eid or ep_to_sl.get(eid) != sid:
                errors.append((cid, f"invalid atomic_exact parent/path {sid}/{eid}/{aid}"))
            if sup != "yes":
                errors.append((cid, f"atomic_exact should have supports_incremental_assertion=yes, got {sup}"))
            if not span or span.upper() == "NONE":
                errors.append((cid, "atomic_exact missing incremental_evidence_span"))
            elif span.lower() not in txt.lower():
                errors.append((cid, "incremental_evidence_span not found as substring of text_clean"))

    print(f"=== VALIDATION: {path.name} (rows={len(df)}) ===")
    print(f"Total structural/span errors: {len(errors)}")
    for cid, msg in errors[:25]:
        print(f"  [ERR] {cid}: {msg}")
    if len(errors) > 25:
        print(f"  ... ({len(errors) - 25} more)")
    return df


def token_f1(a: str, b: str) -> float:
    ta = re.findall(r"[a-z0-9]+", a.lower())
    tb = re.findall(r"[a-z0-9]+", b.lower())
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    p, r = inter / len(sa), inter / len(sb)
    return 2 * p * r / (p + r)


def compute_iaa(df_a: pd.DataFrame, df_b: pd.DataFrame) -> None:
    m = df_a.merge(df_b, on="candidate_id", suffixes=("_a", "_b"))
    print(f"\n=== PROTOCOL v2.1 INDEPENDENT IAA (overlap n={len(m)}) ===")
    ea = m["eligibility_a"].str.lower().str.strip()
    eb = m["eligibility_b"].str.lower().str.strip()
    print(f"1. Eligibility agreement: {(ea == eb).mean():.4f} (mutually included={int(((ea=='include')&(eb=='include')).sum())})")

    inc = m[(ea == "include") & (eb == "include")]
    la = inc["assignment_level_a"].str.lower().str.strip()
    lb = inc["assignment_level_b"].str.lower().str.strip()
    print(f"2. Four-class agreement: {(la == lb).mean():.4f} | Four-class Cohen's kappa: {cohen_kappa_score(la, lb):.4f}")

    # Binary stopping depth (episode_only vs atomic_exact among mutually assigned Episode/Atomic)
    ep_at = inc[la.isin({"episode_only", "atomic_exact"}) & lb.isin({"episode_only", "atomic_exact"})]
    if len(ep_at) > 0:
        da = ep_at["assignment_level_a"].str.lower().str.strip()
        db = ep_at["assignment_level_b"].str.lower().str.strip()
        print(f"3. Binary Episode-vs-Atomic (n={len(ep_at)}): agreement={(da == db).mean():.4f} | binary kappa={cohen_kappa_score(da, db):.4f}")

    # Evidence span agreement among mutually assigned atomic_exact
    both_at = inc[(la == "atomic_exact") & (lb == "atomic_exact")]
    if len(both_at) > 0:
        f1s = [token_f1(clean(r["incremental_evidence_span_a"]), clean(r["incremental_evidence_span_b"])) for _, r in both_at.iterrows()]
        print(f"4. Evidence-span token-F1 (mutually atomic_exact n={len(both_at)}): mean={sum(f1s)/len(f1s):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path)
    ap.add_argument("--file-a", type=Path)
    ap.add_argument("--file-b", type=Path)
    args = ap.parse_args()
    if args.file:
        validate_one(args.file)
    if args.file_a and args.file_b:
        da = validate_one(args.file_a)
        db = validate_one(args.file_b)
        compute_iaa(da, db)


if __name__ == "__main__":
    main()
