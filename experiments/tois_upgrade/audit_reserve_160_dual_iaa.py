"""Audit Annotator B dual-80 workbook, compute independent IAA on Reserve-160 Dual-80,
check schema & verbatim span errors, and print every disagreement for adjudication."""
from __future__ import annotations

import pathlib
import re
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = pathlib.Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\reserve_160_blind_kit")


def check_schema(df: pd.DataFrame, valid_sl: set, valid_ep: dict, valid_ae: dict) -> list:
    EMPTY = {"", "NONE", "N/A", "NA", "nan"}
    errs = []
    for _, r in df.iterrows():
        cid = r["candidate_id"]
        lvl = r["assignment_level"].strip()
        sl, ep, ae = r["storyline_id"].strip(), r["episode_id"].strip(), r["atomic_event_id"].strip()
        span, txt = r["incremental_evidence_span"].strip(), r["text_clean"]
        if lvl == "none":
            if sl != "NONE" or ep != "NONE" or ae not in EMPTY:
                errs.append((cid, "none_fields", sl, ep, ae))
        elif lvl == "storyline_only":
            if sl not in valid_sl or ep not in EMPTY or ae not in EMPTY:
                errs.append((cid, "sl_fields", sl, ep, ae))
        elif lvl == "episode_only":
            if ep not in valid_ep or valid_ep[ep] != sl or ae not in EMPTY:
                errs.append((cid, "ep_fields", sl, ep, ae))
        elif lvl == "atomic_exact":
            if ae not in valid_ae or valid_ae[ae] != (ep, sl):
                errs.append((cid, "ae_fields", sl, ep, ae))
            if not span or span in EMPTY or span.lower() not in txt.lower():
                errs.append((cid, "span_not_verbatim", span, txt))
        else:
            errs.append((cid, "bad_lvl", lvl))
    return errs


def tuple_key(df: pd.DataFrame, suf: str) -> list:
    lvl = df["assignment_level" + suf].str.strip().str.lower()
    sl = df["storyline_id" + suf].str.strip()
    ep = df["episode_id" + suf].str.strip()
    ae = df["atomic_event_id" + suf].str.strip()
    out = []
    for l, s, e, a in zip(lvl, sl, ep, ae):
        if l == "none":
            out.append(("none",))
        elif l == "storyline_only":
            out.append(("storyline_only", s))
        elif l == "episode_only":
            out.append(("episode_only", s, e))
        else:
            out.append(("atomic_exact", s, e, a))
    return out


def tok_f1(s1: str, s2: str) -> float:
    t1 = re.findall(r"[a-z0-9]+", s1.lower())
    t2 = re.findall(r"[a-z0-9]+", s2.lower())
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    c1, c2 = pd.Series(t1).value_counts(), pd.Series(t2).value_counts()
    ov = sum(min(c1.get(k, 0), c2.get(k, 0)) for k in set(c1.index) | set(c2.index))
    return 2.0 * ov / (len(t1) + len(t2))


def main() -> None:
    print("=== UPDATED FILES ===")
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.suffix in (".xlsx", ".csv"):
            print(f"  {p.relative_to(ROOT)} ({p.stat().st_size} B, mtime={p.stat().st_mtime:.0f})")

    dfA = pd.read_excel(ROOT / "annotator_A" / "annotator_A_stories_reserve_160.xlsx", sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    # check latest B file
    b_path = ROOT / "annotator_B" / "annotator_B_stories_reserve_dual_80.xlsx"
    dfB = pd.read_excel(b_path, sheet_name="Annotation_Sheet", dtype=str, keep_default_na=False)
    cards = pd.read_csv(ROOT / "shared" / "Event_Cards_and_Incremental_Assertions_v1.0.csv")
    valid_sl = set(cards["storyline_id"].dropna().astype(str))
    valid_ep = dict(zip(cards["episode_id"].dropna().astype(str), cards["storyline_id"].dropna().astype(str)))
    valid_ae = {str(r["atomic_event_id"]): (str(r["episode_id"]), str(r["storyline_id"])) for _, r in cards.dropna(subset=["atomic_event_id"]).iterrows()}

    print("\nB filled:", int((dfB["assignment_level"].str.strip() != "").sum()), "/", len(dfB))
    print("B level counts:", dfB["assignment_level"].str.strip().value_counts().to_dict())

    errs_b = check_schema(dfB, valid_sl, valid_ep, valid_ae)
    print("B Schema + Verbatim Span Errors:", len(errs_b))
    for e in errs_b[:10]:
        print("  B ERR:", e)

    m = dfB.merge(dfA, on="candidate_id", suffixes=("_B", "_A"))
    print("\nMerged dual overlap N =", len(m))
    elig_agree = float((m["eligibility_A"].str.strip().str.lower() == m["eligibility_B"].str.strip().str.lower()).mean())
    lvl_A = m["assignment_level_A"].str.strip().str.lower()
    lvl_B = m["assignment_level_B"].str.strip().str.lower()
    lvl_agree = float((lvl_A == lvl_B).mean())
    lvl_kappa = float(cohen_kappa_score(lvl_A, lvl_B))

    tA = tuple_key(m, "_A")
    tB = tuple_key(m, "_B")
    exact_cnt = sum(a == b for a, b in zip(tA, tB))
    exact_agree = exact_cnt / len(m)

    ea_mask = lvl_A.isin(["episode_only", "atomic_exact"]) & lvl_B.isin(["episode_only", "atomic_exact"])
    ea_n = int(ea_mask.sum())
    ea_agree = float((lvl_A[ea_mask] == lvl_B[ea_mask]).mean()) if ea_n > 0 else float("nan")
    ea_kappa = float(cohen_kappa_score(lvl_A[ea_mask], lvl_B[ea_mask])) if ea_n > 0 and len(set(lvl_A[ea_mask]) | set(lvl_B[ea_mask])) > 1 else float("nan")

    both_at = (lvl_A == "atomic_exact") & (lvl_B == "atomic_exact")
    span_f1s = [tok_f1(r["incremental_evidence_span_A"], r["incremental_evidence_span_B"]) for _, r in m[both_at].iterrows()]

    print(f"Eligibility agree:       {elig_agree:.4f}")
    print(f"4-class level agree:     {lvl_agree:.4f}, Cohen kappa = {lvl_kappa:.4f}")
    print(f"Exact legal tuple agree: {exact_agree:.4f} ({exact_cnt}/{len(m)})")
    print(f"Binary Ep vs At (n={ea_n}): agree = {ea_agree:.4f}, Cohen kappa = {ea_kappa:.4f}")
    print(f"Consensus atomic_exact (n={int(both_at.sum())}): mean span token-F1 = {np.mean(span_f1s) if span_f1s else float('nan'):.4f}")

    dis_mask = [a != b for a, b in zip(tA, tB)]
    dis = m[dis_mask].copy()
    print(f"\n=== DISAGREEMENTS ({len(dis)} / {len(m)}) ===")
    adj_rows = []
    for _, r in dis.iterrows():
        print(f"\n[{r['candidate_id']}] ({r['created_at_A']}) {r['text_clean_A']}")
        print(f"  A: {r['assignment_level_A']} / {r['storyline_id_A']} / {r['episode_id_A']} / {r['atomic_event_id_A']} | span={r['incremental_evidence_span_A']} | note={r['notes_A']}")
        print(f"  B: {r['assignment_level_B']} / {r['storyline_id_B']} / {r['episode_id_B']} / {r['atomic_event_id_B']} | span={r['incremental_evidence_span_B']} | note={r['notes_B']}")
        adj_rows.append({
            "candidate_id": r["candidate_id"],
            "created_at": r["created_at_A"],
            "text_clean": r["text_clean_A"],
            "A_level": r["assignment_level_A"],
            "A_episode": r["episode_id_A"],
            "A_atomic": r["atomic_event_id_A"],
            "A_span": r["incremental_evidence_span_A"],
            "A_note": r["notes_A"],
            "B_level": r["assignment_level_B"],
            "B_episode": r["episode_id_B"],
            "B_atomic": r["atomic_event_id_B"],
            "B_span": r["incremental_evidence_span_B"],
            "B_note": r["notes_B"],
            "adjudicated_choice": "",
            "adjudication_rationale": "",
        })
    adj_path = ROOT / "adjudication_reserve_dual_80.xlsx"
    pd.DataFrame(adj_rows).to_excel(adj_path, index=False)
    print(f"\nExported 8-item adjudication sheet: {adj_path}")


if __name__ == "__main__":
    main()
