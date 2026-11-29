import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\15_final_gold_calibration_v1_0")
A_PATH = BASE / "reviewer_distribution" / "Final_Gold_Calibration_Reviewer_A" / "reviewer_A" / "final_gold_calibration_reviewer_A_completed.csv"
B_PATH = BASE / "reviewer_distribution" / "Final_Gold_Calibration_Reviewer_B" / "reviewer_B" / "final_gold_calibration_reviewer_B_completed.csv"
MASTER = BASE / "master" / "final_gold_calibration_120_master.csv"
PRIVATE = BASE / "private" / "sampling_strata_private.csv"
PUBLIC = BASE / "public_protocol"
OUT = BASE / "calibration_agreement_analysis"

LABELS = ["atomic_exact", "episode_only", "storyline_only", "multi_event", "ambiguous", "none"]
LINKABLE = {"atomic_exact", "episode_only", "storyline_only", "multi_event"}
NONLINKABLE = {"ambiguous", "none"}
REASONS = {
    "explicit_atomic_anchor",
    "episode_level_summary",
    "storyline_level_reference",
    "multiple_distinct_events",
    "cross_storyline_conflict",
    "parent_child_granularity",
    "insufficient_context",
    "out_of_scope",
    "background_entity_only",
    "temporal_mismatch",
    "generic_or_metaphorical_usage",
    "other",
}
CONFIDENCE = {"high", "medium", "low"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def norm(s: str) -> str:
    return (s or "").strip()


def split_ids(value: str) -> list[str]:
    value = norm(value)
    if not value:
        return []
    parts = re.split(r"[;,|，、\s]+", value)
    return [p.strip() for p in parts if p.strip()]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    obs = sum(x == y for x, y in zip(a, b)) / n
    ca = Counter(a)
    cb = Counter(b)
    exp = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if exp == 1:
        return 1.0 if obs == 1 else 0.0
    return (obs - exp) / (1 - exp)


def load_event_maps():
    story = read_csv(PUBLIC / "event_card_storylines_reference.csv")
    eps = read_csv(PUBLIC / "event_card_episodes_reference.csv")
    atoms = read_csv(PUBLIC / "event_card_atomic_events_reference.csv")
    story_ids = {r["storyline_id"] for r in story if r.get("storyline_id")}
    ep_to_story = {r["episode_id"]: r["storyline_id"] for r in eps if r.get("episode_id")}
    atom_to_ep = {r["atomic_event_id"]: r["episode_id"] for r in atoms if r.get("atomic_event_id")}
    atom_to_story = {aid: ep_to_story.get(ep, "") for aid, ep in atom_to_ep.items()}
    ep_ids = set(ep_to_story)
    atom_ids = set(atom_to_ep)
    return story_ids, ep_to_story, atom_to_ep, atom_to_story, ep_ids, atom_ids


def selected_nodes(row: dict, ep_to_story: dict, atom_to_ep: dict, atom_to_story: dict) -> set[tuple[str, str]]:
    nodes = set()
    for sid in split_ids(row.get("selected_storyline_ids", "")):
        nodes.add(("storyline", sid))
    for eid in split_ids(row.get("selected_episode_ids", "")):
        nodes.add(("episode", eid))
        if eid in ep_to_story:
            nodes.add(("storyline", ep_to_story[eid]))
    for aid in split_ids(row.get("selected_atomic_ids", "")):
        nodes.add(("atomic", aid))
        ep = atom_to_ep.get(aid)
        if ep:
            nodes.add(("episode", ep))
        st = atom_to_story.get(aid)
        if st:
            nodes.add(("storyline", st))
    return nodes


def node_compatible(n1: tuple[str, str], n2: tuple[str, str], ep_to_story: dict, atom_to_ep: dict, atom_to_story: dict) -> bool:
    if n1 == n2:
        return True
    level1, id1 = n1
    level2, id2 = n2
    def ancestors(node):
        level, ident = node
        out = {node}
        if level == "atomic":
            ep = atom_to_ep.get(ident)
            if ep:
                out.add(("episode", ep))
                st = ep_to_story.get(ep)
                if st:
                    out.add(("storyline", st))
        elif level == "episode":
            st = ep_to_story.get(ident)
            if st:
                out.add(("storyline", st))
        return out
    return bool(ancestors(n1) & ancestors(n2)) and (n1 in ancestors(n2) or n2 in ancestors(n1))


def hierarchical_compatible(a: dict, b: dict, ep_to_story: dict, atom_to_ep: dict, atom_to_story: dict) -> bool:
    la, lb = a["reviewer_label"], b["reviewer_label"]
    if la in NONLINKABLE or lb in NONLINKABLE:
        return la == lb
    nodes_a = selected_nodes(a, ep_to_story, atom_to_ep, atom_to_story)
    nodes_b = selected_nodes(b, ep_to_story, atom_to_ep, atom_to_story)
    event_nodes_a = {n for n in nodes_a if n[0] in {"storyline", "episode", "atomic"}}
    event_nodes_b = {n for n in nodes_b if n[0] in {"storyline", "episode", "atomic"}}
    if not event_nodes_a or not event_nodes_b:
        return False
    # Multi-event requires bidirectional ancestor/descendant coverage.
    if la == "multi_event" or lb == "multi_event":
        def covered(src, tgt):
            return all(any(node_compatible(s, t, ep_to_story, atom_to_ep, atom_to_story) for t in tgt) for s in src)
        return covered(event_nodes_a, event_nodes_b) and covered(event_nodes_b, event_nodes_a)
    return any(node_compatible(x, y, ep_to_story, atom_to_ep, atom_to_story) for x in event_nodes_a for y in event_nodes_b)


def validate_row(row: dict, reviewer: str, story_ids: set, ep_to_story: dict, atom_to_ep: dict, ep_ids: set, atom_ids: set) -> list[str]:
    errs = []
    cid = row.get("calibration_id", "")
    label = norm(row.get("reviewer_label", ""))
    sids = split_ids(row.get("selected_storyline_ids", ""))
    eids = split_ids(row.get("selected_episode_ids", ""))
    aids = split_ids(row.get("selected_atomic_ids", ""))
    if label not in LABELS:
        errs.append(f"{reviewer} {cid}: invalid reviewer_label={label!r}")
    if norm(row.get("review_confidence", "")) not in CONFIDENCE:
        errs.append(f"{reviewer} {cid}: invalid review_confidence={row.get('review_confidence')!r}")
    if norm(row.get("primary_reason_code", "")) not in REASONS:
        errs.append(f"{reviewer} {cid}: invalid primary_reason_code={row.get('primary_reason_code')!r}")
    if norm(row.get("systematic_rule_defect", "")).lower() not in {"true", "false"}:
        errs.append(f"{reviewer} {cid}: invalid systematic_rule_defect={row.get('systematic_rule_defect')!r}")
    for sid in sids:
        if sid not in story_ids:
            errs.append(f"{reviewer} {cid}: unknown storyline_id={sid}")
    for eid in eids:
        if eid not in ep_ids:
            errs.append(f"{reviewer} {cid}: unknown episode_id={eid}")
    for aid in aids:
        if aid not in atom_ids:
            errs.append(f"{reviewer} {cid}: unknown atomic_id={aid}")
    if label == "atomic_exact":
        if len(sids) != 1 or len(eids) != 1 or len(aids) < 1:
            errs.append(f"{reviewer} {cid}: atomic_exact matrix violation")
    elif label == "episode_only":
        if len(sids) != 1 or len(eids) != 1 or len(aids) != 0:
            errs.append(f"{reviewer} {cid}: episode_only matrix violation")
    elif label == "storyline_only":
        if len(sids) != 1 or len(eids) != 0 or len(aids) != 0:
            errs.append(f"{reviewer} {cid}: storyline_only matrix violation")
    elif label == "multi_event":
        distinct = set([("s", x) for x in sids] + [("e", x) for x in eids] + [("a", x) for x in aids])
        if len(distinct) < 2:
            errs.append(f"{reviewer} {cid}: multi_event requires >=2 event nodes")
    elif label in {"none", "ambiguous"}:
        if sids or eids or aids:
            errs.append(f"{reviewer} {cid}: {label} should not contain event IDs")
    # Parent consistency.
    for eid in eids:
        st = ep_to_story.get(eid)
        if sids and st and st not in sids and label != "multi_event":
            errs.append(f"{reviewer} {cid}: episode-storyline parent mismatch {eid}->{st}, selected={sids}")
    for aid in aids:
        ep = atom_to_ep.get(aid)
        if eids and ep and ep not in eids and label != "multi_event":
            errs.append(f"{reviewer} {cid}: atomic-episode parent mismatch {aid}->{ep}, selected={eids}")
    return errs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_a = read_csv(A_PATH)
    rows_b = read_csv(B_PATH)
    master = {r["calibration_id"]: r for r in read_csv(MASTER)}
    private = {r["calibration_id"]: r for r in read_csv(PRIVATE)}
    story_ids, ep_to_story, atom_to_ep, atom_to_story, ep_ids, atom_ids = load_event_maps()
    by_a = {r["calibration_id"]: r for r in rows_a}
    by_b = {r["calibration_id"]: r for r in rows_b}
    ids = sorted(set(by_a) | set(by_b))

    validation_errors = []
    if len(rows_a) != 120:
        validation_errors.append(f"A rows != 120: {len(rows_a)}")
    if len(rows_b) != 120:
        validation_errors.append(f"B rows != 120: {len(rows_b)}")
    if set(by_a) != set(master):
        validation_errors.append("A calibration_id set differs from master")
    if set(by_b) != set(master):
        validation_errors.append("B calibration_id set differs from master")
    for r in rows_a:
        validation_errors.extend(validate_row(r, "A", story_ids, ep_to_story, atom_to_ep, ep_ids, atom_ids))
    for r in rows_b:
        validation_errors.extend(validate_row(r, "B", story_ids, ep_to_story, atom_to_ep, ep_ids, atom_ids))

    comparison = []
    for cid in ids:
        a = by_a[cid]
        b = by_b[cid]
        m = master.get(cid, {})
        p = private.get(cid, {})
        label_a = norm(a.get("reviewer_label", ""))
        label_b = norm(b.get("reviewer_label", ""))
        link_a = "linkable" if label_a in LINKABLE else "non_linkable"
        link_b = "linkable" if label_b in LINKABLE else "non_linkable"
        hcompat = hierarchical_compatible(a, b, ep_to_story, atom_to_ep, atom_to_story)
        systematic = norm(a.get("systematic_rule_defect", "")).lower() == "true" or norm(b.get("systematic_rule_defect", "")).lower() == "true"
        comparison.append({
            "calibration_id": cid,
            "tweet_id": m.get("tweet_id", ""),
            "target_storyline_quota": m.get("target_storyline_quota", ""),
            "requested_stratum": p.get("requested_stratum", ""),
            "actual_stratum": p.get("actual_stratum", ""),
            "A_label": label_a,
            "B_label": label_b,
            "six_class_agree": str(label_a == label_b).lower(),
            "A_linkable": link_a,
            "B_linkable": link_b,
            "linkable_agree": str(link_a == link_b).lower(),
            "hierarchical_compatible": str(hcompat).lower(),
            "A_storyline_ids": a.get("selected_storyline_ids", ""),
            "B_storyline_ids": b.get("selected_storyline_ids", ""),
            "A_episode_ids": a.get("selected_episode_ids", ""),
            "B_episode_ids": b.get("selected_episode_ids", ""),
            "A_atomic_ids": a.get("selected_atomic_ids", ""),
            "B_atomic_ids": b.get("selected_atomic_ids", ""),
            "A_reason": a.get("primary_reason_code", ""),
            "B_reason": b.get("primary_reason_code", ""),
            "A_confidence": a.get("review_confidence", ""),
            "B_confidence": b.get("review_confidence", ""),
            "systematic_rule_defect_any": str(systematic).lower(),
            "text": m.get("text", ""),
        })

    labels_a = [r["A_label"] for r in comparison]
    labels_b = [r["B_label"] for r in comparison]
    link_a = [r["A_linkable"] for r in comparison]
    link_b = [r["B_linkable"] for r in comparison]
    n = len(comparison)
    six_agree = sum(r["six_class_agree"] == "true" for r in comparison)
    link_agree = sum(r["linkable_agree"] == "true" for r in comparison)
    h_agree = sum(r["hierarchical_compatible"] == "true" for r in comparison)
    sys_defect_n = sum(r["systematic_rule_defect_any"] == "true" for r in comparison)

    per_story = []
    for story, group in defaultdict(list).items():
        pass
    groups = defaultdict(list)
    for r in comparison:
        groups[r["target_storyline_quota"]].append(r)
    for story, group in sorted(groups.items()):
        per_story.append({
            "target_storyline_quota": story,
            "n": len(group),
            "six_class_agreement": sum(x["six_class_agree"] == "true" for x in group) / len(group),
            "linkable_agreement": sum(x["linkable_agree"] == "true" for x in group) / len(group),
            "hierarchical_compatibility": sum(x["hierarchical_compatible"] == "true" for x in group) / len(group),
        })

    confusion = []
    for (la, lb), count in sorted(Counter((r["A_label"], r["B_label"]) for r in comparison).items()):
        confusion.append({"A_label": la, "B_label": lb, "count": count})
    link_confusion = []
    for (la, lb), count in sorted(Counter((r["A_linkable"], r["B_linkable"]) for r in comparison).items()):
        link_confusion.append({"A_linkable": la, "B_linkable": lb, "count": count})
    disagreement = [r for r in comparison if r["six_class_agree"] != "true"]
    systematic_rows = [r for r in comparison if r["systematic_rule_defect_any"] == "true"]

    fields = [
        "calibration_id", "tweet_id", "target_storyline_quota", "requested_stratum", "actual_stratum",
        "A_label", "B_label", "six_class_agree", "A_linkable", "B_linkable", "linkable_agree",
        "hierarchical_compatible", "A_storyline_ids", "B_storyline_ids", "A_episode_ids", "B_episode_ids",
        "A_atomic_ids", "B_atomic_ids", "A_reason", "B_reason", "A_confidence", "B_confidence",
        "systematic_rule_defect_any", "text",
    ]
    write_csv(OUT / "final_gold_calibration_comparison.csv", comparison, fields)
    write_csv(OUT / "final_gold_calibration_disagreements.csv", disagreement, fields)
    write_csv(OUT / "final_gold_calibration_systematic_rule_defects.csv", systematic_rows, fields)
    write_csv(OUT / "final_gold_calibration_label_confusion_matrix.csv", confusion, ["A_label", "B_label", "count"])
    write_csv(OUT / "final_gold_calibration_linkable_confusion_matrix.csv", link_confusion, ["A_linkable", "B_linkable", "count"])
    write_csv(OUT / "final_gold_calibration_per_storyline_metrics.csv", per_story, ["target_storyline_quota", "n", "six_class_agreement", "linkable_agreement", "hierarchical_compatibility"])

    metrics = {
        "reviewer_A_rows": len(rows_a),
        "reviewer_B_rows": len(rows_b),
        "unique_calibration_ids": len(ids),
        "validation_error_count": len(validation_errors),
        "six_class_agreement": six_agree / n,
        "six_class_agree_n": six_agree,
        "six_class_cohen_kappa": cohen_kappa(labels_a, labels_b),
        "linkable_agreement": link_agree / n,
        "linkable_agree_n": link_agree,
        "linkable_cohen_kappa": cohen_kappa(link_a, link_b),
        "hierarchical_compatibility_agreement": h_agree / n,
        "hierarchical_compatible_n": h_agree,
        "systematic_rule_defect_any_n": sys_defect_n,
        "reviewer_A_label_distribution": dict(Counter(labels_a)),
        "reviewer_B_label_distribution": dict(Counter(labels_b)),
        "go_no_go": {
            "six_class_kappa_pass": cohen_kappa(labels_a, labels_b) >= 0.60,
            "hierarchical_compatibility_pass": h_agree / n >= 0.80,
            "linkable_agreement_pass": link_agree / n >= 0.90,
            "systematic_rule_defect_pass": sys_defect_n == 0,
            "per_storyline_six_class_min_pass": all(float(r["six_class_agreement"]) >= 0.70 for r in per_story),
        },
    }
    metrics["go_no_go"]["overall_pass"] = all(metrics["go_no_go"].values())
    (OUT / "final_gold_calibration_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "final_gold_calibration_validation_errors.txt").write_text("\n".join(validation_errors) if validation_errors else "validation_errors=0\n", encoding="utf-8")

    report_lines = [
        "# Final Gold Calibration v1.0 Agreement Report",
        "",
        "## Completeness",
        "",
        f"- Reviewer A rows: {len(rows_a)}",
        f"- Reviewer B rows: {len(rows_b)}",
        f"- Unique calibration IDs: {len(ids)}",
        f"- Validation errors: {len(validation_errors)}",
        "",
        "## Main Metrics",
        "",
        f"- Six-class agreement: {six_agree}/{n} = {six_agree / n:.3f}",
        f"- Six-class Cohen's kappa: {metrics['six_class_cohen_kappa']:.3f}",
        f"- Linkable vs non-linkable agreement: {link_agree}/{n} = {link_agree / n:.3f}",
        f"- Linkable vs non-linkable Cohen's kappa: {metrics['linkable_cohen_kappa']:.3f}",
        f"- Hierarchical compatibility agreement: {h_agree}/{n} = {h_agree / n:.3f}",
        f"- Systematic rule defect rows: {sys_defect_n}",
        "",
        "## Reviewer Label Distributions",
        "",
        f"- Reviewer A: {dict(Counter(labels_a))}",
        f"- Reviewer B: {dict(Counter(labels_b))}",
        "",
        "## Per-Storyline Metrics",
        "",
        "| Storyline quota | n | Six-class agreement | Linkable agreement | Hierarchical compatibility |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in per_story:
        report_lines.append(f"| {r['target_storyline_quota']} | {r['n']} | {r['six_class_agreement']:.3f} | {r['linkable_agreement']:.3f} | {r['hierarchical_compatibility']:.3f} |")
    report_lines += [
        "",
        "## Go/No-Go",
        "",
        f"- six_class_kappa_pass: {str(metrics['go_no_go']['six_class_kappa_pass']).lower()}",
        f"- hierarchical_compatibility_pass: {str(metrics['go_no_go']['hierarchical_compatibility_pass']).lower()}",
        f"- linkable_agreement_pass: {str(metrics['go_no_go']['linkable_agreement_pass']).lower()}",
        f"- systematic_rule_defect_pass: {str(metrics['go_no_go']['systematic_rule_defect_pass']).lower()}",
        f"- per_storyline_six_class_min_pass: {str(metrics['go_no_go']['per_storyline_six_class_min_pass']).lower()}",
        f"- overall_pass: {str(metrics['go_no_go']['overall_pass']).lower()}",
        "",
        "Do not adjudicate or declare pass/fail beyond this report until the validation errors and disagreement patterns have been reviewed.",
        "",
    ]
    (OUT / "final_gold_calibration_agreement_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    manifest = {
        "version": "final_gold_calibration_agreement_v1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "agreement_analysis_completed",
        "input_hashes": {
            "reviewer_A_completed": sha256_file(A_PATH),
            "reviewer_B_completed": sha256_file(B_PATH),
            "master": sha256_file(MASTER),
            "private_strata": sha256_file(PRIVATE),
        },
        "metrics": metrics,
        "output_hashes": {p.name: sha256_file(p) for p in OUT.glob("*") if p.is_file()},
    }
    (OUT / "final_gold_calibration_agreement_manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
