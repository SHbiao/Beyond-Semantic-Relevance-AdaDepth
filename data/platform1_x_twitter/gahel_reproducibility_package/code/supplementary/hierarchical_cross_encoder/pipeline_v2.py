#!/usr/bin/env python3
"""GA-HEL IPM Final Closure Pipeline - Fixed Version
"""
import json, hashlib, csv, sys, os, itertools, warnings, re, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="Reproduce the GA-HEL closure analyses from the frozen release repository.")
parser.add_argument("--repo-root", type=Path, required=True, help="Root of the GAHEL_release repository")
parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory")
parser.add_argument("--device", default="cuda", help="CrossEncoder device, e.g. cuda or cpu")
args = parser.parse_args()

REPO = args.repo_root.resolve()
OUT = args.out_dir.resolve()
MAN = OUT
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────
print("=== Loading data ===")

gold = pd.read_csv(REPO / "datasets/expansion/gold/expansion_clean_gold_v1_0.csv")
gold_497 = gold[gold["gold_eligibility"] == "include"].copy().reset_index(drop=True)
print(f"Gold: {len(gold_497)} included posts")

# Event cards
storylines = pd.read_csv(REPO / "datasets/expansion/event_cards_v3_2_frozen/storylines_v3_2_frozen.csv")
episodes = pd.read_csv(REPO / "datasets/expansion/event_cards_v3_2_frozen/episodes_v3_2_frozen.csv")
atomics = pd.read_csv(REPO / "datasets/expansion/event_cards_v3_2_frozen/atomic_events_v3_2_frozen.csv")
atomics_active = atomics[atomics["retained_as_target"] == True].copy()
print(f"Storylines: {len(storylines)}, Episodes: {len(episodes)}, Active Atomics: {len(atomics_active)}")

# Predictions - load with clean column prefix
pred_dir = REPO / "datasets/expansion/blind_predictions/predictions"
preds = {}
for method in ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]:
    p = pd.read_csv(pred_dir / f"{method}_predictions_650.csv")
    keep_cols = ["clean_gold_candidate_id", "predicted_label", "predicted_storyline_ids",
                 "predicted_episode_ids", "predicted_atomic_ids"]
    p = p[keep_cols].copy()
    p = p.rename(columns={
        "predicted_label": f"{method}_label",
        "predicted_storyline_ids": f"{method}_sl",
        "predicted_episode_ids": f"{method}_ep",
        "predicted_atomic_ids": f"{method}_at",
    })
    preds[method] = p

# Merge all predictions sequentially
merged = gold_497.copy()
for method in ["bm25", "bge", "cross_encoder", "full_cards_llm", "gahel_s", "gahel_g"]:
    merged = merged.merge(preds[method], on="clean_gold_candidate_id", how="left")

print(f"Merged: {len(merged)} rows, {len(merged.columns)} cols")

# Disagreement queue
disag = pd.read_csv(REPO / "datasets/expansion/annotation_reliability/corrected_dual_subset_disagreement_queue_typed.csv")

# ── 2. TASK 2: Disagreement label-pair distribution ──────────
print("\n=== Task 2: Disagreement label-pair distribution ===")

label_pairs_count = defaultdict(int)
for _, row in disag.iterrows():
    a_label = str(row.get("A_label", "")).strip()
    b_label = str(row.get("B_label", "")).strip()
    d_type = str(row.get("disagreement_type", "")).strip()
    if a_label == b_label:
        continue
    pair_key = f"{a_label} vs {b_label}"
    label_pairs_count[pair_key] += 1

print("Label-pair disagreement distribution:")
for k, v in sorted(label_pairs_count.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v}")

# Disagreement types from pre-computed field
disag_types = disag["disagreement_type"].value_counts().to_dict()
print(f"\nPre-computed disagreement types:")
for k, v in sorted(disag_types.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v}")

# Build confusion matrix between A and B labels
labels_ordered = ["none", "storyline_only", "episode_only", "atomic_exact"]
cm = np.zeros((4, 4), dtype=int)
for _, row in disag.iterrows():
    a = str(row.get("A_label", "")).strip().lower()
    b = str(row.get("B_label", "")).strip().lower()
    if a in labels_ordered and b in labels_ordered:
        i = labels_ordered.index(a)
        j = labels_ordered.index(b)
        cm[i][j] += 1

cm_df = pd.DataFrame(cm, index=labels_ordered, columns=labels_ordered)
cm_df.to_csv(OUT / "disagreement_confusion_matrix.csv")

# Derive compact disagreement categories for manuscript
# Category 1: depth_disagreement (levels differ, e.g. episode vs atomic)
# Category 2: scope_disagreement (NONE vs anything else)
# Category 3: path_disagreement (same level, different path)
scope_pairs = 0
depth_pairs = 0
path_pairs = 0
level_map = {"none": 0, "storyline_only": 1, "episode_only": 2, "atomic_exact": 3}
eligibility_conflicts = 0
for _, row in disag.iterrows():
    a = str(row.get("A_label", "")).strip().lower()
    b = str(row.get("B_label", "")).strip().lower()
    if a not in level_map or b not in level_map:
        eligibility_conflicts += 1
        continue
    al = level_map[a]
    bl = level_map[b]
    if a == b:
        # The queue contains only disagreements; equal labels therefore imply a path-level disagreement.
        path_pairs += 1
    elif al == 0 or bl == 0:
        scope_pairs += 1
    else:
        depth_pairs += 1

print(f"\nConflict categories (from label pairs):")
print(f"  Scope disagreement (NONE vs linkable): {scope_pairs}")
print(f"  Depth disagreement (different non-NONE levels): {depth_pairs}")
print(f"  Path disagreement (same level, different path): {path_pairs}")
print(f"  Eligibility conflict: {eligibility_conflicts}")
print(f"  Total disagreements: {scope_pairs + depth_pairs + path_pairs + eligibility_conflicts}")

# Save
with open(OUT / "disagreement_categories.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{table}[h]\n\\centering\n")
    f.write("\\caption{Disagreement analysis on the fixed 200-post dual-review subset.}\n")
    f.write("\\label{tab:disagreement}\n")
    f.write("\\begin{tabular}{lr}\n\\toprule\nConflict Category & Count \\\\\n\\midrule\n")
    f.write(f"Scope (NONE vs. linkable) & {scope_pairs} \\\\\n")
    f.write(f"Depth (different hierarchy level) & {depth_pairs} \\\\\n")
    f.write(f"Path (same level, wrong sibling) & {path_pairs} \\\\\n")
    f.write(f"Eligibility conflict & {eligibility_conflicts} \\\\\n")
    total_adj = scope_pairs + depth_pairs + path_pairs + eligibility_conflicts
    f.write("\\textbf{Total adjudicated} & \\textbf{" + str(total_adj) + "} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ── 3. TASK 3: Hierarchical Cross-encoder ─────────────────────
print("\n=== Task 3: Hierarchical Cross-encoder ===")
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "0ca1de533391bbd5d880bc89e4c0f19a4ee48368"
model = CrossEncoder(MODEL_NAME, revision=MODEL_REVISION, device=args.device)

# Event card texts
storyline_texts = {}
for _, r in storylines.iterrows():
    storyline_texts[r["storyline_id"]] = f"{r['storyline_name']}: {r['description']}"

episode_texts = {}
for _, r in episodes.iterrows():
    episode_texts[r["episode_id"]] = r["episode_title"]

atomic_texts = {}
for _, r in atomics_active.iterrows():
    atomic_texts[r["atomic_event_id"]] = str(r.get("canonical_summary", ""))

# Hierarchy maps
sl_to_eps = defaultdict(list)
for _, r in episodes.iterrows():
    sl_to_eps[r["storyline_id"]].append(r["episode_id"])
ep_to_atoms = defaultdict(list)
for _, r in atomics_active.iterrows():
    ep_to_atoms[r["episode_id"]].append(r["atomic_event_id"])

def compute_scores(texts, model, card_texts):
    """Compute CE scores for posts vs cards."""
    card_keys = list(card_texts.keys())
    card_vals = [card_texts[k] for k in card_keys]
    pairs = [(texts[i], card_vals[j]) for i in range(len(texts)) for j in range(len(card_keys))]
    raw = model.predict(pairs, batch_size=64, show_progress_bar=True)
    scores = np.array(raw).reshape(len(texts), len(card_keys))
    return scores, card_keys

def decode_hierarchical(scores_sl, scores_ep, scores_at, sl_keys, ep_keys, at_keys,
                        tau_sl, tau_ep, tau_at, sl_to_eps, ep_to_atoms):
    results = []
    N = scores_sl.shape[0]
    for i in range(N):
        best_sl_idx = int(np.argmax(scores_sl[i]))
        best_sl_score = float(scores_sl[i, best_sl_idx])
        best_sl_id = sl_keys[best_sl_idx]
        if best_sl_score < tau_sl:
            results.append((i, "none", "NONE", "N/A", "N/A"))
            continue

        ep_ids = sl_to_eps.get(best_sl_id, [])
        valid_eps = [(eid, scores_ep[i, ep_keys.index(eid)]) for eid in ep_ids if eid in ep_keys]
        if not valid_eps:
            results.append((i, "storyline_only", best_sl_id, "N/A", "N/A"))
            continue

        best_ep_id, best_ep_score = max(valid_eps, key=lambda x: x[1])
        if best_ep_score < tau_ep:
            results.append((i, "storyline_only", best_sl_id, "N/A", "N/A"))
            continue

        at_ids = ep_to_atoms.get(best_ep_id, [])
        valid_ats = [(aid, scores_at[i, at_keys.index(aid)]) for aid in at_ids if aid in at_keys]
        if not valid_ats:
            results.append((i, "episode_only", best_sl_id, best_ep_id, "N/A"))
            continue

        best_at_id, best_at_score = max(valid_ats, key=lambda x: x[1])
        if best_at_score < tau_at:
            results.append((i, "episode_only", best_sl_id, best_ep_id, "N/A"))
        else:
            results.append((i, "atomic_exact", best_sl_id, best_ep_id, best_at_id))

    return pd.DataFrame(results, columns=["idx", "pred_label", "pred_sl", "pred_ep", "pred_at"])

def hem_score(results_df, gold_df):
    results_df = results_df.reset_index(drop=True)
    gold_df = gold_df.reset_index(drop=True)
    correct = 0
    for i in range(len(results_df)):
        r = results_df.iloc[i]
        g = gold_df.iloc[i]
        pl = r["pred_label"]
        gl = str(g["gold_label"]).strip()
        if pl != gl:
            continue
        if gl == "none":
            correct += 1
        elif gl == "storyline_only":
            correct += int(r["pred_sl"] == str(g["gold_storyline_id"]).strip())
        elif gl == "episode_only":
            correct += int(r["pred_sl"] == str(g["gold_storyline_id"]).strip() and
                          r["pred_ep"] == str(g["gold_episode_id"]).strip())
        elif gl == "atomic_exact":
            correct += int(r["pred_sl"] == str(g["gold_storyline_id"]).strip() and
                          r["pred_ep"] == str(g["gold_episode_id"]).strip() and
                          r["pred_at"] == str(g["gold_atomic_id"]).strip())
    return correct / len(results_df) if len(results_df) > 0 else 0.0

# Expansion scores
print("Computing Expansion scores...")
exp_texts = gold_497["text"].fillna("").tolist()
exp_sl_scores, exp_sl_keys = compute_scores(exp_texts, model, storyline_texts)
exp_ep_scores, exp_ep_keys = compute_scores(exp_texts, model, episode_texts)
exp_at_scores, exp_at_keys = compute_scores(exp_texts, model, atomic_texts)
np.savez(OUT / "hier_ce_scores_expansion.npz",
         scores_sl=exp_sl_scores, scores_ep=exp_ep_scores, scores_at=exp_at_scores,
         sl_keys=np.array(exp_sl_keys), ep_keys=np.array(exp_ep_keys), at_keys=np.array(exp_at_keys))

# Pilot scores
print("Computing Pilot scores...")
pilot_gold = pd.read_csv(REPO / "datasets/pilot/gold/pilot_gold_v1.0.csv")
pilot_texts = pilot_gold["text"].fillna("").tolist()

pilot_st = pd.read_csv(REPO / "datasets/pilot/event_cards/storylines.csv")
pilot_ep = pd.read_csv(REPO / "datasets/pilot/event_cards/episodes.csv")
pilot_at = pd.read_csv(REPO / "datasets/pilot/event_cards/atomic_events.csv")

pilot_sl_texts = {r["storyline_id"]: f"{r['storyline_name']}: {r.get('description','')}"
                   for _, r in pilot_st.iterrows()}
pilot_ep_texts = {r["episode_id"]: r.get("episode_title", r["episode_id"])
                   for _, r in pilot_ep.iterrows()}
pilot_at_texts = {r["atomic_event_id"]: str(r.get("canonical_summary", r.get("description", "")))
                   for _, r in pilot_at.iterrows()}

pilot_sl_to_eps = defaultdict(list)
for _, r in pilot_ep.iterrows():
    pilot_sl_to_eps[r["storyline_id"]].append(r["episode_id"])
pilot_ep_to_atoms = defaultdict(list)
for _, r in pilot_at.iterrows():
    pilot_ep_to_atoms[r["episode_id"]].append(r["atomic_event_id"])

pilot_sl_scores, pilot_sl_keys = compute_scores(pilot_texts, model, pilot_sl_texts)
pilot_ep_scores, pilot_ep_keys = compute_scores(pilot_texts, model, pilot_ep_texts)
pilot_at_scores, pilot_at_keys = compute_scores(pilot_texts, model, pilot_at_texts)

# Pilot gold labels
def map_pilot_label(label):
    m = {"none": "none", "storyline_only": "storyline_only",
         "episode_only": "episode_only", "atomic_exact": "atomic_exact",
         "multi_event": "atomic_exact"}
    return m.get(str(label).lower().strip(), "none")

pilot_labels = pd.DataFrame({
    "gold_label": pilot_gold["assignment_level"].apply(map_pilot_label),
    "gold_storyline_id": pilot_gold["storyline_label"].fillna("NONE").astype(str),
    "gold_episode_id": pilot_gold["episode_label"].fillna("N/A").astype(str),
    "gold_atomic_id": pilot_gold["atomic_event_label"].fillna("N/A").astype(str),
})

# Grid search
print("Grid-searching thresholds on Pilot...")
tau_range = np.linspace(-5.0, 3.0, 17)
best_hem = -1.0
best_tau = None
grid_results = []
for tau_sl in tau_range:
    for tau_ep in tau_range:
        for tau_at in tau_range:
            r = decode_hierarchical(pilot_sl_scores, pilot_ep_scores, pilot_at_scores,
                                    pilot_sl_keys, pilot_ep_keys, pilot_at_keys,
                                    tau_sl, tau_ep, tau_at,
                                    pilot_sl_to_eps, pilot_ep_to_atoms)
            h = hem_score(r, pilot_labels)
            grid_results.append((tau_sl, tau_ep, tau_at, h))
            if h > best_hem:
                best_hem = h
                best_tau = (tau_sl, tau_ep, tau_at)

grid_df = pd.DataFrame(grid_results, columns=["tau_sl", "tau_ep", "tau_at", "HEM"])
tied_best = grid_df[np.isclose(grid_df["HEM"], best_hem)].copy()
# Nested ascending loops provide a frozen lexicographic order; best_tau is the first maximizer.
tau_sl_frozen, tau_ep_frozen, tau_at_frozen = best_tau
print(f"Number of tied Pilot-optimal combinations: {len(tied_best)}")
print(f"Best Pilot thresholds: tau_sl={tau_sl_frozen:.4f}, tau_ep={tau_ep_frozen:.4f}, tau_at={tau_at_frozen:.4f}")
print(f"Best Pilot HEM: {best_hem:.4f}")

grid_df.to_csv(OUT / "hier_ce_threshold_grid.csv", index=False)

# Apply to Expansion
print("Applying frozen thresholds to Expansion...")
exp_results = decode_hierarchical(exp_sl_scores, exp_ep_scores, exp_at_scores,
                                   exp_sl_keys, exp_ep_keys, exp_at_keys,
                                   tau_sl_frozen, tau_ep_frozen, tau_at_frozen,
                                   sl_to_eps, ep_to_atoms)
exp_hem = hem_score(exp_results, gold_497)
print(f"Expansion HEM (frozen thresholds): {exp_hem:.4f}")

# Metrics
from sklearn.metrics import f1_score
gold_labels = gold_497["gold_label"].values
pred_labels = exp_results["pred_label"].values
label_map = {"none": 0, "storyline_only": 1, "episode_only": 2, "atomic_exact": 3}
g_int = np.array([label_map.get(str(l), -1) for l in gold_labels])
p_int = np.array([label_map.get(str(l), -1) for l in pred_labels])
mask = (g_int >= 0) & (p_int >= 0)
macro_f1 = f1_score(g_int[mask], p_int[mask], average="macro")
none_f1 = f1_score((g_int == 0).astype(int), (p_int == 0).astype(int))
linkable_f1 = f1_score((g_int > 0).astype(int), (p_int > 0).astype(int))
print(f"  Macro-F1: {macro_f1:.4f}")
print(f"  NONE F1: {none_f1:.4f}")
print(f"  Linkable F1: {linkable_f1:.4f}")

# Save predictions
pred_out = gold_497[["clean_gold_candidate_id"]].copy()
pred_out["predicted_label"] = exp_results["pred_label"].values
pred_out["predicted_storyline"] = exp_results["pred_sl"].values
pred_out["predicted_episode"] = exp_results["pred_ep"].values
pred_out["predicted_atomic"] = exp_results["pred_at"].values
pred_out.to_csv(OUT / "hier_cross_encoder_predictions_expansion.csv", index=False)

with open(OUT / "hier_ce_latex_row.tex", "w", encoding="utf-8") as f:
    f.write(f"Hierarchical Cross-encoder (\\tau-optimized) & {exp_hem:.3f} & {macro_f1:.3f} & {none_f1:.3f} & {linkable_f1:.3f} \\\\\n")
print(f"\nLaTeX row: Hierarchical Cross-encoder & {exp_hem:.3f} & {macro_f1:.3f} & {none_f1:.3f} & {linkable_f1:.3f}")

# ── 4. TASK 4: Scope gate per-storyline attribution ───────────
print("\n=== Task 4: Scope gate attribution ===")

def is_hem(row, method):
    pl = str(row.get(f"{method}_label", "")).strip()
    psl = str(row.get(f"{method}_sl", "")).strip()
    pep = str(row.get(f"{method}_ep", "")).strip()
    pat = str(row.get(f"{method}_at", "")).strip()
    gl = str(row.get("gold_label", "")).strip()
    gsl = str(row.get("gold_storyline_id", "")).strip()
    gep = str(row.get("gold_episode_id", "")).strip()
    gat = str(row.get("gold_atomic_id", "")).strip()
    if pl != gl:
        return False
    if gl == "none":
        return True
    if gl == "storyline_only":
        return psl == gsl
    if gl == "episode_only":
        return psl == gsl and pep == gep
    if gl == "atomic_exact":
        return psl == gsl and pep == gep and pat == gat
    return False

source_groups = {
    "SL24_CROWDSTRIKE_OUTAGE": "CrowdStrike",
    "SL23_VISION_PRO_ROLLOUT": "Vision Pro",
    "SL23_STARSHIP_FLIGHT_TESTS": "Starship",
    "SL24_EU_AI_ACT": "EU AI Act",
    "HARD_POOL": "Hard Pool",
}

merged["gahel_g_correct"] = merged.apply(lambda r: is_hem(r, "gahel_g"), axis=1)
merged["full_cards_correct"] = merged.apply(lambda r: is_hem(r, "full_cards_llm"), axis=1)

sg_rows = []
for sg_id, sg_label in source_groups.items():
    # Use the mutually exclusive source-group field. The overlapping hard-pool flag is not used here.
    subset = merged[merged["pool_storyline_id"] == sg_id]
    n = len(subset)
    if n == 0:
        continue
    fc_hem = float(subset["full_cards_correct"].mean())
    gg_hem = float(subset["gahel_g_correct"].mean())
    rescued = int(((~subset["full_cards_correct"]) & subset["gahel_g_correct"]).sum())
    harmed = int((subset["full_cards_correct"] & (~subset["gahel_g_correct"])).sum())
    net = rescued - harmed
    gold_none_n = int((subset["gold_label"] == "none").sum())
    none_rej = int(((subset["gold_label"] == "none") & (subset["gahel_g_label"] == "none")).sum())
    link_misrej = int(((subset["gold_label"] != "none") & (subset["gahel_g_label"] == "none")).sum())

    sg_rows.append({
        "source_group": sg_label, "N": n,
        "Full_HEM": round(fc_hem, 4), "GAHEL_G_HEM": round(gg_hem, 4),
        "rescued": rescued, "harmed": harmed, "net_gain": net,
        "gold_NONE_n": gold_none_n, "NONE_rejected": none_rej,
        "linkable_misrejected": link_misrej,
    })

sg_df = pd.DataFrame(sg_rows)
print(sg_df.to_string(index=False))
sg_df.to_csv(OUT / "scope_gate_per_storyline.csv", index=False)

with open(OUT / "scope_gate_per_storyline.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{table*}[t]\n\\centering\n")
    f.write("\\caption{Per-source-group scope-gate attribution on Expansion.}\n")
    f.write("\\label{tab:scope_gate_storyline}\n")
    f.write("\\small\n\\begin{tabular}{lrrrrrrrr}\n\\toprule\n")
    f.write("Source Group & $N$ & Full HEM & GA-HEL-G HEM & Rescued & Harmed & Net & NONE Rej. & Misrej. \\\\\n\\midrule\n")
    for _, r in sg_df.iterrows():
        f.write(f"{r['source_group']} & {r['N']} & {r['Full_HEM']:.3f} & {r['GAHEL_G_HEM']:.3f} & "
                f"{r['rescued']} & {r['harmed']} & {r['net_gain']:+d} & "
                f"{r['NONE_rejected']} & {r['linkable_misrejected']} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ── 4b. Error case selection ──
print("\n=== Error case selection ===")

error_cases_by_type = defaultdict(list)
for _, row in merged.iterrows():
    gl = str(row.get("gold_label", "")).strip()
    pl = str(row.get("gahel_g_label", "")).strip()
    fc = row.get("gahel_g_correct", False)
    full_c = row.get("full_cards_correct", False)
    if fc:
        continue  # skip correct cases

    # Classify
    if gl == "none" and pl != "none":
        error_cases_by_type["missed_rejection"].append(row)
    elif gl != "none" and pl == "none":
        error_cases_by_type["false_rejection"].append(row)
    elif gl == pl:
        error_cases_by_type["sibling_path_error"].append(row)
    elif gl != "none" and pl != "none":
        levels = {"none": 0, "storyline_only": 1, "episode_only": 2, "atomic_exact": 3}
        glvl = levels.get(gl, -1)
        plvl = levels.get(pl, -1)
        if plvl > glvl:
            error_cases_by_type["over_descending"].append(row)
        elif plvl < glvl:
            error_cases_by_type["under_descending"].append(row)

# Add retrieval-LLM complement cases
for _, row in merged.iterrows():
    if not row.get("gahel_g_correct") and not row.get("full_cards_correct"):
        # Check if cross_encoder was correct
        if is_hem(row, "cross_encoder"):
            error_cases_by_type["retrieval_complement"].append(row)

print("Error case counts by type:")
for etype in ["missed_rejection", "false_rejection", "over_descending", "under_descending",
               "sibling_path_error", "retrieval_complement"]:
    print(f"  {etype}: {len(error_cases_by_type[etype])}")

# Select 1 per type for representative cases
selected = []
for etype in ["missed_rejection", "false_rejection", "over_descending", "under_descending",
               "sibling_path_error"]:
    cases = error_cases_by_type.get(etype, [])
    if cases:
        row = cases[0]  # take first
        selected.append({
            "error_type": etype,
            "candidate_id": str(row.get("clean_gold_candidate_id", "")),
            "gold_label": str(row.get("gold_label", "")),
            "gahel_g_pred": str(row.get("gahel_g_label", "")),
            "full_pred": str(row.get("full_cards_llm_label", "")),
            "source_group": str(row.get("pool_storyline_id", "")),
        })

case_df = pd.DataFrame(selected)
case_df.to_csv(OUT / "error_cases_selected.csv", index=False)
print(f"Selected {len(selected)} representative error cases")

# Faithful paraphrases are manually verified against these selected IDs and stored
# in error_cases_verified.csv / error_cases.tex in the release package.

# ── 5. Manifest ──
print("\n=== Generating manifest ===")
entries = []
for f in sorted(OUT.iterdir()):
    if f.is_file():
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        entries.append(f"{sha}  {f.name}")
        print(f"  {sha[:16]} {f.name}")
with open(MAN / "pipeline_manifest.sha256", "w") as f:
    f.write("\n".join(entries) + "\n")

# Summary
print(f"\n{'='*60}")
print("FINAL SUMMARY")
print(f"{'='*60}")
print(f"Hierarchical CE thresholds: tau_sl={tau_sl_frozen:.4f}, tau_ep={tau_ep_frozen:.4f}, tau_at={tau_at_frozen:.4f}")
print(f"Pilot HEM: {best_hem:.4f}")
print(f"Expansion HEM: {exp_hem:.4f}")
print(f"Disagreement categories: scope={scope_pairs}, depth={depth_pairs}, path={path_pairs}, eligibility={eligibility_conflicts}")
print(f"Error cases: {len(selected)} selected")
print(f"\nAll outputs: {OUT}/")
print("Pipeline complete.")
