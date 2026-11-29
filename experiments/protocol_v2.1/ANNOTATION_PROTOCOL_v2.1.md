# New Storyline Blind-Test Annotation & Evaluation Protocol (v2.1)

> **Purpose**: Independently evaluate evidence-supported stopping depth (`Episode` vs `Atomic`) on **brand-new, unseen Storylines** never used during GA-HEL development (`arXiv:2611.16194`) or Phase-1 exploratory analysis.
> **Strict Audit Rule**: All Event Cards, Card-Level Incremental Assertions $\Delta(e,a)$, candidate queues, **Candidate Generator specifications & per-post proposals**, and frozen stopping-depth scores MUST be hashed (`SHA-256`) and locked **BEFORE** post-level Gold annotation begins. Annotators NEVER see model predictions or scores.

---

## Stage 1: Event Card Design & Pre-Gold Incremental Assertion Sheet

Before retrieving or inspecting candidate posts, define **2–3 brand-new Storylines** disjoint in topic, entities, and time window from the six prior Storylines (`SL22_QATAR`, `SL26_USA`, `SL24_CROWDSTRIKE_OUTAGE`, `SL23_VISION_PRO_ROLLOUT`, `SL23_STARSHIP_FLIGHT_TESTS`, `SL24_EU_AI_ACT`).

Each new Storyline should deliberately cover:
- Both **single-child Episodes** (`n_active_siblings = 0`) and **multi-child Episodes** (`n_active_siblings >= 1`);
- Low, medium, and high **pre-Gold Granularity Gap** pairs.

For every `(Episode e, Atomic Event a)` pair, domain experts independently complete `card_incremental_assertion_template.csv` **before seeing any posts**:
- `incremental_assertion` ($\Delta(e,a)$): one crisp, falsifiable sentence stating strictly what Atomic $a$ asserts *beyond* Parent Episode $e$;
- `disqualifying_parent_framing`: concrete description of posts mentioning keywords of $a$ that must remain at Parent $e$;
- `pre_gold_granularity_gap`: `low` / `medium` / `high` (assigned strictly pre-Gold).

---

## Stage 2: Candidate Generator Freeze & Prediction-Before-Gold Freeze

Because different upstream linkers select posts of different difficulty (directly altering HEM and rescuable error counts), the **Candidate Generator MUST be frozen alongside the stopping-depth scorers before Gold annotation**:

1. **Frozen Candidate Generator Record** (stored in `CANDIDATE_GENERATOR_FREEZE.json` before Gold):
   - Exact generator script + SHA-256;
   - Exact model identifier, weight revision/hash, tokenizer config hash, `dtype`, decoding config (`do_sample=False`, `temperature=0`, `max_new_tokens`), and system/user prompt SHA-256;
   - Exact frozen Event Card serialization order;
   - Complete per-post raw generator outputs (`candidate_generator_predictions.jsonl` + SHA-256), defining the exact fixed set of candidate-Atomic posts:
     $$\mathcal{C}_{\mathrm{atomic}} = \{ i : \hat\ell_{\mathrm{gen}}(p_i) = \texttt{atomic\_exact} \}.$$
2. **Frozen Stopping-Depth Scorers** (`frozen_scorer_v2.0.py` + `METHOD_FREEZE_v2.1.json`):
   - Execute all frozen scorers (`L_final_mean_raw`, `L_final_mean_cal` via 3 content-free null prompts, `Parent_YesNo_inv`, `Child_YesNo`, plus secondary comparators `Direct_AB` and `SymDiff_raw`) over $\mathcal{C}_{\mathrm{atomic}}$ on both frozen open-weight models (`Qwen2.5-7B-Instruct`, `Phi-4-mini-instruct`, with tokenizer/config hashes logged).
   - Hash all prediction and score files (`SHA-256`) and withhold them completely from annotators.

---

## Stage 3: Post-Level Model-Blind Annotation (`post_annotation_template.csv`)

Annotators receive ONLY `(post text, created_at, media_present, frozen Event Cards + Incremental Assertion Sheet)`.

1. **Eligibility & Scope**: `include` / `exclude`; if included, `none` vs registered Storyline.
2. **Episode Attachment**: Identify `storyline_id` and `episode_id` (or stop at `storyline_only`).
3. **Incremental Assertion Check**:
   - If the post's MAIN proposition explicitly asserts $\Delta(e, a)$ (and distinguishes $a$ from active siblings when `n_active_siblings >= 1`): assign `atomic_exact`, `supports_incremental_assertion = yes`, and copy the exact minimal supporting substring into `incremental_evidence_span`.
   - Otherwise: assign `episode_only`, `supports_incremental_assertion = no`, `incremental_evidence_span = NONE`, and record `parent_framing_cue`.

### IAA Reporting Standard (Corrected Scope)
Report **three separate reliability metrics** on independently double-annotated posts (never compare binary depth $\kappa$ directly against Paper 1's 4-class $\kappa = 0.472$):
1. **Four-class assignment-level agreement & Cohen's $\kappa$** (`atomic_exact`, `episode_only`, `storyline_only`, `none`) — schema-matched to Paper 1's 4-class $\kappa = 0.472$;
2. **Binary stopping-depth agreement & Cohen's $\kappa$** (`episode_only` vs `atomic_exact` among mutually assigned Episode/Atomic posts);
3. **Evidence-span agreement** (token-level F1 and exact/partial overlap on `incremental_evidence_span` among mutually assigned `atomic_exact` posts).

*Causality boundary*: Do **not** claim that the Incremental Assertion Sheet improves IAA over a no-sheet baseline unless a controlled A/B annotation split (same posts annotated independently with vs without $\Delta(e,a)$) is executed.

---

## Stage 4: Exact Reproducible Evaluation Formulas

Let $\mathcal{C}_{\mathrm{atomic}}$ be the fixed set of posts predicted as `atomic_exact` by the frozen Candidate Generator. For each post $i \in \mathcal{C}_{\mathrm{atomic}}$:
- $\mathrm{KeepOK}_i = \mathbb{I}[y_i = \texttt{atomic\_exact} \land \hat a_i = a_i]$;
- $\mathrm{OD}_i = \mathbb{I}[y_i = \texttt{episode\_only}]$ (all Episode-Gold posts over-descended to Atomic);
- $\mathrm{BackoffOK}_i = \mathbb{I}[y_i = \texttt{episode\_only} \land \hat e_i = e_i]$ (the subset of $\mathrm{OD}_i$ whose parent Episode is exact and immediately rescued by backing off one level).

Define the raw all-keep Over-descending count:
$$\mathrm{OD}_{\mathrm{raw}} = \sum_{i \in \mathcal{C}_{\mathrm{atomic}}} \mathrm{OD}_i.$$

### 1. Ranking Metrics (Threshold-Swept, Separating Ranking from Decision Calibration)
For a continuous score $s_i$ and error-budget fraction $q \in \{0.25, 0.50\}$, define the integer budget using **floor rounding**:
$$B_q = \left\lfloor q \cdot \mathrm{OD}_{\mathrm{raw}} \right\rfloor.$$

**Deterministic tie-handling rule**: Evaluate only the discrete threshold set $\mathcal{T} = \{+\infty\} \cup \{ s_i : i \in \mathcal{C}_{\mathrm{atomic}} \}$ under the keep indicator $k_i(t) = \mathbb{I}[s_i \ge t]$ (all posts tied at score $t$ are kept or backed off **together as an indivisible block**; no intra-tie ordering is allowed). Define:
$$\mathrm{Ret}(t) = \sum_{i \in \mathcal{C}_{\mathrm{atomic}}} k_i(t)\,\mathrm{KeepOK}_i, \qquad \mathrm{OD}(t) = \sum_{i \in \mathcal{C}_{\mathrm{atomic}}} k_i(t)\,\mathrm{OD}_i,$$
$$\mathrm{Ret@OD}_{q} = \max\left\{\, \mathrm{Ret}(t) : t \in \mathcal{T},\ \mathrm{OD}(t) \le B_q \,\right\}.$$
*(Note: $\mathrm{Ret@OD}_q$ is always well-defined because $t = +\infty$ yields $\mathrm{OD}(+\infty) = 0 \le B_q$ and $\mathrm{Ret}(+\infty) = 0$.)*

Also report **AllAUC** (pooled ROC-AUC on decisive items $\mathrm{KeepOK}_i = 1$ vs $\mathrm{BackoffOK}_i = 1$) and **InPairAUC** (pair-weighted concordance strictly within identical `(parent_episode, target_atomic)` card pairs).

### 2. Deployable Frozen-Decision Metric (Zero Post-Hoc Thresholding)
Report the **zero-threshold operating point** ($t = 0$, i.e., $k_i(0) = \mathbb{I}[s_i \ge 0]$):
- Zero-threshold **HEM** over the full blind test set $N$:
  $$\mathrm{HEM}(0) = \frac{\mathrm{BaseNonAtomicCorrect} + \mathrm{Ret}(0) + \sum_{i \in \mathcal{C}_{\mathrm{atomic}}} (1 - k_i(0))\,\mathrm{BackoffOK}_i}{N},$$
  compared directly against All-Keep (`Orig Generator`), `All-Backoff` ($t = +\infty$), and `Keep-vs-Backoff Oracle`.
- Zero-threshold $\mathrm{Ret}(0)$ and $\mathrm{OD}(0)$.

### 3. Implementation Sanity Check (Not an Empirical Hypothesis)
For any per-card-pair constant shift $s_i^{\mathrm{cal}} = s_i^{\mathrm{raw}} - c_{\mathrm{pair}(i)}$, assert mathematically in code:
$$\left|\mathrm{InPairAUC}(s^{\mathrm{cal}}) - \mathrm{InPairAUC}(s^{\mathrm{raw}})\right| < 10^{-12}.$$

### 4. Preregistered Hypotheses & Statistical Tests
- **H1**: `L_final_mean_cal` improves ranking (`Ret@OD_0.25`, `Ret@OD_0.50`, `AllAUC`) and/or deployable zero-threshold delivery (`HEM(0)`) over `L_final_mean_raw` on unseen Storylines.
- **H2**: `Parent_YesNo_inv` achieves higher `AllAUC`, `InPairAUC`, and `Ret@OD_q` than `Child_YesNo` on unseen Storylines.
- **H3**: Stratifying by pre-Gold `pre_gold_granularity_gap` (`low` / `medium` / `high`) and `n_active_siblings` (`0` vs `>=1`) characterizes where representation centering vs parent-scope rejection dominates.
- **Inference**: Paired 10,000-resample bootstrap 95% CIs (fixed seed `20261128`) + exact McNemar test on `HEM(0)` + paired bootstrap test on `AllAUC` and `Ret@OD_q`.
