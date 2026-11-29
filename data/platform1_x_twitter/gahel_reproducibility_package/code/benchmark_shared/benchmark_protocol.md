# Baseline Protocol v0.1

Dataset: `pilot_gold_v1.0`.

Fixed versions:

- `event_card_version = v0.1-pilot`
- `policy_version = v0.4`
- random seed: `20260718`

Candidate representation keeps all 36 Atomic Event cards. Each candidate text concatenates:

1. Storyline name
2. Episode title
3. Match date and teams
4. Atomic Event canonical summary
5. Participants
6. Event time
7. Result state

Non-LLM baselines share the same decoding rule:

```text
top event score below learned threshold -> none
episode margin below learned threshold -> storyline_only
two high and close Atomic candidates -> multi_event
top Atomic score and margin pass thresholds -> atomic_exact
otherwise -> episode_only
```

Thresholds are selected by stratified five-fold cross validation. For each fold, thresholds are chosen only on the training split and evaluated on the held-out split. Reported metrics are computed from concatenated held-out predictions.

Main metrics:

- Hierarchical Exact Match
- Assignment-level Macro-F1 over Gold-supported labels: `atomic_exact`, `episode_only`, `storyline_only`, `multi_event`, `none`
- Episode Macro-F1 on samples whose Gold has a concrete Episode
- Atomic Recall@1 and Recall@3 on `atomic_exact` samples only
- NONE detection F1
- Hard Pool Hierarchical Exact Match

Do not report 36-class Atomic Macro-F1 for this Pilot because only 14/36 Atomic Events have `atomic_exact` positives.

