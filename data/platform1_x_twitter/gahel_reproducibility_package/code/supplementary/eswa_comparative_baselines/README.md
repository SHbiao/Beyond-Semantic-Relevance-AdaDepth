# ESWA Comparative Baselines

This directory defines four supplementary comparator configurations used for
the ESWA submission revision:

- `flat_open_set_llm`: one-shot flat open-set label and path prediction;
- `top_down_hierarchical_llm`: scope/storyline, Episode, then Atomic decisions;
- `retrieve_then_reason_llm`: retrieval-restricted LLM reasoning;
- `full_cards_hierarchy_validated`: deterministic hierarchy validation of the
  frozen Full Cards output.

These runs were executed after Expansion Gold had been frozen. They are
therefore labelled **post-Gold supplementary** throughout the manuscript and
must not be interpreted as a pre-Gold blind comparison or used to alter
GA-HEL, Event Cards, Gold, or annotation protocol.

## Reproduction

The text-dependent runner requires a lawful local rehydration of source posts,
the frozen Event Card registry, and a user-provided hosted-model credential.
It never reads Gold during prediction generation.

```bash
python run_eswa_comparative_baselines.py \
  --input <rehydrated_candidate_pool.csv> \
  --event-cards <event_card_v3_2_directory> \
  --output <output_directory>
```

After predictions have been generated, create aggregate reports with:

```bash
python summarize_eswa_comparative_baselines.py \
  --run-dir <output_directory> \
  --gold <frozen_expansion_gold.csv>
```

The released aggregate metrics and runtime report are copied to
`results/eswa_submission/`. Source post text, API credentials, and raw model
responses are deliberately excluded from the public release.
