# ESWA Comparative Baselines

## Status

These comparisons were specified and executed after the Expansion Gold freeze. Inference consumed the locked candidate queue and frozen Event Card v3.2, but Gold was read only by the evaluation step. They are supplementary post-Gold comparisons, not additions to the pre-Gold blind prediction snapshot.

## Full Expansion Results

| Method | N | HEM | Assignment Macro-F1 | NONE F1 | Linkable F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_open_set_llm | 497 | 0.3058 | 0.2651 | 0.3626 | 0.6656 |
| top_down_hierarchical_llm | 497 | 0.4085 | 0.3929 | 0.5507 | 0.9276 |
| retrieve_then_reason_llm | 497 | 0.328 | 0.3064 | 0.3986 | 0.745 |
| full_cards_hierarchy_validated | 497 | 0.4406 | 0.4295 | 0.6154 | 0.9487 |

## Reporting constraint

Do not describe these figures as blind Expansion evaluations. The frozen BM25, BGE-small, cross-encoder, Full Cards, GA-HEL-S, and GA-HEL-G outputs remain the primary pre-Gold comparison family.
