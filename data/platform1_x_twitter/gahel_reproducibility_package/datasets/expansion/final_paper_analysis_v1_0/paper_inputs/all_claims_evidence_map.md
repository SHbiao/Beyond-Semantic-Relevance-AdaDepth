# Claims Evidence Map

## Allowed In Abstract
- The task is a hierarchical event-linking problem with frozen Event Cards and an adjudicated Expansion evaluation set.
- GA-HEL-G matches the strongest Full Cards LLM baseline on Expansion HEM while maintaining hierarchy-valid outputs.
- Open-set/scope handling is important, but its Expansion gain is modest rather than decisive.

## Results-Only Claims
- GA-HEL-G is numerically higher than Full Cards on Expansion HEM by a very small margin.
- GA-HEL-G and GA-HEL-S have numerically higher NONE F1 than Full Cards on Expansion.
- Hard Pool HEM is numerically higher for GA-HEL-G than Full Cards on Expansion.

## Discussion / Exploratory Only
- All-six oracle indicates substantial complementarity.
- Retrieval models and GA-HEL-S provide complementary corrections, but strict OOF fusion did not improve over GA-HEL-G.
- GA-HEL-F should remain future work unless confirmed on a new labeled confirmation set.

## Numerically Higher Wording Only
- Use "numerically higher" for GA-HEL-G vs Full Cards HEM, NONE F1, and Hard Pool HEM on Expansion.

## Statistically Significant Wording
- Use only where Holm-adjusted p-values in `statistics/paired_bootstrap_results.csv` or `statistics/mcnemar_results.csv` support it. Do not infer significance from point estimates.

## Forbidden Strong Claims
- Do not claim GA-HEL-G significantly outperforms Full Cards on Expansion HEM.
- Do not claim Scope Gate substantially improves hard-case robustness on Expansion.
- Do not claim GA-HEL-F is a validated method.
- Do not claim the full Expansion set was independently double-annotated.
- Do not hide the low raw fine-grained dual-review agreement before adjudication.
