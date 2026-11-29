# GA-HEL-R Manuscript Revision Patch

No LaTeX manuscript source is present in this repository. This file specifies the only supported manuscript positioning for the frozen GA-HEL-R result.

## Editorial decision

GA-HEL-R is a frozen exploratory negative-transfer result. It must not be promoted to a main method, used in the paper title or abstract, added to the contribution list, merged into the main framework figure, inserted into the main baseline table, or presented as a replacement for Full Cards or GA-HEL-G. Do not develop GA-HEL-R-v2 or tune it on Expansion results.

The result supports the following claim only:

> A Pilot-trained expert router did not transfer reliably to held-out storylines, despite substantial oracle complementarity among the frozen experts.

## Placement

Place the following short subsection immediately after the existing **Exploratory expert complementarity** subsection. Use the heading:

### Pilot-trained evidence-aware routing

Keep the standalone GA-HEL-R table in an exploratory subsection, appendix, or supplementary material. Do not mix it with the paper's main baseline ranking table.

## Ready-to-insert results text

To examine whether the oracle complementarity could be converted into an executable system without using Expansion Gold, we developed GA-HEL-R exclusively on Pilot data. The router estimated the correctness of the six frozen experts using prediction agreement, hierarchy-depth conflicts, retrieval margins, and other deployable non-Gold signals. The complete router configuration, feature order, thresholds, and model artifacts were frozen before the Expansion labels were accessed.

On the frozen Expansion set, GA-HEL-R-Full obtained 0.423 HEM, below Full Cards at 0.441 and GA-HEL-G at 0.443. The paired HEM difference relative to Full Cards was -0.018, with a 95% bootstrap confidence interval of [-0.034, -0.002]. The bootstrap interval suggested a negative HEM difference, whereas the Holm-adjusted McNemar comparison did not reject equality at the corrected significance level. Importantly, the preregistered non-inferiority criterion with a margin of 0.02 was not met. We therefore do not treat GA-HEL-R as an improved full-coverage method.

Selective operation was more promising but involved a clear coverage-risk trade-off. At 71.0% automatic coverage, the accepted subset reached 0.493 HEM; at 61.6% coverage, it reached 0.510 HEM. REVIEW outputs were not counted as correct. These results indicate that disagreement and confidence signals can identify some difficult cases, but they are insufficient to realize the 0.614 oracle ceiling across held-out storylines. The negative transfer result strengthens the conclusion that future routing should incorporate explicit action, participant, temporal, and sibling-discrimination evidence rather than relying primarily on output-level agreement.

## Table guidance

Use the title:

> Exploratory Results of the Pilot-Trained GA-HEL-R on the Frozen Expansion Set

Selective operating points must be named by their Pilot-frozen target, not as Expansion coverage guarantees:

- `GA-HEL-R (Pilot target 90%)`
- `GA-HEL-R (Pilot target 80%)`
- `GA-HEL-R (Pilot target 70%)`

Always report actual Expansion coverage beside the operating point. In particular, the Pilot target 80% mode reached 71.0% coverage and the Pilot target 70% mode reached 61.6% coverage on Expansion.

## Prohibited claims

Do not write any of the following:

- GA-HEL-R preserves or improves full-coverage performance.
- GA-HEL-R is equivalent or non-inferior to Full Cards.
- The oracle ceiling is executable performance.
- The selective router achieved its nominal Pilot target coverage on Expansion.
- GA-HEL-R is a main contribution or a replacement for GA-HEL-G.

## Limitation statement

The router was developed on the 200-post Pilot and evaluated once on the frozen Expansion set. It is a lightweight deployment layer over fixed experts, not a new deep architecture. Its calibration and routing behavior require replication on additional independently annotated storylines using explicit event-evidence features.
