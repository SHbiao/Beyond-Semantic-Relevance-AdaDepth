# GA-HEL-R Frozen Negative-Transfer Report

## Executive summary

- GA-HEL-R-Full HEM: **0.423**.
- Full Cards HEM: **0.441**.
- GA-HEL-G HEM: **0.443**.
- Delta versus Full Cards: **-0.018**, 95% CI [-0.034, -0.002], Holm-adjusted McNemar p=0.09808.
- Non-inferiority versus Full Cards at margin 0.02: **False**.
- Selective operating points are exploratory coverage-risk analyses, not full-coverage improvements.
- Hierarchy violations: **0**.
- Success grade: **C**.

## Manuscript positioning

GA-HEL-R is retained as a frozen exploratory negative-transfer result. It must not be presented as a main method, a replacement for Full Cards or GA-HEL-G, or an improvement in full-coverage performance. The supported conclusion is: a Pilot-trained expert router did not transfer reliably to held-out storylines despite substantial oracle complementarity among frozen experts.

The paired bootstrap interval versus Full Cards suggests a negative HEM difference, while the Holm-adjusted McNemar comparison does not reject equality at the corrected significance level. These statements are not equivalent to non-inferiority: the preregistered 0.02 non-inferiority criterion was not met. No GA-HEL-R-v2 or Expansion-guided optimization is permitted.

## Freeze integrity

Pilot-only development freeze: `E:\blue_bird\download_data\gahel_release\artifacts\gahel_r_freeze\gahel_r_method_freeze_v1.0.json`. Expansion predictions for all 650 candidates were generated before this script read Expansion Gold.

## Frozen Expansion results

| method        |   coverage |   review_rate | full_set_HEM       |   auto_HEM |   assignment_macro_f1 |   none_f1 |   hard_pool_HEM |   hierarchy_violations |   error_capture_rate |   capture_missed_rejection |   capture_false_rejection |   capture_over_descending |   capture_under_descending |   capture_sibling_path_error |
|:--------------|-----------:|--------------:|:-------------------|-----------:|----------------------:|----------:|----------------:|-----------------------:|---------------------:|---------------------------:|--------------------------:|--------------------------:|---------------------------:|-----------------------------:|
| GA-HEL-R-Full |   1        |      0        | 0.4225352112676056 |   0.422535 |              0.399687 |  0.534247 |        0.541284 |                      0 |             0        |                   0        |                       0   |                  0        |                     0      |                     0        |
| GA-HEL-R (Pilot target 100%) |   1        |      0        | N/A                |   0.422535 |              0.399687 |  0.534247 |        0.541284 |                      0 |             0        |                   0        |                       0   |                  0        |                     0      |                     0        |
| GA-HEL-R (Pilot target 90%)  |   0.758551 |      0.241449 | N/A                |   0.488064 |              0.455294 |  0.678261 |        0.692308 |                      0 |             0.310469 |                   0.487805 |                       0   |                  0.277174 |                     0.1875 |                     0.387097 |
| GA-HEL-R (Pilot target 80%)  |   0.710262 |      0.289738 | N/A                |   0.492918 |              0.454402 |  0.709091 |        0.722222 |                      0 |             0.357401 |                   0.560976 |                       0.2 |                  0.282609 |                     0.3125 |                     0.580645 |
| GA-HEL-R (Pilot target 70%)  |   0.615694 |      0.384306 | N/A                |   0.509804 |              0.469631 |  0.72381  |        0.727273 |                      0 |             0.462094 |                   0.609756 |                       0.2 |                  0.423913 |                     0.3125 |                     0.612903 |

## Statistical tests

| comparison                     | metric   |      delta |   ci95_lower |   ci95_upper |   wins |   losses |   mcnemar_raw_p |   mcnemar_holm_p |
|:-------------------------------|:---------|-----------:|-------------:|-------------:|-------:|---------:|----------------:|-----------------:|
| GA-HEL-R-Full vs Full Cards    | HEM      | -0.0181087 |   -0.0342052 |  -0.00201207 |      4 |       13 |     0.0490417   |      0.0980835   |
| GA-HEL-R-Full vs GA-HEL-G      | HEM      | -0.0201207 |   -0.0362173 |  -0.00603622 |      2 |       12 |     0.0129395   |      0.0388184   |
| GA-HEL-R-Full vs GA-HEL-S      | HEM      |  0.0160966 |   -0.0181087 |   0.0503018  |     40 |       32 |     0.409579    |      0.409579    |
| GA-HEL-R-Full vs Cross-encoder | HEM      |  0.17505   |    0.124748  |   0.225402   |    134 |       47 |     7.00808e-11 |      2.80323e-10 |

Selective labels refer to Pilot-frozen coverage targets; actual Expansion coverage is reported in the table. At the Pilot target 80% and 70% operating points, actual Expansion coverage was 71.0% and 61.6%, respectively. REVIEW is never counted as correct.

## Limits

The router is a lightweight, Pilot-trained evidence layer over frozen experts. It was evaluated once on the frozen Expansion Gold. Review cases are not assumed correct, original LLM cost telemetry is unavailable, and this negative transfer result is not evidence for a deployable cross-storyline router.

## Reproduction and freeze policy

The scripts below document the original frozen workflow:

1. `python code/gahel_r/develop_and_freeze_gahel_r.py --repo-root .`
2. `python code/gahel_r/evaluate_frozen_gahel_r.py --repo-root .`

They must not be rerun or used to create a GA-HEL-R-v2 for the reported
Expansion result. The archived outputs, frozen-model manifest, and delivery
hash registry are the citable record for this one-shot evaluation.

## Files

- `results/gahel_r/table_gahel_r_final.csv`
- `results/gahel_r/table_full_comparison.csv`
- `results/gahel_r/statistical_tests.csv`
- `reports/gahel_r/03_statistical_analysis.md`
- `reports/gahel_r/04_runtime_cost_analysis.md`
- `reports/gahel_r/05_error_and_expert_attribution.md`
- `reports/gahel_r/06_manuscript_revision_patch.md`

## Delivery integrity

- Delivery status: `FINAL_PAPER_ANALYSIS_FROZEN`.
- SHA-256 registry: `results/gahel_r/gahel_r_delivery_file_hashes.csv`.
- Delivery manifest: `results/gahel_r/gahel_r_delivery_manifest.json`.
- Unit tests: `python -m unittest tests.test_gahel_r -v` (passed before delivery freeze).
- The editable architecture source is `figures/gahel_r/gahel_r_system.drawio`; PNG/PDF exports are co-located.
