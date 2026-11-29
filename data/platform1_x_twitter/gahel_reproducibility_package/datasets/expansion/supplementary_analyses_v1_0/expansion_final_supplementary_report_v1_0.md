# Expansion Final Supplementary Analyses v1.0

This analysis reads frozen Expansion Gold v1.0 and frozen blind predictions v1.0 only. No labels, prompts, thresholds, predictions, Event Cards, or methods were modified.

## Paired Bootstrap

| split          | metric              | method_a   | method_b       |   n |   method_a_value |   method_b_value |   diff_a_minus_b |   bootstrap_ci_low |   bootstrap_ci_high |   bootstrap_p_two_sided_approx |   bootstrap_repetitions |   bootstrap_seed |
|:---------------|:--------------------|:-----------|:---------------|----:|-----------------:|-----------------:|-----------------:|-------------------:|--------------------:|-------------------------------:|------------------------:|-----------------:|
| full_expansion | HEM                 | gahel_g    | full_cards_llm | 497 |         0.442656 |         0.440644 |         0.002012 |          -0.006036 |            0.012072 |                         0.8114 |                   10000 |       2026072301 |
| full_expansion | assignment_macro_f1 | gahel_g    | full_cards_llm | 497 |         0.424288 |         0.429534 |        -0.005246 |          -0.031014 |            0.015113 |                         0.723  |                   10000 |       2026072301 |
| full_expansion | none_f1             | gahel_g    | full_cards_llm | 497 |         0.629032 |         0.615385 |         0.013648 |          -0.027312 |            0.060068 |                         0.5604 |                   10000 |       2026072301 |
| hard_pool      | hard_HEM            | gahel_g    | full_cards_llm | 109 |         0.541284 |         0.513761 |         0.027523 |           0        |            0.06422  |                         0.092  |                   10000 |       2026072301 |
| full_expansion | none_f1             | gahel_s    | full_cards_llm | 497 |         0.629032 |         0.615385 |         0.013648 |          -0.027073 |            0.062807 |                         0.5418 |                   10000 |       2026072301 |
| full_expansion | HEM                 | gahel_s    | full_cards_llm | 497 |         0.406439 |         0.440644 |        -0.034205 |          -0.070423 |            0.002012 |                         0.0732 |                   10000 |       2026072301 |
| audited_subset | HEM                 | gahel_g    | full_cards_llm | 200 |         0.44     |         0.44     |         0        |          -0.015    |            0.015    |                         1      |                   10000 |       2026072301 |
| audited_subset | HEM                 | gahel_s    | full_cards_llm | 200 |         0.385    |         0.44     |        -0.055    |          -0.11     |            0        |                         0.052  |                   10000 |       2026072301 |

Interpretation note: bootstrap intervals are descriptive paired resampling intervals on the frozen Expansion set. They should not be used to tune methods or relabel samples.

## Structural Validity

| method         |   n |   non_core_label_count |   non_core_label_rate |   matrix_violation_count |   matrix_violation_rate |   invalid_path_count |   invalid_path_rate |   hierarchy_violation_count |   hierarchy_violation_rate | example_candidate_ids                                                                               |
|:---------------|----:|-----------------------:|----------------------:|-------------------------:|------------------------:|---------------------:|--------------------:|----------------------------:|---------------------------:|:----------------------------------------------------------------------------------------------------|
| bm25           | 497 |                      0 |              0        |                        0 |                0        |                    0 |                   0 |                           0 |                          0 |                                                                                                     |
| bge            | 497 |                      0 |              0        |                        0 |                0        |                    0 |                   0 |                           0 |                          0 |                                                                                                     |
| cross_encoder  | 497 |                      0 |              0        |                        0 |                0        |                    0 |                   0 |                           0 |                          0 |                                                                                                     |
| full_cards_llm | 497 |                      0 |              0        |                        0 |                0        |                    0 |                   0 |                           0 |                          0 |                                                                                                     |
| gahel_s        | 497 |                     23 |              0.046278 |                       23 |                0.046278 |                    0 |                   0 |                           0 |                          0 | ECGQ_0031|ECGQ_0054|ECGQ_0063|ECGQ_0078|ECGQ_0094|ECGQ_0133|ECGQ_0137|ECGQ_0172|ECGQ_0183|ECGQ_0185 |
| gahel_g        | 497 |                      0 |              0        |                        0 |                0        |                    0 |                   0 |                           0 |                          0 |                                                                                                     |

## Full vs Audited Sensitivity

| method         |   full_HEM |   audited_HEM |   HEM_delta_audited_minus_full |   full_assignment_macro_f1 |   audited_assignment_macro_f1 |   full_none_f1 |   audited_none_f1 |
|:---------------|-----------:|--------------:|-------------------------------:|---------------------------:|------------------------------:|---------------:|------------------:|
| bm25           |     0.161  |         0.19  |                         0.029  |                     0.1843 |                        0.2245 |         0.2749 |            0.2767 |
| bge            |     0.2354 |         0.285 |                         0.0496 |                     0.1989 |                        0.2447 |         0.3707 |            0.4353 |
| cross_encoder  |     0.2475 |         0.32  |                         0.0725 |                     0.2456 |                        0.2794 |         0.3978 |            0.4645 |
| full_cards_llm |     0.4406 |         0.44  |                        -0.0006 |                     0.4295 |                        0.418  |         0.6154 |            0.5357 |
| gahel_s        |     0.4064 |         0.385 |                        -0.0214 |                     0.4177 |                        0.3858 |         0.629  |            0.5517 |
| gahel_g        |     0.4427 |         0.44  |                        -0.0027 |                     0.4243 |                        0.4126 |         0.629  |            0.5517 |

## Storyline-Wise Breakdown

| pool_storyline_id          | method         |   n |      HEM |   assignment_macro_f1 |   none_f1 |   gold_none_n |   gold_atomic_n |   gold_episode_n |   gold_storyline_n |
|:---------------------------|:---------------|----:|---------:|----------------------:|----------:|--------------:|----------------:|-----------------:|-------------------:|
| HARD_POOL                  | bm25           | 100 | 0.39     |              0.210389 |  0.644628 |            63 |               3 |               23 |                 11 |
| HARD_POOL                  | bge            | 100 | 0.62     |              0.201299 |  0.805195 |            63 |               3 |               23 |                 11 |
| HARD_POOL                  | cross_encoder  | 100 | 0.63     |              0.323818 |  0.830986 |            63 |               3 |               23 |                 11 |
| HARD_POOL                  | full_cards_llm | 100 | 0.5      |              0.397658 |  0.714286 |            63 |               3 |               23 |                 11 |
| HARD_POOL                  | gahel_s        | 100 | 0.49     |              0.363952 |  0.752475 |            63 |               3 |               23 |                 11 |
| HARD_POOL                  | gahel_g        | 100 | 0.53     |              0.414121 |  0.752475 |            63 |               3 |               23 |                 11 |
| SL23_STARSHIP_FLIGHT_TESTS | bm25           |  95 | 0.094737 |              0.187646 |  0.173913 |             6 |              41 |               27 |                 21 |
| SL23_STARSHIP_FLIGHT_TESTS | bge            |  95 | 0.115789 |              0.153749 |  0.133333 |             6 |              41 |               27 |                 21 |
| SL23_STARSHIP_FLIGHT_TESTS | cross_encoder  |  95 | 0.157895 |              0.224317 |  0.178571 |             6 |              41 |               27 |                 21 |
| SL23_STARSHIP_FLIGHT_TESTS | full_cards_llm |  95 | 0.473684 |              0.291667 |  0        |             6 |              41 |               27 |                 21 |
| SL23_STARSHIP_FLIGHT_TESTS | gahel_s        |  95 | 0.389474 |              0.251685 |  0        |             6 |              41 |               27 |                 21 |
| SL23_STARSHIP_FLIGHT_TESTS | gahel_g        |  95 | 0.463158 |              0.270833 |  0        |             6 |              41 |               27 |                 21 |
| SL23_VISION_PRO_ROLLOUT    | bm25           | 112 | 0.080357 |              0.096798 |  0.151899 |             9 |              45 |               49 |                  9 |
| SL23_VISION_PRO_ROLLOUT    | bge            | 112 | 0.196429 |              0.136667 |  0.2      |             9 |              45 |               49 |                  9 |
| SL23_VISION_PRO_ROLLOUT    | cross_encoder  | 112 | 0.169643 |              0.121751 |  0.197531 |             9 |              45 |               49 |                  9 |
| SL23_VISION_PRO_ROLLOUT    | full_cards_llm | 112 | 0.446429 |              0.269261 |  0.2      |             9 |              45 |               49 |                  9 |
| SL23_VISION_PRO_ROLLOUT    | gahel_s        | 112 | 0.446429 |              0.291861 |  0.166667 |             9 |              45 |               49 |                  9 |
| SL23_VISION_PRO_ROLLOUT    | gahel_g        | 112 | 0.4375   |              0.259484 |  0.166667 |             9 |              45 |               49 |                  9 |
| SL24_CROWDSTRIKE_OUTAGE    | bm25           | 115 | 0.069565 |              0.111111 |  0        |             0 |              13 |              102 |                  0 |
| SL24_CROWDSTRIKE_OUTAGE    | bge            | 115 | 0.078261 |              0.097569 |  0        |             0 |              13 |              102 |                  0 |
| SL24_CROWDSTRIKE_OUTAGE    | cross_encoder  | 115 | 0.052174 |              0.059307 |  0        |             0 |              13 |              102 |                  0 |
| SL24_CROWDSTRIKE_OUTAGE    | full_cards_llm | 115 | 0.373913 |              0.242346 |  0        |             0 |              13 |              102 |                  0 |
| SL24_CROWDSTRIKE_OUTAGE    | gahel_s        | 115 | 0.278261 |              0.170108 |  0        |             0 |              13 |              102 |                  0 |
| SL24_CROWDSTRIKE_OUTAGE    | gahel_g        | 115 | 0.373913 |              0.242346 |  0        |             0 |              13 |              102 |                  0 |
| SL24_EU_AI_ACT             | bm25           |  75 | 0.2      |              0.195455 |  0        |             2 |              28 |               38 |                  7 |
| SL24_EU_AI_ACT             | bge            |  75 | 0.173333 |              0.113333 |  0        |             2 |              28 |               38 |                  7 |
| SL24_EU_AI_ACT             | cross_encoder  |  75 | 0.266667 |              0.211538 |  0        |             2 |              28 |               38 |                  7 |
| SL24_EU_AI_ACT             | full_cards_llm |  75 | 0.413333 |              0.212586 |  0        |             2 |              28 |               38 |                  7 |
| SL24_EU_AI_ACT             | gahel_s        |  75 | 0.453333 |              0.238352 |  0        |             2 |              28 |               38 |                  7 |
| SL24_EU_AI_ACT             | gahel_g        |  75 | 0.413333 |              0.212586 |  0        |             2 |              28 |               38 |                  7 |

## Claim Boundary

- GA-HEL-G should be described as matching Full Cards on Expansion exact matching while improving NONE F1 and Hard Pool HEM slightly.
- The strong Pilot claim that scope gating substantially improves hard-case robustness should be restricted to Pilot; Expansion shows weaker transfer.
- GA-HEL-S remains useful as a structured decoder, but it does not outperform Full Cards or GA-HEL-G on Expansion HEM.
- Expansion annotation reliability must report the raw dual-review disagreement and expert adjudication rate; adjudicated Gold is a controlled evaluation resource, not evidence that independent fine-grained annotation is easy.
