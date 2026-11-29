# Fusion Error Mode Decomposition v1.0

This diagnostic uses frozen Expansion Gold and frozen pre-Gold predictions. It does not select or freeze a fusion method.

## Retrieval Coverage

| retrieval_method   |   gahel_g_wrong_method_correct_n | method_correct_total_n   | method_unique_correct_n   | median_atomic_margin_when_rescue   | median_episode_margin_when_rescue   | p75_atomic_margin_when_rescue   |   same_exact_path_when_both_rescue_n |
|:-------------------|---------------------------------:|:-------------------------|:--------------------------|:-----------------------------------|:------------------------------------|:--------------------------------|-------------------------------------:|
| bge                |                               40 | 117                      | 3                         | 0.008594                           | 0.013292                            | 0.015789                        |                                  nan |
| cross_encoder      |                               42 | 123                      | 6                         | 0.234405                           | 0.333512                            | 0.585805                        |                                  nan |
| bm25               |                               28 | 80                       | 5                         | 1.543322                           | 2.21942                             | 4.438279                        |                                  nan |
| bge_and_cross      |                               34 |                          |                           |                                    |                                     |                                 |                                   34 |

## Retrieval Override Candidate Rules

| rule_name                            | selected_method   |   covered_n |   rescued_n |   harmed_n |   net_gain_n |   switch_precision |   harm_rate |   covered_gahel_g_HEM |   covered_selected_HEM |   unchanged_correct_n |   unchanged_wrong_n |
|:-------------------------------------|:------------------|------------:|------------:|-----------:|-------------:|-------------------:|------------:|----------------------:|-----------------------:|----------------------:|--------------------:|
| cross_bge_same_signature             | cross_encoder     |         323 |          34 |         93 |          -59 |           0.105263 |    0.287926 |              0.482972 |               0.30031  |                    63 |                 133 |
| cross_bge_same_signature_and_g_diff  | cross_encoder     |         222 |          34 |         93 |          -59 |           0.153153 |    0.418919 |              0.418919 |               0.153153 |                     0 |                  95 |
| cross_bge_same_signature_high_margin | cross_encoder     |          52 |           0 |         12 |          -12 |           0        |    0.230769 |              0.442308 |               0.211538 |                    11 |                  29 |
| cross_bge_same_parent_episode        | cross_encoder     |          91 |           2 |         12 |          -10 |           0.021978 |    0.131868 |              0.417582 |               0.307692 |                    26 |                  51 |
| bge_none_cross_none_g_linkable       | bge               |         199 |          33 |         85 |          -52 |           0.165829 |    0.427136 |              0.427136 |               0.165829 |                     0 |                  81 |

## GA-HEL-S Backoff Patterns

| pattern                      |   n |   gahel_g_correct_n |   gahel_s_correct_n |   gold_atomic_n |   gold_episode_n |   gold_storyline_n |   gold_none_n |
|:-----------------------------|----:|--------------------:|--------------------:|----------------:|-----------------:|-------------------:|--------------:|
| gahel_s_rescues_gahel_g      |  31 |                   0 |                  31 |               4 |               26 |                  1 |             0 |
| gahel_s_unique_correct       |  30 |                   0 |                  30 |               4 |               26 |                  0 |             0 |
| g_atomic_s_parent_episode    |  71 |                  20 |                  22 |              23 |               25 |                 11 |            12 |
| g_episode_s_parent_storyline |  10 |                   3 |                   1 |               2 |                5 |                  1 |             2 |

## Backoff Candidate Rules

| rule_name                                   | selected_method   |   covered_n |   rescued_n |   harmed_n |   net_gain_n |   switch_precision |   harm_rate |   covered_gahel_g_HEM |   covered_selected_HEM |   unchanged_correct_n |   unchanged_wrong_n |
|:--------------------------------------------|:------------------|------------:|------------:|-----------:|-------------:|-------------------:|------------:|----------------------:|-----------------------:|----------------------:|--------------------:|
| backoff_atomic_to_gahel_s_parent_episode    | gahel_s           |          71 |          22 |         20 |            2 |           0.309859 |    0.28169  |              0.28169  |               0.309859 |                     0 |                  29 |
| backoff_episode_to_gahel_s_parent_storyline | gahel_s           |          10 |           1 |          3 |           -2 |           0.1      |    0.3      |              0.3      |               0.1      |                     0 |                   6 |
| backoff_atomic_to_any_gahel_s_episode       | gahel_s           |          79 |          23 |         21 |            2 |           0.291139 |    0.265823 |              0.265823 |               0.291139 |                     0 |                  35 |

## Harm Matrix

| rule_name                       | selected_method   |   covered_n |   rescued_n |   harmed_n |   net_gain_n |   switch_precision |   harm_rate |   covered_gahel_g_HEM |   covered_selected_HEM |   unchanged_correct_n |   unchanged_wrong_n |
|:--------------------------------|:------------------|------------:|------------:|-----------:|-------------:|-------------------:|------------:|----------------------:|-----------------------:|----------------------:|--------------------:|
| always_switch_to_bm25           | bm25              |         497 |          28 |        168 |         -140 |           0.056338 |    0.338028 |              0.442656 |               0.160966 |                    52 |                 249 |
| always_switch_to_bge            | bge               |         497 |          40 |        143 |         -103 |           0.080483 |    0.287726 |              0.442656 |               0.235412 |                    77 |                 237 |
| always_switch_to_cross_encoder  | cross_encoder     |         497 |          42 |        139 |          -97 |           0.084507 |    0.279678 |              0.442656 |               0.247485 |                    81 |                 235 |
| always_switch_to_full_cards_llm | full_cards_llm    |         497 |           2 |          3 |           -1 |           0.004024 |    0.006036 |              0.442656 |               0.440644 |                   217 |                 275 |
| always_switch_to_gahel_s        | gahel_s           |         497 |          31 |         49 |          -18 |           0.062374 |    0.098592 |              0.442656 |               0.406439 |                   171 |                 246 |

## Reading

- A useful fusion rule must have positive net_gain_n and low harm_rate under OOF or confirmation testing.
- Retrieval margins are available from frozen structured outputs for BM25, BGE, and Cross-encoder.
- Rules shown here are diagnostics only; thresholds are not selected for deployment in this file.
