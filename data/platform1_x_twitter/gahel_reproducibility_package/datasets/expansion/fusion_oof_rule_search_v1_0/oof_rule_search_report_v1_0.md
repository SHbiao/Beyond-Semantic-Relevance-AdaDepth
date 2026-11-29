# Fusion OOF Rule Search v1.0

Each fold selects at most one positive-net-gain rule using only the other four folds, then applies it to the held-out fold. This is a development diagnostic, not an independent test.

## Summary

| diagnostic               |   n |      HEM |   gahel_g_HEM |   gain_vs_gahel_g |   folds_non_decreasing_n |   total_test_rescued_n |   total_test_harmed_n |   net_gain_n |
|:-------------------------|----:|---------:|--------------:|------------------:|-------------------------:|-----------------------:|----------------------:|-------------:|
| single_rule_per_fold_oof | 497 | 0.434608 |      0.442656 |         -0.008048 |                        3 |                      7 |                    11 |           -4 |

## Fold Details

|   fold | chosen_rule                                    | selected_method   |   train_covered_n |   train_rescued_n |   train_harmed_n |   train_net_gain_n |   test_covered_n |   test_rescued_n |   test_harmed_n |   test_net_gain_n |   test_HEM_after_rule |   test_gahel_g_HEM |
|-------:|:-----------------------------------------------|:------------------|------------------:|------------------:|-----------------:|-------------------:|-----------------:|-----------------:|----------------:|------------------:|----------------------:|-------------------:|
|      1 | backoff_g_atomic_s_parent_vote_le3_margin_p25  | gahel_s           |                10 |                 1 |                0 |                  1 |                2 |                1 |               0 |                 1 |              0.46     |           0.45     |
|      2 | NO_OP_GAHEL_G                                  | gahel_g           |                 0 |                 0 |                0 |                  0 |                0 |                0 |               0 |                 0 |              0.52     |           0.52     |
|      3 | backoff_g_atomic_s_parent_vote_le3_margin_p50  | gahel_s           |                30 |                10 |                6 |                  4 |                9 |                2 |               2 |                 0 |              0.444444 |           0.444444 |
|      4 | backoff_g_atomic_s_parent_vote_le3_margin_p50  | gahel_s           |                33 |                11 |                5 |                  6 |                6 |                1 |               3 |                -2 |              0.363636 |           0.383838 |
|      5 | backoff_g_atomic_s_parent_low_cross_margin_p75 | gahel_s           |                40 |                15 |                9 |                  6 |               20 |                3 |               6 |                -3 |              0.383838 |           0.414141 |