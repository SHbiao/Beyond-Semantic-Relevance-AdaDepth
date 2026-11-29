# Fusion Complementarity Analysis v1.0

Frozen Expansion Gold v1.0 and frozen pre-Gold predictions are used only for diagnostic complementarity analysis. No fusion rule is selected here.

## Oracle Upper Bounds

| oracle_set             | methods                                               |   n |   oracle_correct_n |   oracle_HEM |   gahel_g_correct_n |   gain_vs_gahel_g_n |   loss_vs_gahel_g_n |   oracle_HEM_gain_vs_gahel_g |
|:-----------------------|:------------------------------------------------------|----:|-------------------:|-------------:|--------------------:|--------------------:|--------------------:|-----------------------------:|
| gahel_g+full_cards_llm | gahel_g|full_cards_llm                                | 497 |                222 |     0.44668  |                 220 |                   2 |                   0 |                     0.004024 |
| gahel_g+cross_encoder  | gahel_g|cross_encoder                                 | 497 |                262 |     0.527163 |                 220 |                  42 |                   0 |                     0.084507 |
| gahel_g+bge            | gahel_g|bge                                           | 497 |                260 |     0.523139 |                 220 |                  40 |                   0 |                     0.080483 |
| gahel_g+bm25           | gahel_g|bm25                                          | 497 |                248 |     0.498994 |                 220 |                  28 |                   0 |                     0.056338 |
| gahel_g+gahel_s        | gahel_g|gahel_s                                       | 497 |                251 |     0.50503  |                 220 |                  31 |                   0 |                     0.062374 |
| llm_trio               | full_cards_llm|gahel_s|gahel_g                        | 497 |                253 |     0.509054 |                 220 |                  33 |                   0 |                     0.066398 |
| retrieval_trio         | bm25|bge|cross_encoder                                | 497 |                153 |     0.307847 |                 220 |                  53 |                   0 |                    -0.134809 |
| gahel_g+full+cross+bge | gahel_g|full_cards_llm|cross_encoder|bge              | 497 |                270 |     0.54326  |                 220 |                  50 |                   0 |                     0.100604 |
| all_six                | bm25|bge|cross_encoder|full_cards_llm|gahel_s|gahel_g | 497 |                305 |     0.613682 |                 220 |                  85 |                   0 |                     0.171026 |

## Unique Correct Counts

| method         |   correct_n |      HEM |   unique_correct_n |   gahel_g_wrong_method_correct_n |   method_wrong_gahel_g_correct_n |
|:---------------|------------:|---------:|-------------------:|---------------------------------:|---------------------------------:|
| bm25           |          80 | 0.160966 |                  5 |                               28 |                              168 |
| bge            |         117 | 0.235412 |                  3 |                               40 |                              143 |
| cross_encoder  |         123 | 0.247485 |                  6 |                               42 |                              139 |
| full_cards_llm |         219 | 0.440644 |                  2 |                                2 |                                3 |
| gahel_s        |         202 | 0.406439 |                 30 |                               31 |                               49 |
| gahel_g        |         220 | 0.442656 |                  0 |                                0 |                                0 |

## Agreement Patterns

| pattern                              |   n |   bm25_HEM |   bge_HEM |   cross_encoder_HEM |   full_cards_llm_HEM |   gahel_s_HEM |   gahel_g_HEM |   any_model_oracle_HEM |   gahel_g_full_oracle_HEM |
|:-------------------------------------|----:|-----------:|----------:|--------------------:|---------------------:|--------------:|--------------:|-----------------------:|--------------------------:|
| full_and_gahel_g_same_signature      | 490 |   0.157143 |  0.232653 |            0.244898 |             0.442857 |      0.406122 |      0.442857 |               0.612245 |                  0.442857 |
| full_and_gahel_g_different_signature |   7 |   0.428571 |  0.428571 |            0.428571 |             0.285714 |      0.428571 |      0.428571 |               0.714286 |                  0.714286 |
| gahel_g_and_gahel_s_same_signature   | 337 |   0.169139 |  0.252226 |            0.272997 |             0.504451 |      0.507418 |      0.507418 |               0.5727   |                  0.513353 |
| cross_and_bge_same_signature         | 323 |   0.195046 |  0.30031  |            0.30031  |             0.479876 |      0.448916 |      0.482972 |               0.656347 |                  0.489164 |
| gahel_g_predicts_none                |  44 |   0.636364 |  0.886364 |            0.863636 |             0.863636 |      0.886364 |      0.886364 |               0.931818 |                  0.931818 |
| gahel_g_predicts_linkable            | 453 |   0.11479  |  0.172185 |            0.187638 |             0.399558 |      0.359823 |      0.399558 |               0.582781 |                  0.399558 |
| all_llm_same_signature               | 330 |   0.163636 |  0.248485 |            0.269697 |             0.509091 |      0.509091 |      0.509091 |               0.569697 |                  0.509091 |
| max_signature_vote_count=2           |  69 |   0.072464 |  0.188406 |            0.173913 |             0.217391 |      0.188406 |      0.217391 |               0.666667 |                  0.217391 |
| max_signature_vote_count=3           | 245 |   0.097959 |  0.110204 |            0.130612 |             0.457143 |      0.4      |      0.457143 |               0.644898 |                  0.457143 |
| max_signature_vote_count=4           |  68 |   0.132353 |  0.220588 |            0.205882 |             0.426471 |      0.382353 |      0.411765 |               0.514706 |                  0.426471 |
| max_signature_vote_count=5           |  66 |   0.090909 |  0.393939 |            0.439394 |             0.409091 |      0.439394 |      0.439394 |               0.454545 |                  0.454545 |
| max_signature_vote_count=6           |  49 |   0.734694 |  0.734694 |            0.734694 |             0.734694 |      0.734694 |      0.734694 |               0.734694 |                  0.734694 |

## Candidate Selector Signals

| signal                                            | selected_method   |   n |   selected_method_HEM |   gahel_g_HEM_on_same_subset |   full_cards_HEM_on_same_subset |   oracle_all_six_HEM_on_same_subset |
|:--------------------------------------------------|:------------------|----:|----------------------:|-----------------------------:|--------------------------------:|------------------------------------:|
| accept_gahel_g_when_full_same                     | gahel_g           | 490 |              0.442857 |                     0.442857 |                        0.442857 |                            0.612245 |
| accept_full_when_full_gahel_g_same                | full_cards_llm    | 490 |              0.442857 |                     0.442857 |                        0.442857 |                            0.612245 |
| accept_gahel_g_when_gahel_s_same                  | gahel_g           | 337 |              0.507418 |                     0.507418 |                        0.504451 |                            0.5727   |
| accept_full_when_cross_bge_same_and_full_diff_g   | full_cards_llm    |   7 |              0.285714 |                     0.428571 |                        0.285714 |                            0.714286 |
| accept_cross_when_cross_bge_same_and_llm_disagree | cross_encoder     |   7 |              0.428571 |                     0.428571 |                        0.285714 |                            0.714286 |

## Practical Reading

- all-six Oracle HEM = 0.613682, gain over GA-HEL-G = 0.171026 (85 additional correct samples).
- GA-HEL-G + Full Cards Oracle HEM = 0.44668; GA-HEL-G + Cross Oracle HEM = 0.527163; GA-HEL-G + BGE Oracle HEM = 0.523139.
- If all-six Oracle is below 0.55, a +0.10 HEM gain is not realistic. If it is above 0.60, a fusion model is worth testing, but only on a separately labeled confirmation set.
