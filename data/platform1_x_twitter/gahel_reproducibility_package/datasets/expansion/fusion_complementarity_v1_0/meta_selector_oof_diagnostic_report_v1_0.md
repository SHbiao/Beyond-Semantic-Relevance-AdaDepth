# Fusion Meta-selector OOF Diagnostic v1.0

Five-fold out-of-fold logistic meta-selector on the 497 Expansion development labels. Features exclude Gold provenance, Storyline source, Hard Pool flags, and annotation metadata. This is a development diagnostic, not an independent test result.

| diagnostic                      |   n |      HEM |   gain_vs_gahel_g |   gain_vs_full_cards |   selected_bm25_n |   selected_bge_n |   selected_cross_encoder_n |   selected_full_cards_llm_n |   selected_gahel_s_n |   selected_gahel_g_n |
|:--------------------------------|----:|---------:|------------------:|---------------------:|------------------:|-----------------:|---------------------------:|----------------------------:|---------------------:|---------------------:|
| five_fold_oof_logistic_selector | 497 | 0.410463 |         -0.032193 |            -0.030181 |               112 |               82 |                         75 |                          44 |                  130 |                   54 |
| base_bm25                       | 497 | 0.160966 |         -0.28169  |            -0.279678 |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
| base_bge                        | 497 | 0.235412 |         -0.207243 |            -0.205231 |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
| base_cross_encoder              | 497 | 0.247485 |         -0.195171 |            -0.193159 |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
| base_full_cards_llm             | 497 | 0.440644 |         -0.002012 |             0        |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
| base_gahel_s                    | 497 | 0.406439 |         -0.036217 |            -0.034205 |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
| base_gahel_g                    | 497 | 0.442656 |          0        |             0.002012 |               nan |              nan |                        nan |                         nan |                  nan |                  nan |
