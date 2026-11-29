# Fusion Summary

| method_or_oracle    |      HEM |   gain_vs_GA_HEL_G | type                   |
|:--------------------|---------:|-------------------:|:-----------------------|
| GA-HEL-G            | 0.442656 |           0        | base                   |
| GA-G + Full oracle  | 0.44668  |           0.004024 | oracle                 |
| GA-G + Cross oracle | 0.527163 |           0.084507 | oracle                 |
| GA-G + BGE oracle   | 0.523139 |           0.080483 | oracle                 |
| Four-expert oracle  | 0.54326  |           0.100604 | oracle                 |
| All-six oracle      | 0.613682 |           0.171026 | oracle                 |
| Strict OOF selector | 0.434608 |          -0.008048 | development_diagnostic |

Fusion results are exploratory. Oracle complementarity is an upper bound; strict OOF selector did not improve over GA-HEL-G and no new method is frozen.
