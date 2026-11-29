# GA-HEL-R Statistical Analysis

| comparison                     | metric   |      delta |   ci95_lower |   ci95_upper |   wins |   losses |   mcnemar_raw_p |   mcnemar_holm_p |
|:-------------------------------|:---------|-----------:|-------------:|-------------:|-------:|---------:|----------------:|-----------------:|
| GA-HEL-R-Full vs Full Cards    | HEM      | -0.0181087 |   -0.0342052 |  -0.00201207 |      4 |       13 |     0.0490417   |      0.0980835   |
| GA-HEL-R-Full vs GA-HEL-G      | HEM      | -0.0201207 |   -0.0362173 |  -0.00603622 |      2 |       12 |     0.0129395   |      0.0388184   |
| GA-HEL-R-Full vs GA-HEL-S      | HEM      |  0.0160966 |   -0.0181087 |   0.0503018  |     40 |       32 |     0.409579    |      0.409579    |
| GA-HEL-R-Full vs Cross-encoder | HEM      |  0.17505   |    0.124748  |   0.225402   |    134 |       47 |     7.00808e-11 |      2.80323e-10 |

Non-inferiority versus Full Cards (margin 0.02): **False**. The bootstrap lower bound is -0.034; non-significance is not interpreted as equivalence.
