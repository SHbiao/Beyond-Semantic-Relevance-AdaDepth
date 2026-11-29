# GA-HEL-R Pilot OOF Model Selection

## Leakage boundary

This selection used only Pilot Gold, sanitized Pilot expert outputs, and Pilot event cards. Expansion Gold was rejected by assertion and was not read.

## OOF router comparison

| router_family          |   pilot_oof_HEM |   mean_brier |   mean_ece | selected   |
|:-----------------------|----------------:|-------------:|-----------:|:-----------|
| rule                   |           0.735 |     0.187862 |  0.180099  | False      |
| logistic               |           0.745 |     0.164632 |  0.0695407 | True       |
| hist_gradient_boosting |           0.75  |     0.172036 |  0.0883038 | False      |

Selected family: **logistic**. The selection rule chose the simplest family within 0.005 HEM of the best Pilot OOF result.

Fold strategy: `GroupKFold(source_query_ids)`.

## Selective operating points

| Mode | Target coverage | Pilot OOF coverage | Risk threshold |
|---|---:|---:|---:|
| GA-HEL-R@100 | 1.00 | 1.000 | inf |
| GA-HEL-R@90 | 0.90 | 0.905 | 0.894516 |
| GA-HEL-R@80 | 0.80 | 0.805 | 0.832292 |
| GA-HEL-R@70 | 0.70 | 0.705 | 0.784820 |
