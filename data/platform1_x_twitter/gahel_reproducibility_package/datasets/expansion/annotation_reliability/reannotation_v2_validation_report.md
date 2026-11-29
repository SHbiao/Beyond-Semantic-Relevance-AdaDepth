# Reannotation v2 Validation Report

- Status: **passed_with_independence_warning**
- Event Card: `event_card_v3.2`
- Validation errors: **0**
- Secondary subset of primary: **True**
- Primary-secondary overlap: **200**

## Raw Dual-Review Agreement

| Metric | Value |
| --- | ---: |
| dual_rows | 200 |
| eligibility_agreement | 1.0 |
| eligibility_kappa | 1.0 |
| A_include_B_exclude | 0 |
| A_exclude_B_include | 0 |
| mutually_included_rows | 199 |
| four_class_agreement_mutually_included | 1.0 |
| four_class_kappa_mutually_included | 1.0 |
| linkable_agreement_all_dual | 1.0 |
| linkable_kappa_all_dual | 1.0 |
| path_agreement_mutually_included | 1.0 |
| full_human_decision_row_matches | 200 |
| full_human_decision_row_match_rate | 1.0 |
| independent_dual_review_interpretable | False |

## Scope

This is a validation-only report. Existing Expansion Gold, model predictions, and frozen `v1_0` outputs were not changed.

## Independence Warning

All shared rows have identical human decision fields. These files are structurally valid, but their agreement statistics cannot be interpreted as independent double-review reliability.
