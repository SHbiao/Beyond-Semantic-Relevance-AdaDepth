# GA-HEL-R

This directory implements **GA-HEL-R: Evidence-Aware Expert Routing for
Open-Set Hierarchical Event Linking**.

The workflow is intentionally split:

1. `prepare_pilot_router_inputs.py` creates a sanitized Pilot-only snapshot.
2. `develop_and_freeze_gahel_r.py` uses only that snapshot and Pilot Gold to
   select and freeze a router.
3. `evaluate_frozen_gahel_r.py` loads the frozen router and performs the one
   permitted Expansion evaluation after the method freeze.

Neither development script accepts an Expansion Gold path. Expansion labels
are read only by the evaluation entry point after the frozen model manifest has
been verified.

Run all commands from the repository root. See `configs/gahel_r_v1.yaml` after
the Pilot freeze is created for the exact reproducibility commands.

## Interpretation of the frozen result

GA-HEL-R is retained as an exploratory Pilot-to-Expansion negative-transfer
result. Its full-coverage Expansion HEM (0.423) is below Full Cards (0.441)
and GA-HEL-G (0.443), and its preregistered non-inferiority criterion was not
met. Do not develop a GA-HEL-R-v2 or tune this router using Expansion labels.
Selective modes report Pilot-frozen target coverage; their actual Expansion
coverage is recorded in `results/gahel_r/table_gahel_r_final.csv`.
