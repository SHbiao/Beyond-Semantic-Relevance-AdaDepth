# Event Card v3.2 Freeze Report

## Status

version = event_card_v3.2
status = frozen
frozen_at = 2026-07-21T12:00:37.829694+00:00

## Final Checks

- Freeze candidate hash mismatches: 0
- Validation errors: 0
- Storylines: 4
- Episodes: 14
- Atomic trace rows: 23
- Active Atomic targets: 16
- Sparse diagnostic Atomic targets: 1
- Demoted Atomic candidates: 6
- Manual overrides: 0
- Evaluable Episode/Atomic targets: 31
- Stable metric targets: 30

## IFT2 Policy

AE33_04A and AE33_04B remain separate Atomic Events for explicit stage-specific loss mentions. Generic IFT2 loss propositions with unresolved stage evidence fall back to EP33_02 episode_only. General IFT2 launch or hot-staging discussion without a loss proposition does not support the loss boundary.

## Post-Freeze Policy

After this freeze, Event IDs, parent-child relations, Atomic boundaries, candidate additions/removals, and Event Card semantics must not be changed in place. Any change requires a new version, e.g. v3.3, with changelog and affected annotation regeneration.
