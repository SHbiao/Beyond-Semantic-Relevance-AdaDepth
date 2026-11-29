# IFT2 Generic Loss Fallback Policy

Scope: AE33_04A_IFT2_SUPER_HEAVY_LOSS and AE33_04B_IFT2_SHIP_LOSS.

Operational rules:

1. Explicit `booster`, `Super Heavy`, `first stage`, or `lower stage` loss evidence -> AE33_04A.
2. Explicit `Ship`, `upper stage`, `second stage`, `stage 2`, or Starship spacecraft loss/contact-loss evidence -> AE33_04B.
3. Explicit loss of both stages -> multi-event / supports_both.
4. IFT2 loss proposition is clear but stage-specific evidence is insufficient -> EP33_02 episode_only / supports_shared_parent_only.
5. General IFT2, launch, liftoff, hot-staging, visual, or cadence discussion without a loss proposition -> does not support AE33_04A/B vehicle-loss boundaries.
6. Do not infer the upper-stage Ship from the general `Starship` brand/system term alone.

Validation status:

The rule is operationally specified and conservative, but the generic stage-unresolved loss expression did not receive a threshold-based independent retest because strictly eligible natural posts were too sparse.
