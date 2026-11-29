# GA-HEL data card

## Purpose

GA-HEL evaluates open-set hierarchical event linking: whether a social-media post belongs to a frozen event registry and, if so, the deepest supported Storyline, Episode, or Atomic Event path.

## Included resources

- Pilot development resource: 200 adjudicated records, two sports storylines, six episodes, and frozen Event Cards.
- Expansion evaluation resource: 497 included records spanning CrowdStrike, Vision Pro, Starship, EU AI Act, and a hard-negative pool.
- Frozen event registries, annotation provenance, model predictions, evaluation outputs, and SHA-256 manifests.
- A formal independent expert reannotation audit of the fixed 200-record
  Expansion subset. It reports eligibility agreement of 0.985, four-class
  agreement of 0.640 (Cohen's kappa 0.472), linkable agreement of 0.915, and
  full-path agreement of 0.594; it does not alter frozen Gold.

## Labels

The principal labels are `atomic_exact`, `episode_only`, `storyline_only`, and `none`. Multi-event linking is retained as a sparse diagnostic rather than a balanced primary class. Each released Expansion Gold record includes its annotation provenance (`dual_consensus`, `expert_adjudicated`, or `single_reviewed`).

## Source and collection limits

The source material consists of publicly observable social-media posts gathered for a controlled research study. The released dataset does not include source post text, media, user profiles, raw crawl output, or raw model responses. Identifiers are included only where allowed; text hashes support integrity checking after lawful rehydration.

## Intended use

The resource is intended for research on event linking, open-set recognition, event retrieval, hierarchy-aware decoding, and auditability. It is not intended for user profiling, individual-level inference, surveillance, or automated decisions about people.

## Limitations

The data are English-language, text-centered, and controlled rather than prevalence-representative. Source posts may be edited, deleted, or become inaccessible. Fine-grained paths in the Expansion resource include expert adjudication for reviewer disagreements; the formal reannotation identifies Atomic--Episode depth as the main remaining boundary. Provenance is retained so users can perform sensitivity analyses.

## Ethical and legal considerations

Users must comply with the source platform's terms and applicable law. This release does not license third-party social-media content. See [REHYDRATION.md](REHYDRATION.md) and [DATA_LICENSE.md](DATA_LICENSE.md).
