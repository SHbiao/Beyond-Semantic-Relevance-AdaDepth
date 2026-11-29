# DeepSeek LLM baselines

This directory contains the one-shot Full Cards baseline and the GA-HEL decoders used in the frozen experiments. The released provider-facing configuration records the requested endpoint and the response model identifier `deepseek-v4-flash` used in the study manifests.

## Credential handling

No API credential is included. Supply a credential only through a local environment variable or other secret-management mechanism supported by your environment. Do not create, commit, or upload a key file to this repository.

The scripts use the DeepSeek chat-completions interface:

```text
https://api.deepseek.com/chat/completions
```

Hosted API providers may change models or defaults after this release. The repository therefore includes frozen structured predictions and manifests for the reported results; a new API call is a new execution, not a reproduction of the original provider-side snapshot.

## Methods

- `run_direct_full_cards.py`: one-shot Full Cards reasoning.
- `run_scope_gated_full_cards.py`: GA-HEL-G, with scope gating followed by global hierarchy reasoning.
- `run_two_stage_structured.py`: GA-HEL-S, with scope gating, routing, and local decoding.

All text-dependent calls require lawful source-post rehydration. See the repository-level `REHYDRATION.md`.
