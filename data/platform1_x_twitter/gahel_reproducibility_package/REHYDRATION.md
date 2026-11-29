# Rehydration and restricted source content

The public GA-HEL release intentionally excludes source social-media text, media, user profiles, raw crawler output, and raw LLM responses.

For each released record, the package retains a platform identifier where permitted and a `text_sha256` value generated from the normalized source text used in the frozen experiment. These fields support integrity checks after a researcher lawfully obtains a current copy of the source post.

To reproduce text-dependent inference:

1. Obtain source posts only through a platform-authorized method and comply with the platform's current terms, rate limits, deletion rules, and privacy requirements.
2. Match recovered records to released identifiers and verify normalized text against `text_sha256` where the source remains available.
3. Do not republish recovered source text or media through this repository unless the platform terms and applicable rights clearly allow it.
4. Use the frozen Event Cards and released configurations to run the relevant baseline or GA-HEL script. Hosted LLM requests require a user-provided credential and may not reproduce an unchanged provider-side model.

The repository already includes frozen prediction and metric outputs. These allow audit of the paper's reported results without rehydrating posts or calling an external API.
