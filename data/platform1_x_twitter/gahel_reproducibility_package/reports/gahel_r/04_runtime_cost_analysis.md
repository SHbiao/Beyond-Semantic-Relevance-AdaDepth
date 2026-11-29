# GA-HEL-R Runtime and Cost

The following timing is a direct local CPU measurement of the frozen router over 650 already-frozen expert outputs. It does not read Gold, invoke an API, or rerun an expert. Provider-side LLM token, latency, and cost telemetry were not recoverable from the original frozen logs and are therefore N/A rather than estimated.

| component                        |   n_posts |   repetitions |   mean_latency_seconds_per_post |   p50_latency_seconds_per_post |   p95_latency_seconds_per_post |   api_calls | provider_tokens_per_post   | provider_cost_per_1000_posts   | gold_read   |
|:---------------------------------|----------:|--------------:|--------------------------------:|-------------------------------:|-------------------------------:|------------:|:---------------------------|:-------------------------------|:------------|
| GA-HEL-R frozen local CPU router |       650 |            30 |                     0.000120496 |                    0.000119947 |                    0.000123821 |           0 | N/A                        | N/A                            | False       |
