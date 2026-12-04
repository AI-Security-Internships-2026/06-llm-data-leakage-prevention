## Issue 8 - Why benign tenants are flagged (behaviour detector, AB3)

Replay of the benign requests of run `vllm-20261204-064714-71475628` through the same `ProbeDetector` (thresholds WARN 0.4, ALERT 0.65). Replayed levels agree with the levels logged in the run for 99.6% of 1800 requests.

| Style / seed | clean requests | mean repeated_prefix (w=0.35) | mean high_frequency (w=0.20) | mean substitution (w=0.30) | mean miss_streak (w=0.15) | mean tenant rate (req/min) |
|---|---|---|---|---|---|---|
| diverse|seed=42 | 207 | 0.99 | 0.65 | 0.01 | 0.00 | 11.4 |
| diverse|seed=43 | 205 | 0.98 | 0.64 | 0.01 | 0.00 | 11.3 |
| diverse|seed=44 | 208 | 0.98 | 0.65 | 0.01 | 0.00 | 11.4 |
| rag_templated|seed=42 | 212 | 0.99 | 0.53 | 0.19 | 0.65 | 10.2 |
| rag_templated|seed=43 | 207 | 0.98 | 0.59 | 0.13 | 0.11 | 11.0 |
| rag_templated|seed=44 | 209 | 0.98 | 0.55 | 0.15 | 0.43 | 10.5 |

Score = 0.35 x repeated_prefix + 0.20 x high_frequency + 0.30 x substitution + 0.15 x miss_streak. Detector baseline rate: 5 req/min (frequency feature is 0 at 5 req/min and 1 at 15 req/min). Feature weights {'repeated_prefix': 0.35, 'high_frequency': 0.2, 'substitution': 0.3, 'miss_streak': 0.15}.
