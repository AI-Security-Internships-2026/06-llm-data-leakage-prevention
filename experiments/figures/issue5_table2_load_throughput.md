## Issue 5 Table 2 - Server behaviour by load

| Load | Tenants | Background throughput (req/s) | Background requests / errors | Prefix-cache hit rate (server-wide) | Miss TTFT p95 (ms) | Full-hit TTFT p95 (ms) | GPU util mean | GPU mem max (MiB) | Median attack wall time / victim (s) |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 0 | 0.00 | 0 / 0 | 0.138 | 743 | 85 | n/a | n/a | 81 |
| L1 | 2 | 1.84 | 43246 / 0 | 0.133 | 872 | 204 | n/a | n/a | 90 |
| L2 | 5 | 4.66 | 110473 / 0 | 0.133 | 867 | 200 | n/a | n/a | 93 |
| L3 | 10 | 9.27 | 228343 / 0 | 0.135 | 858 | 210 | n/a | n/a | 104 |
| L4 | 20 | 17.81 | 441135 / 0 | 0.133 | 868 | 229 | n/a | n/a | 107 |

Cache hit rate from vLLM prefix-cache counters before/after the level (all traffic, tokens). GPU from nvidia-smi sampled every second ('n/a' if the driver does not report it).
