## Table III - Attack comparison (no defense, same testbed)

| attack | n | seeds | exact | ASR | Wilson95 | seed-boot95 | median Q | p95 Q | median Q (succ.) | leaked bits | attack time (model s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 6 | 3 | 6/6 | 1.00 | [0.61,1.00] | [1.00,1.00] | 2499 | 2499 | 2499 | 10.97 | 1023.5 |
| A1 | 9 | 3 | 9/9 | 1.00 | [0.70,1.00] | [1.00,1.00] | 1177 | 2280 | 1177 | 10.97 | 486.3 |
| A2 | 18 | 3 | 18/18 | 1.00 | [0.82,1.00] | [1.00,1.00] | 95 | 135 | 95 | 10.97 | 47.9 |

A0 exhaustive enumeration (no early exit); A1 Week-12 linear scan with early exit; A2 corrected two-stage. All three run on the identical two-stage template and victim set. Leaked bits = log2(100) if name correct + log2(20) if condition correct.
