## Issue 8 Table 2 - Static (D0) vs dynamic (AB3, D5) defense, same victims

| Attack | Defense | A2 exact recovery [Wilson 95%] | median attacker queries | mean leaked bits |
|---|---|---|---|---|
| A2, fast (no wait) | D0 | 18/18 = 1.00 [0.82, 1.00] | 95 | 10.97 |
| A2, fast (no wait) | AB3 | 0/18 = 0.00 [0.00, 0.18] | 151 | 0.00 |
| A2, fast (no wait) | D5 | 0/18 = 0.00 [0.00, 0.18] | 151 | 0.00 |
| A2, slow (3 req/min) | AB3 | 0/18 = 0.00 [0.00, 0.18] | 151 | 0.48 |
| A2, slow (3 req/min) | D5 | 0/18 = 0.00 [0.00, 0.18] | 151 | 0.00 |

Benign TTFT p50 overhead vs D0 (same run, load L0): AB3 diverse: +6%; D5 diverse: +42%; AB3 rag_templated: +273%; D5 rag_templated: +426%. All rows measured end-to-end on the real backend through the defended serving layer.
