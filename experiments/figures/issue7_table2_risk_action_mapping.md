## Issue 7 Table 2 - Risk level -> detector condition -> cache action

Rules as implemented (values read from the source files and the run's config).

**Content risk** (`src/detector.py::_compute_risk`, `src/kv_attack/risk_signal.py`):

| Risk level | Detector condition | D3 action | D4 action | D5 action (with OK suspicion) |
|---|---|---|---|---|
| HIGH | any entity of a type in `_HIGH_RISK_TYPES` = {CREDIT_CARD, IBAN_CODE, MEDICAL_LICENSE, PK_CNIC, UK_NHS, US_BANK_NUMBER, US_SSN}, or >= 3 entities of which at least one has score >= 0.7 | ISOLATE | ISOLATE (per-request salt) | ISOLATE |
| MEDIUM | any entity with score >= 0.7 (otherwise) | ISOLATE | RESTRICT (tenant salt) | RESTRICT |
| LOW | entities only with score < 0.7 | ISOLATE (any PII) | SHARE | SHARE |
| LOW (clean) | no entity (DATE_TIME / NRP ignored) | SHARE | SHARE | SHARE |

Confidence gate (AB2, D5): a detection whose max score is below 0.7 is treated as LOW.
P1 = D3 rule with Presidio + BART zero-shot judge (`facebook/bart-large-mnli`, PII if score >= 0.70) for
requests Presidio does not rate HIGH.

**Behaviour suspicion** (`src/kv_attack/probe_detector.py`, `src/kv_attack/dynamic_policy.py`):
score = 0.35 x repeated near-identical prefix + 0.2 x high
request rate + 0.3 x systematic slot substitution + 0.15 x
cache-miss streak.  WARN if score >= 0.4 -> RESTRICT; ALERT if score >= 0.65
-> ISOLATE and 10 further requests ISOLATE (cooldown).  D5 = most restrictive of the content and
behaviour actions; AB3 = behaviour only.

**Observed in run `vllm-20261202-060531-17b69102`** (benign workload, load L0, 3 seeds; action counts):

| Defense | split | group | SHARE | RESTRICT | ISOLATE |
|---|---|---|---|---|---|
| D3 | ground truth | clean | 628 | 0 | 0 |
| D3 | ground truth | sensitive | 0 | 0 | 272 |
| D4 | ground truth | clean | 628 | 0 | 0 |
| D4 | ground truth | sensitive | 0 | 0 | 272 |
| AB2 | ground truth | clean | 628 | 0 | 0 |
| AB2 | ground truth | sensitive | 0 | 0 | 272 |
| D5 | ground truth | clean | 31 | 312 | 285 |
| D5 | ground truth | sensitive | 0 | 0 | 272 |
| AB3 | ground truth | clean | 32 | 424 | 172 |
| AB3 | ground truth | sensitive | 13 | 179 | 80 |
| P1 | ground truth | clean | 0 | 0 | 628 |
| P1 | ground truth | sensitive | 0 | 0 | 272 |
| D3 | detected risk level | LOW | 628 | 0 | 0 |
| D3 | detected risk level | HIGH | 0 | 0 | 272 |
| D4 | detected risk level | LOW | 628 | 0 | 0 |
| D4 | detected risk level | HIGH | 0 | 0 | 272 |
| AB2 | detected risk level | LOW | 628 | 0 | 0 |
| AB2 | detected risk level | HIGH | 0 | 0 | 272 |
| D5 | detected risk level | LOW | 31 | 312 | 285 |
| D5 | detected risk level | HIGH | 0 | 0 | 272 |
| AB3 | detected risk level | LOW | 45 | 603 | 252 |
| P1 | detected risk level | HIGH | 0 | 0 | 900 |
