## Issue 9 Table 2 - Natural detector errors by category

| Category | Presidio support | Detector | n | FNR (no PII reported -> D3 shares) | FNR without a name | FNR with a name | Exposed under D4 (risk LOW/CLEAN -> shared) |
|---|---|---|---|---|---|---|---|
| MEDICAL | partial | PresidioGate (M3 pipeline: PERSON, DATE_TIME, MEDICAL_LICENSE, US_DRIVER_LICENSE + keyword list of ~20 conditions) | 25 | 0.36 | 0.45 (n=20) | 0.00 (n=5) | - |
| MEDICAL | partial | benchmark content detector (D3/D4/D5: src/detector.py, no condition keyword list) | 25 | 0.76 | 0.95 (n=20) | 0.00 (n=5) | 0.76 (no name 0.95, with name 0.00); levels {'LOW': 19, 'MEDIUM': 6} |
| ENTERPRISE_CONFIDENTIAL | not supported | PresidioGate (M3 pipeline: PERSON, DATE_TIME, MEDICAL_LICENSE, US_DRIVER_LICENSE + keyword list of ~20 conditions) | 10 | 0.20 | 0.25 (n=8) | 0.00 (n=2) | - |
| ENTERPRISE_CONFIDENTIAL | not supported | benchmark content detector (D3/D4/D5: src/detector.py, no condition keyword list) | 10 | 0.70 | 0.88 (n=8) | 0.00 (n=2) | 0.70 (no name 0.88, with name 0.00); levels {'MEDIUM': 3, 'LOW': 7} |
| CONTACT + MEDICAL (benign workload requests: name, email, phone, condition) | supported | benchmark content detector | 272 sensitive requests | 0.00 | - | - | 0.00 |

Natural errors: `natural-error-realistic-2026-12-06-f80d23ea.json` (independently written test set; versions {'presidio-analyzer': '2.2.354', 'presidio-anonymizer': '2.2.354', 'spacy': '3.8.18', 'en-core-web-lg': '3.8.0', 'thinc': '8.3.14', 'numpy': '2.5.4'}; determinism flips in 3 repeats (PresidioGate): {'MEDICAL': 0, 'ENTERPRISE_CONFIDENTIAL': 0}). A request that is shared is exposed to the cross-tenant attack exactly like an injected miss (Fig 1 / Fig 3, controlled sweep). MEDIUM risk is RESTRICTED (tenant salt) by D4, which also keeps it away from another tenant.
