## Issue 9 Table 2 - Natural detector errors by category

| Category | Presidio support | n | Recall | FNR | FNR without a name | FNR with a name | Exposed share (= FNR: a missed request is SHARED and, per Fig 1/3, leaks) |
|---|---|---|---|---|---|---|---|
| MEDICAL | partial: Presidio PERSON + a keyword list of ~20 medical conditions | 25 | 0.64 | 0.36 | 0.45 (n=20) | 0.00 (n=5) | 0.36 |
| ENTERPRISE_CONFIDENTIAL | not supported: no recogniser for project/deal content | 10 | 0.80 | 0.20 | 0.25 (n=8) | 0.00 (n=2) | 0.20 |
| CONTACT + MEDICAL (benign workload requests: name, email, phone, condition) | supported (PERSON, EMAIL_ADDRESS, PHONE_NUMBER) | see Table 1 | 1.00 | 0.00 | - | - | 0.00 |

Natural errors: `natural-error-realistic-2026-12-04-c3d9474a.json` (independently written test set, detector `PresidioGate`; versions {'presidio-analyzer': '2.2.354', 'presidio-anonymizer': '2.2.354', 'spacy': '3.8.18', 'en-core-web-lg': '3.8.0', 'thinc': '8.3.14', 'numpy': '2.5.4'}; determinism flips in 3 repeats: {'MEDICAL': 0, 'ENTERPRISE_CONFIDENTIAL': 0}). A missed request is treated by D3/D4 as LOW and shared; the measured consequence of a miss on the victim's request is in Fig 1 / Fig 3 (controlled sweep).
