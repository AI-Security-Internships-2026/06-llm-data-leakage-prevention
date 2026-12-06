## Table II - Experimental setup

| backend | framework | model | GPU | server flags | trial isolation | content detector | profile | seeds | victims/seed | T1 ms | T2 ms | git | tree | run id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | vllm 0.27.1 | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | NVIDIA GB10, 580.178.04, [N/A] | vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 | epoch | presidio | standard | [42, 43, 44] | {'A2': 6, 'A1': 3, 'A0': 2} | 479-481 | 166-168 | 5bc82683 | DIRTY | vllm-20261118-183558-892f4bdf |
| sglang | sglang 0.5.20 | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | NVIDIA GB10, 580.178.04, [N/A] | python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B --port 8002 --mem-fraction-static 0.35 --context-length 8192 | epoch | presidio | reduced | [42, 43, 44] | {'A2': 3, 'A1': 2, 'A0': 1} | 445-452 | 184-189 | dc3e37b7 | clean | sglang-20261205-090839-ec174520 |

CIs: 95% Wilson (proportions), seed-clustered bootstrap (medians). Tests: Fisher exact and exact McNemar (paired by seed+victim), Holm-corrected over the defense family; effect sizes Cohen's h and Cliff's delta.
