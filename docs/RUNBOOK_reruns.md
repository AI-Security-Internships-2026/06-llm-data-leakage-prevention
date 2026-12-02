# Runbook: re-runs for Issues #20, #22, #23, #24, #25 (and #17 baseline)

All runs are executed by the student on the GPU server (NVIDIA GB10), from a clean,
pushed commit of branch `hashim-week-14`. Every run writes a new, timestamped result
directory/file; nothing earlier is overwritten. Figures/tables are then regenerated
from the committed raw files.

| Run | Purpose | Issues | Config / script | Est. time |
|---|---|---|---|---|
| G1 | perf phase with PII-free benign docs, FP sweep, P1 (Presidio+BART), low-rate attacker | #22 #23 #24 #25 | `configs/final_benchmark_g1.yaml` | ~12 h (done: `vllm-20261202-060531-17b69102`) |
| G1b | behaviour detector: per-request traces, 2 attack + 2 benign styles, static vs dynamic | #23 | `configs/behaviour_eval_g1b.yaml` | ~3.5 h |
| G2 | load sweep L0-L4, 30 victims/level, raw probes + calibration samples saved | #20 | `experiments/run_load_test_v2.py` | ~12-16 h |
| G3 | full fixed matrix on the second backend (SGLang) | #25 | `configs/final_benchmark_v2.yaml`, profile `reduced` | see `--dry-run` |
| G4 | A1 vs A2 on the same 30 victims, same setup | #17 | `configs/linear_baseline_g4.yaml` | ~6-7 h |

## 0. Prepare (once)

```bash
cd ~/06-llm-data-leakage-prevention
source .venv/bin/activate
git pull
git status            # must say "working tree clean" - the scripts refuse a dirty tree
```

vLLM server for the re-runs (shared GPU: memory capped at 35%; the 2026-11-18 run used the vLLM default of 0.9 -- recorded as a testbed difference):

```bash
vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35
```

Pass the exact command you used as `--server-flags` (it is stored in the manifest).
No other jobs should use the GPU during a run (they change TTFT).

Long runs: run them inside `tmux` (window 0 = vLLM server, window 1 = experiments) so they
survive an SSH disconnect, and append `2>&1 | tee logs/<name>.log` (`mkdir -p logs` first;
`logs/` is git-ignored). Prefix commands with `PYTHONUNBUFFERED=1` so the log updates live.
On the GB10, if vLLM fails at start with "CUDA error: out of memory" while `free -h` shows a large
buff/cache, drop the file cache first: `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`.
Do not `git pull` on the server while a run is in progress.

## 1. Smoke tests (minutes; outputs go to /tmp and are NOT committed)

```bash
# pipeline check on the simulated backend (perf, FP sweep, low-rate, merge code paths)
python experiments/run_final_benchmark.py --backend sim --config configs/final_benchmark_g1.yaml \
    --profile smoke --out-root /tmp/smoke-sim

# real backend: P1 (BART) + low-rate attacker, 3 trials only
python experiments/run_final_benchmark.py --backend vllm --base-url http://localhost:8001/v1 \
    --config configs/final_benchmark_g1.yaml --profile smoke --groups oracle,security \
    --limit-trials 3 --out-root /tmp/smoke-real \
    --server-flags "vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35"
```

Both must finish with `[bench] DONE`. The first real call to P1 downloads
`facebook/bart-large-mnli` (~1.6 GB) once. If either fails, send the error before going on.

## 2. G1 (vLLM supplementary run)

```bash
python experiments/run_final_benchmark.py --backend vllm --base-url http://localhost:8001/v1 \
    --config configs/final_benchmark_g1.yaml --profile standard \
    --server-flags "vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35"
```

Before any GPU work it checks that the content detector rates every benign document LOW
(`benign_doc_check` in the manifest) and stops otherwise. Resume after an interruption with
`--resume experiments/results/final/<run dir>` (same other flags).

Regenerate the Issue #10 figures/tables (primary run + G1 supplement):

```bash
python experiments/reproduce_paper.py \
    --run-dir experiments/results/final/vllm-20261118-183558-892f4bdf \
    --supplement experiments/results/final/<G1 run dir>
```

### 2a. Issue #7 and #9 figures/tables from G1 (no GPU)

```bash
# natural detector errors, current environment (seconds, CPU only)
python experiments/run_natural_error_realistic.py
python experiments/regen_issue7_from_runs.py experiments/results/final/<G1 run dir>
python experiments/regen_issue9_from_runs.py \
    --primary experiments/results/final/vllm-20261118-183558-892f4bdf \
    --g1 experiments/results/final/<G1 run dir> \
    --natural experiments/results/natural-error-realistic-<new run id>.json
```

### 2b. G1b (behaviour detection, Issue #8; ~3.5 h)

```bash
PYTHONUNBUFFERED=1 python experiments/run_final_benchmark.py --backend vllm --base-url http://localhost:8001/v1 \
    --config configs/behaviour_eval_g1b.yaml --profile standard \
    --server-flags "vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35" \
    2>&1 | tee logs/g1b.log
python experiments/regen_issue8_from_run.py experiments/results/final/<G1b run dir>
```

## 3. G2 (load sweep, Issue #5)

```bash
PYTHONUNBUFFERED=1 python experiments/run_load_test_v2.py --backend vllm --base-url http://localhost:8001/v1 \
    --n-victims 30 --n-calib 50 --seed 42 --load-level all 2>&1 | tee logs/g2.log
# resume: add --run-id <load-test-...> (printed at start; completed levels are skipped)
python experiments/regen_issue5_from_raw.py experiments/results/<load-test-...>.json
```

## 4. G4 (same-setup baseline, Issue #2)

```bash
PYTHONUNBUFFERED=1 python experiments/run_final_benchmark.py --backend vllm --base-url http://localhost:8001/v1 \
    --config configs/linear_baseline_g4.yaml --profile standard --groups oracle,security \
    --server-flags "vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B --enable-prefix-caching --block-size 16 --port 8001 --gpu-memory-utilization 0.35" \
    2>&1 | tee logs/g4.log
```

## 5. G3 (SGLang, Issue #10 cross-backend)

Stop vLLM first (one server on the GPU at a time), start SGLang with the same model on port 8002
and the same memory cap, and record its exact launch command, e.g.

```bash
python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B --port 8002 --mem-fraction-static 0.35
```

```bash
python experiments/run_final_benchmark.py --backend sglang --config configs/final_benchmark_v2.yaml \
    --profile reduced --dry-run          # time estimate
PYTHONUNBUFFERED=1 python experiments/run_final_benchmark.py --backend sglang --base-url http://localhost:8002/v1 \
    --config configs/final_benchmark_v2.yaml --profile reduced \
    --server-flags "<exact SGLang launch command>" 2>&1 | tee logs/g3.log
python experiments/reproduce_paper.py \
    --run-dir experiments/results/final/vllm-20261118-183558-892f4bdf \
    --supplement experiments/results/final/<G1 run dir> \
    --run-dir experiments/results/final/<G3 sglang run dir>
```

## 6. Commit the evidence after each run

```bash
git add experiments/results experiments/figures
git commit -m "<run name>: raw results and regenerated figures"
git push origin hashim-week-14
```
