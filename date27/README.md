# DATE 2027 pipeline: profiling, placement and measurement

This directory holds everything specific to the paper: the Stage-1 profiler driver, the Stage-2
solvers, the throughput harness, the Stage-1 measurements and the offload plans.

```
fetch_rknn_sdk.sh        download the Rockchip runtime (headers + librknnrt.so v2.3.0)
check.sh                 host-only self-check: re-solve Stage 2 and compare with the shipped plans
scripts/stage1/          Stage 1: per-geometry CPU vs NPU microbenchmark (runs on the board)
scripts/stage2/          Stage 2: ILP-equivalent exact search and knapsack DP (runs anywhere)
scripts/harness/         throughput harness (controller on a host, worker on the board over ssh)
data/stage1/             Stage-1 measurements, the solvers' input
data/checkpoints/        per-model lists of MM operators and their geometries
data/node-names/         MM operator names of this tree, used to map older plans
data/configs/            Stage-2 output: the offload plans
data/prompts/            the 100-token prompts used for all throughput measurements
data/rknn-config-base.json   template that every plan is derived from
```

The 18 model-quantization pairs are Gemma-3 1B/4B, Llama-3.2 1B/3B, Qwen2.5 0.5B/1.5B/3B and
Qwen3 0.6B/1.7B, each in F16 and Q8_0.

## Quick check (no board needed)

```bash
cd date27 && ./check.sh
```

It re-runs both solvers on the shipped Stage-1 data with the 3950 MiB budget and compares the
result with the shipped plans. Expected output: `128/128 plans reproduced`.

## Offload plans

A plan is a JSON file that the backend reads from `<repo>/scripts/rknn-config.json` at start-up.
The fields a plan sets:

| Field | Meaning |
|---|---|
| `prefill_offload_nodes` | MM operators executed on the NPU during prefill |
| `loaded_nodes` | MM operators executed on the NPU during decode; the shipped decode plans use this field |
| `offload_nodes` | pattern list for decode offloading, used by the FCFS baseline (`[".*"]`) |
| `op_npu_cores` | per-operator NPU core mask (`pattern`, `core_mask`; bit 0-2 = core 0-2) |
| `npu_core_mask` | default core mask for operators without an entry in `op_npu_cores` |
| `ac_layout_perf_nodes`, `ac_layout_perf_nodes_prefill` | operators that use the performance activation layout in decode / prefill |
| `regex` | whether the operator lists are regular expressions |
| `max_npu_memory_mib` | optional admission limit of the backend's memory guard (also `RKNN_MAX_MEMORY_MIB`) |

Plans are named `<model>__<quant>__prefill100__<phase>_primary.json`; `prefill` plans optimise
prefill for a 100-token prompt and `decode` plans optimise decode. Prefill and decode are
optimised separately, so use the plan that matches the phase you measure.

- `data/configs/budget3950/{knapsack,ilp}/` are the plans used for the paper, with operator
  names of this tree. Use these.
- `data/configs/budget3950-solver-output/` are the plans for the 14 Gemma-3 / Llama-3.2 /
  Qwen2.5 pairs exactly as the solver emits them. Their checkpoints were recorded with an
  earlier llama.cpp graph whose operator names differ; `scripts/harness/rename_nodes.py` maps
  them to this tree. A plan with stale names does not fail: the unmatched operators silently
  stay on the CPU.

All plans use a **3950 MiB** budget. The NPU's addressable region is about 4 GiB, and larger
budgets fail on the bigger F16 models.

## Pipeline

### Stage 1: profile each unique MM geometry (board)

```bash
export RKNN_REPO=$PWD            # this repository, on the board
ulimit -n 100000
python3 date27/scripts/stage1/stage1_microbench.py --run-id my-stage1 --runs 20 --warmups 3
```

Each unique `(weight type, M, K, N)` geometry is measured once on the CPU and under every NPU
setting (1/2/3 cores x two activation layouts) with `build/bin/date27-mm-bench`. Graph
construction, allocation, weight conversion and warm-up are outside the timed region. The run
is temperature-gated and resumable and writes `results/stage1/<run-id>/summary.csv`. Use
`--models` to restrict the run to some of the 18 pairs.

The shipped measurements are `data/stage1/stage1-r20-summary.csv` (Gemma-3, Llama-3.2, Qwen2.5)
and `data/stage1/stage1-r20-qwen3-summary.csv` (Qwen3).

### Stage 2: select MMs under the memory budget (any host)

```bash
python3 date27/scripts/stage2/solve_stage2.py \
    --stage1-summary date27/data/stage1/stage1-r20-summary.csv \
    --checkpoints-dir date27/data/checkpoints \
    --output-dir /tmp/stage2 --budget-mib 3950
```

This writes `configs/knapsack/` and `configs/ilp/` plus `solutions.json` (selected operators,
memory used, objective). `solve_ilp` is an exact search over per-geometry instance counts and
`solve_knapsack` is the dynamic program described in the paper; both account for the activation
buffers shared by MMs of equal geometry.

### Measure throughput (host drives the board over ssh)

```bash
export BOARD=myboard             # ssh alias of the board
export RKNN_REPO=/data/llama.cpp-rknn      # this repository on the board
export EXP_ROOT=/data/experiments          # holds models/<stem>.gguf and prompts/

python3 date27/scripts/harness/run_throughput.py --run-id check --runs 10 \
    --scenario-specs Llama-3.2-3B-Instruct__q8_0:knapsack:prefill \
    --decode-tokens 2 --prompt-tokens 100 --threads 4 --cpu-cores 4-7 \
    --max-temperature-c 50 --cooldown-seconds 15 --require-governor performance \
    --drop-caches-command "sudo -n /usr/local/sbin/drop-page-cache" \
    --fcfs-budget-mib 3950
```

Copy `date27/data/prompts/` to `$EXP_ROOT/prompts/` first. Use `--decode-tokens 2` for prefill
trials and `100` for decode trials. The harness enforces the protocol of the paper: four
threads pinned to the Cortex-A76 cores, `-c 4096`, `--no-repack`, a dropped page cache, a 50 °C
gate and a 15 s cool-down between process-isolated runs in shuffled order. Methods are `cpu`,
`fcfs` (offload in graph order until the budget is reached), `knapsack` and `ilp`.

## Notes

- The backend opens one file descriptor per NPU tensor, hence `ulimit -n 100000`.
- A second process using the NPU shares the same 4 GiB region. Plans close to the budget then
  fail to allocate, so make sure no other NPU process is running.
- `data/checkpoints/` covers the 18 pairs of the paper. Tooling that records the checkpoint of
  a new model is not part of this release.
- The prompts are excerpts from WikiText-2 (Wikipedia text, CC BY-SA).
