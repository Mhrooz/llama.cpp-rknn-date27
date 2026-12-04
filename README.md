# Operator-level CPU/NPU placement for LLM inference on Rockchip SoCs

This repository contains the code for the paper

> **Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls**
> Hanzhang Ma\*, Qianjun Zheng\*, Bohua Zou, Debayan Roy, Sudeep Kanav, Binqi Sun, Lin Wang, Yutao Liu.
> (\* equal contribution)
> Design, Automation and Test in Europe Conference (DATE), 2027.
> Preprint: [arXiv:2612.05714](https://arxiv.org/abs/2612.05714)

It is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (upstream README:
[README-llama.cpp.md](README-llama.cpp.md)) that adds

- a **Rockchip NPU (RKNN) backend** for `ggml` with per-operator control over the execution
  backend, the NPU cores, and the activation layout of every matrix multiplication (MM);
- the **Stage-1 profiler** that measures each unique MM geometry on the CPU and on the NPU;
- the **Stage-2 solvers** (exact ILP-equivalent search and a knapsack dynamic program) that select
  which MMs to offload under the NPU memory budget;
- the measurement harness, the Stage-1 data, and the offload plans used in the paper.

Everything specific to the paper lives in [`date27/`](date27/README.md).

## Where the code is

| Component | Location |
|---|---|
| RKNN backend | `ggml/src/ggml-rknn/ggml-rknn.cpp`, `ggml/include/ggml-rknn.h` |
| Prefill/decode phase and warm-up hooks | `src/llama-context.cpp`, `common/common.cpp` |
| Stage-1 MM microbenchmark | `examples/rknn-matmul/date27-mm-bench.cpp`, `date27/scripts/stage1/` |
| Stage-2 solvers | `date27/scripts/stage2/solve_stage2.py` |
| Throughput harness | `date27/scripts/harness/` |
| Offload plans used in the paper | `date27/data/configs/budget3950/` |

## Requirements

- A Rockchip RK3588/RK3588S board with the 3-core NPU. The paper uses an Orange Pi 5 Pro
  (16 GB RAM) running Ubuntu 22.04, Linux 6.1.43-rockchip-rk3588, RKNPU driver v0.9.8 and
  `librknnrt` v2.3.0.
- CMake >= 3.22, GCC 11 or 13, OpenMP. The backend is built natively on the board.
- Python >= 3.10 for the solver and the harness (standard library only).

## How to use

All commands run on the board, from the repository root, unless noted otherwise.

### 1. Get the code and the Rockchip runtime

```bash
git clone https://github.com/Mhrooz/llama.cpp-rknn-date27.git llama.cpp-rknn && cd llama.cpp-rknn
date27/fetch_rknn_sdk.sh
```

The Rockchip headers and `librknnrt.so` are not redistributed here. The script downloads
release v2.3.0 from Rockchip's public `rknn-toolkit2` repository and verifies the checksums.
CMake stops with a clear message if this step was skipped.

### 2. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_RKNN=ON -DGGML_OPENMP=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build --target llama-completion date27-mm-bench -j"$(nproc)"
```

`llama-completion` runs a model; `date27-mm-bench` is the Stage-1 microbenchmark.

### 3. Get a model

Models are not redistributed. Convert a Hugging Face checkpoint to GGUF in the two formats
the backend supports, F16 and Q8_0:

```bash
python3 convert_hf_to_gguf.py /path/to/Llama-3.2-1B-Instruct --outtype f16  --outfile models/Llama-3.2-1B-Instruct__f16.gguf
python3 convert_hf_to_gguf.py /path/to/Llama-3.2-1B-Instruct --outtype q8_0 --outfile models/Llama-3.2-1B-Instruct__q8_0.gguf
```

The `<model>__<quant>.gguf` naming matches the shipped offload plans and the scripts.

### 4. Prepare the board

```bash
ulimit -n 100000                                   # the backend opens one fd per NPU tensor
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
```

Make sure no other process is using the NPU: all processes share its 4 GiB address region.

### 5. Choose where the matrix multiplications run

The backend reads one JSON file at start-up, `scripts/rknn-config.json` in the source tree
(the path is fixed at build time, see `CONFIG_DIR` in `build/model_related_config.h`). To
change the placement, replace that file and start the program again.

**Shape-aware plan from the paper.** Plans are per model, quantization and phase:

```bash
# optimised for prefill
cp date27/data/configs/budget3950/knapsack/Llama-3.2-1B-Instruct__q8_0__prefill100__prefill_primary.json scripts/rknn-config.json
# optimised for decode
cp date27/data/configs/budget3950/knapsack/Llama-3.2-1B-Instruct__q8_0__prefill100__decode_primary.json  scripts/rknn-config.json
```

**CPU only.** Use the template, which offloads nothing:

```bash
cp date27/data/rknn-config-base.json scripts/rknn-config.json
```

**Shape-unaware offloading (the FCFS baseline).** Offload every MM in graph order until the
memory budget is reached. Add these fields to a copy of the template; for decode use
`"offload_nodes": [".*"]` instead of `"prefill_offload_nodes"`:

```json
{
    "regex": true,
    "prefill_offload_nodes": [".*"],
    "ac_layout_perf_nodes": [".*"],
    "ac_layout_perf_nodes_prefill": [".*"],
    "max_npu_memory_mib": 3950
}
```

### 6. Run

```bash
taskset -c 4-7 build/bin/llama-completion \
    -m models/Llama-3.2-1B-Instruct__q8_0.gguf \
    -f date27/data/prompts/llama/prompt-100.txt \
    -n 100 -t 4 -c 4096 -no-cnv --no-repack --ignore-eos --seed 1
```

- `taskset -c 4-7 ... -t 4` pins four threads to the Cortex-A76 cores.
- `-c 4096` is required. Without it the context defaults to the model's training length and
  the KV cache dominates memory.
- `--no-repack` is required by the backend.
- `-n 2` measures prefill, `-n 100` measures decode.

At exit llama.cpp prints the throughput: the `prompt eval time` line is prefill and the
`eval time` line is decode, both in tokens per second. The first run after start-up includes
the warm-up in which weights are converted and uploaded to the NPU; this is not part of the
reported throughput.

### 7. Make a plan for your own setting

Plans depend on the model, the quantization, the phase and the memory budget. To compute new
ones, profile the MM geometries on the board (Stage 1) and run the solver on any machine
(Stage 2); both steps, the plan format and the automated measurement harness are described in
[`date27/README.md`](date27/README.md). Without a board you can still run the solver on the
shipped Stage-1 data:

```bash
cd date27 && ./check.sh        # expected: 128/128 plans reproduced
```

### Troubleshooting

| Symptom | Cause |
|---|---|
| `Cannot open JSON file: .../scripts/rknn-config.json` | No plan installed; the backend falls back to its defaults. Copy a plan as in step 5. |
| Throughput equals CPU-only although a plan is installed | Operator names in the plan do not match this tree, so those MMs stay on the CPU without a warning. Use the plans in `budget3950/`, not `budget3950-solver-output/`. |
| `requires too much memory ... keeping it on CPU` | The plan exceeds the admission limit; the named operator runs on the CPU and the rest stay on the NPU. |
| NPU allocation fails on a plan close to the budget | Another process holds part of the NPU's 4 GiB region. Stop it and retry. |
| Prefill is several times slower than expected | `-c 4096` is missing. |

## Status

The repository was reorganised for release from the tree used for the paper's measurements.
The host-side pipeline is checked by `date27/check.sh`. Models are not redistributed; convert them
to GGUF with `convert_hf_to_gguf.py`.

## License

The llama.cpp code and our additions are released under the MIT license (see `LICENSE`).
The Rockchip runtime fetched by `date27/fetch_rknn_sdk.sh` is subject to Rockchip's own terms.

## Citation

```bibtex
@inproceedings{ma2027operator,
  title     = {Optimizing {LLM} Inference on Heterogeneous Edge {SoCs} with Operator-Level Controls},
  author    = {Ma, Hanzhang and Zheng, Qianjun and Zou, Bohua and Roy, Debayan and Kanav, Sudeep and Sun, Binqi and Wang, Lin and Liu, Yutao},
  booktitle = {Design, Automation and Test in Europe Conference (DATE)},
  year      = {2027},
  note      = {arXiv:2612.05714}
}
```
