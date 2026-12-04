#!/usr/bin/env python3
"""Run the controlled DATE 2027 P0 throughput experiment on the board.

The script is a local controller and a self-contained remote worker.  The
controller streams this file to ``python3 -`` on the configured SSH host, so no
installation on the board is required.  The board (ssh alias from ``$BOARD``) is the only execution
host; an optional second board (``$BOARD_ALT``) is queried only for a read-only environment snapshot.

The default suite reproduces the paper's primary throughput table without
Phi-4B.  For every model/quantization pair it interleaves CPU, FCFS, knapsack,
and ILP trials, records thermal state and raw logs, and reports mean, sample
standard deviation, 95% confidence intervals, and paired differences.

Examples:
  python3 scripts/date27_p0_bench.py --dry-run
  python3 scripts/date27_p0_bench.py --run-id main-v1 --runs 10
  python3 scripts/date27_p0_bench.py --run-id smoke --runs 1 \
      --models Llama-3.2-1B-Instruct__q8_0
  python3 scripts/date27_p0_bench.py --run-id main-v1 --collect-only
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXECUTION_HOST = os.environ.get("BOARD", "board")
REFERENCE_HOST = os.environ.get("BOARD_ALT", "board-alt")
REMOTE_REPO = Path(os.environ.get("RKNN_REPO", "/path/to/llama.cpp-rknn"))
REMOTE_MODELS = Path(os.environ.get("EXP_ROOT", "/path/to/experiments")) / "models"
REMOTE_PROMPTS = Path(os.environ.get("EXP_ROOT", "/path/to/experiments")) / "prompts"
REMOTE_BINARY = REMOTE_REPO / "build/bin/llama-completion"
REMOTE_BASE_CONFIG = REMOTE_REPO / "date27/data/rknn-config-base.json"
REMOTE_ACTIVE_CONFIG = REMOTE_REPO / "scripts/rknn-config.json"
REMOTE_KNAPSACK_CONFIGS = (
    REMOTE_REPO / "date27/data/configs/budget3950/knapsack"
)
REMOTE_ILP_CONFIGS = (
    REMOTE_REPO / "date27/data/configs/budget3950/ilp"
)
REMOTE_RESULTS_ROOT = REMOTE_REPO / "results/date27_p0"
NOFILE_LIMIT = 100_000

PREFILL_RE = re.compile(
    r"(?:llama_perf_context_print|common_perf_print):\s+prompt eval time\s*=\s*"
    r"([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s+tokens per second"
)
DECODE_RE = re.compile(
    r"(?:llama_perf_context_print|common_perf_print):\s+eval time\s*=\s*"
    r"([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s+tokens per second"
)


@dataclass(frozen=True)
class ModelSpec:
    label: str
    stem: str
    filename: str
    prompt_family: str


MODELS = [
    ModelSpec("G-1B-F16", "gemma-3-1b-pt__f16", "gemma-3-1b-pt__f16.gguf", "gemma"),
    ModelSpec("G-1B-Q8", "gemma-3-1b-pt__q8_0", "gemma-3-1b-pt__q8_0.gguf", "gemma"),
    ModelSpec("G-4B-F16", "gemma-3-4b-pt__f16", "gemma-3-4b-pt__f16.gguf", "gemma"),
    ModelSpec("G-4B-Q8", "gemma-3-4b-pt__q8_0", "gemma-3-4b-pt__q8_0.gguf", "gemma"),
    ModelSpec("L-1B-F16", "Llama-3.2-1B-Instruct__f16", "Llama-3.2-1B-Instruct__f16.gguf", "llama"),
    ModelSpec("L-1B-Q8", "Llama-3.2-1B-Instruct__q8_0", "Llama-3.2-1B-Instruct__q8_0.gguf", "llama"),
    ModelSpec("L-3B-F16", "Llama-3.2-3B-Instruct__f16", "Llama-3.2-3B-Instruct__f16.gguf", "llama"),
    ModelSpec("L-3B-Q8", "Llama-3.2-3B-Instruct__q8_0", "Llama-3.2-3B-Instruct__q8_0.gguf", "llama"),
    ModelSpec("Q-0.5B-F16", "Qwen2.5-0.5B__f16", "Qwen2.5-0.5B__f16.gguf", "qwen"),
    ModelSpec("Q-0.5B-Q8", "Qwen2.5-0.5B__q8_0", "Qwen2.5-0.5B__q8_0.gguf", "qwen"),
    ModelSpec("Q-1.5B-F16", "Qwen2.5-1.5B__f16", "Qwen2.5-1.5B__f16.gguf", "qwen"),
    ModelSpec("Q-1.5B-Q8", "Qwen2.5-1.5B__q8_0", "Qwen2.5-1.5B__q8_0.gguf", "qwen"),
    ModelSpec("Q-3B-F16", "Qwen2.5-3B__f16", "Qwen2.5-3B__f16.gguf", "qwen"),
    ModelSpec("Q-3B-Q8", "Qwen2.5-3B__q8_0", "Qwen2.5-3B__q8_0.gguf", "qwen"),
    ModelSpec("Q3-0.6B-F16", "Qwen3-0.6B__f16", "Qwen3-0.6B__f16.gguf", "qwen"),
    ModelSpec("Q3-0.6B-Q8", "Qwen3-0.6B__q8_0", "Qwen3-0.6B__q8_0.gguf", "qwen"),
    ModelSpec("Q3-1.7B-F16", "Qwen3-1.7B__f16", "Qwen3-1.7B__f16.gguf", "qwen"),
    ModelSpec("Q3-1.7B-Q8", "Qwen3-1.7B__q8_0", "Qwen3-1.7B__q8_0.gguf", "qwen"),
]


@dataclass(frozen=True)
class Scenario:
    name: str
    method: str
    phase: str


def selected_scenarios(methods: list[str], phases: list[str]) -> list[Scenario]:
    scenarios: list[Scenario] = []
    if "cpu" in methods:
        scenarios.append(Scenario("cpu", "cpu", "both"))
    for phase in ("prefill", "decode"):
        if phase not in phases:
            continue
        for method in ("fcfs", "knapsack", "ilp"):
            if method in methods:
                scenarios.append(Scenario(f"{method}_{phase}", method, phase))
    return scenarios


def selected_plans(
    specs: list[ModelSpec],
    methods: list[str],
    phases: list[str],
    scenario_specs: list[str],
) -> list[tuple[ModelSpec, Scenario]]:
    if not scenario_specs:
        scenarios = selected_scenarios(methods, phases)
        return [(spec, scenario) for spec in specs for scenario in scenarios]

    by_stem = {spec.stem: spec for spec in specs}
    plans = []
    seen = set()
    for value in scenario_specs:
        try:
            stem, method, phase = value.rsplit(":", 2)
        except ValueError as exc:
            raise SystemExit(
                f"invalid --scenario-specs value {value!r}; expected model:method:phase"
            ) from exc
        if stem not in by_stem:
            raise SystemExit(f"unknown or filtered model in --scenario-specs: {stem}")
        if method not in ("cpu", "fcfs", "knapsack", "ilp"):
            raise SystemExit(f"invalid method in --scenario-specs: {method}")
        if phase not in ("prefill", "decode"):
            raise SystemExit(f"invalid phase in --scenario-specs: {phase}")
        key = (stem, method, phase)
        if key in seen:
            raise SystemExit(f"duplicate --scenario-specs entry: {value}")
        seen.add(key)
        plans.append((by_stem[stem], Scenario(f"{method}_{phase}", method, phase)))
    return plans


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise argparse.ArgumentTypeError(
            "run id must use 1-80 letters, digits, '.', '_' or '-'"
        )
    return value


def run_command(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        timeout=timeout,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def text_command(cmd: list[str], cwd: Path | None = None) -> str:
    proc = run_command(cmd, cwd=cwd, timeout=30)
    output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace").strip()
    return output


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def atomic_install_config(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".date27_tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def find_model(spec: ModelSpec) -> Path | None:
    candidates = [
        REMOTE_MODELS / spec.filename,
        REMOTE_MODELS / (spec.stem.replace("__", "-") + ".gguf"),
        REMOTE_MODELS / (spec.stem.replace("__", "_") + ".gguf"),
    ]
    # The first candidate is canonical; the alternatives handle older naming.
    for candidate in candidates:
        if candidate.exists():
            return candidate
    wanted = {candidate.name.lower() for candidate in candidates}
    for candidate in REMOTE_MODELS.glob("*.gguf"):
        if candidate.name.lower() in wanted:
            return candidate
    return None


def find_prompt(spec: ModelSpec, prompt_tokens: int) -> Path | None:
    candidates = [
        REMOTE_PROMPTS / spec.prompt_family / f"prompt-{prompt_tokens}.txt",
        REMOTE_PROMPTS / f"prompt-{prompt_tokens}.txt",
        REMOTE_PROMPTS / "prompts" / f"prompt-{prompt_tokens}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def optimized_config_path(spec: ModelSpec, scenario: Scenario, prompt_tokens: int) -> Path:
    config_dir = REMOTE_KNAPSACK_CONFIGS if scenario.method == "knapsack" else REMOTE_ILP_CONFIGS
    mode = f"{scenario.phase}_primary"
    return config_dir / f"{spec.stem}__prefill{prompt_tokens}__{mode}.json"


def make_scenario_config(
    spec: ModelSpec,
    scenario: Scenario,
    prompt_tokens: int,
    fcfs_budget_mib: int = 0,
) -> tuple[dict[str, Any], str]:
    base = read_json(REMOTE_BASE_CONFIG)
    if scenario.method == "cpu":
        base["loaded_nodes"] = []
        base["offload_nodes"] = []
        base["prefill_offload_nodes"] = []
        base["ac_layout_perf_nodes"] = []
        base["ac_layout_perf_nodes_prefill"] = []
        base["regex"] = True
        return base, str(REMOTE_BASE_CONFIG)

    if scenario.method == "fcfs":
        base["loaded_nodes"] = []
        base["offload_nodes"] = []
        base["prefill_offload_nodes"] = []
        base["ac_layout_perf_nodes"] = []
        base["ac_layout_perf_nodes_prefill"] = []
        base["regex"] = True
        if scenario.phase == "prefill":
            base["prefill_offload_nodes"] = [".*"]
            base["ac_layout_perf_nodes"] = [".*"]
            base["ac_layout_perf_nodes_prefill"] = [".*"]
        else:
            base["offload_nodes"] = [".*"]
            base["ac_layout_perf_nodes"] = [".*"]
        if fcfs_budget_mib > 0:
            # Admit MMs in graph order until this budget; an MM that would exceed
            # it stays on the CPU (per-operator fallback in the backend guard).
            base["max_npu_memory_mib"] = int(fcfs_budget_mib)
        return base, f"generated:{scenario.name}"

    source = optimized_config_path(spec, scenario, prompt_tokens)
    config = read_json(source)
    if scenario.phase == "decode":
        # Match the controlled rebuttal protocol: isolate decode placement while
        # keeping the solver-selected loaded_nodes and per-op controls.
        config["prefill_offload_nodes"] = []
        config["offload_nodes"] = []
        config["regex"] = True
    return config, str(source)


def thermal_snapshot() -> dict[str, float]:
    result: dict[str, float] = {}
    for type_path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/type")):
        zone = type_path.parent
        try:
            name = type_path.read_text().strip()
            milli_c = float((zone / "temp").read_text().strip())
        except (OSError, ValueError):
            continue
        result[name] = milli_c / 1000.0
    return result


def max_temperature(snapshot: dict[str, float]) -> float | None:
    return max(snapshot.values()) if snapshot else None


def wait_for_temperature(max_c: float, timeout_s: float, poll_s: float) -> dict[str, float]:
    deadline = time.monotonic() + timeout_s
    while True:
        snapshot = thermal_snapshot()
        current = max_temperature(snapshot)
        if current is None or current <= max_c:
            return snapshot
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"board did not cool below {max_c:.1f} C; current max={current:.1f} C"
            )
        print(f"    cooling: max={current:.1f} C, target<={max_c:.1f} C", flush=True)
        time.sleep(poll_s)


def governor_snapshot() -> dict[str, str]:
    result: dict[str, str] = {}
    root = Path("/sys/devices/system/cpu/cpufreq")
    for path in sorted(root.glob("policy*/scaling_governor")):
        try:
            result[path.parent.name] = path.read_text().strip()
        except OSError:
            pass
    return result


def nofile_snapshot() -> dict[str, int]:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {"soft": soft, "hard": hard}


def collect_environment() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "captured_utc": utc_now(),
        "hostname": text_command(["hostname"]),
        "uname": text_command(["uname", "-a"]),
        "git_commit": text_command(["git", "rev-parse", "HEAD"], cwd=REMOTE_REPO),
        "git_status_short": text_command(["git", "status", "--short"], cwd=REMOTE_REPO),
        "governors": governor_snapshot(),
        "rlimit_nofile": nofile_snapshot(),
        "temperatures_c": thermal_snapshot(),
        "paths": {
            "repo": str(REMOTE_REPO),
            "models": str(REMOTE_MODELS),
            "prompts": str(REMOTE_PROMPTS),
            "binary": str(REMOTE_BINARY),
            "base_config": str(REMOTE_BASE_CONFIG),
            "active_config": str(REMOTE_ACTIVE_CONFIG),
            "knapsack_configs": str(REMOTE_KNAPSACK_CONFIGS),
            "ilp_configs": str(REMOTE_ILP_CONFIGS),
        },
    }
    if REMOTE_BINARY.exists():
        metadata["binary_sha256"] = sha256_file(REMOTE_BINARY)
        stat = REMOTE_BINARY.stat()
        metadata["binary_size"] = stat.st_size
        metadata["binary_mtime_ns"] = stat.st_mtime_ns
    for version_path in (
        Path("/sys/kernel/debug/rknpu/version"),
        Path("/proc/rknpu/version"),
    ):
        try:
            metadata["rknpu_version"] = version_path.read_text().strip()
            break
        except OSError:
            continue
    return metadata


def parse_perf(output: str) -> dict[str, float | int | None]:
    prefill = PREFILL_RE.search(output)
    decode = DECODE_RE.search(output)
    return {
        "prefill_ms": float(prefill.group(1)) if prefill else None,
        "prefill_tokens": int(prefill.group(2)) if prefill else None,
        "prefill_tps": float(prefill.group(3)) if prefill else None,
        "decode_ms": float(decode.group(1)) if decode else None,
        "decode_runs": int(decode.group(2)) if decode else None,
        "decode_tps": float(decode.group(3)) if decode else None,
    }


def t_critical_95(n: int) -> float:
    # Two-sided Student-t 0.975 quantiles for df=1..30; normal approximation later.
    values = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
        2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
        2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ]
    if n < 2:
        return 0.0
    df = n - 1
    return values[df - 1] if df <= len(values) else 1.96


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "stdev": None,
            "min": None,
            "max": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = statistics.mean(values)
    stdev = statistics.stdev(values) if len(values) >= 2 else 0.0
    margin = t_critical_95(len(values)) * stdev / math.sqrt(len(values)) if len(values) >= 2 else 0.0
    return {
        "n": len(values),
        "mean": mean,
        "median": statistics.median(values),
        "stdev": stdev,
        "min": min(values),
        "max": max(values),
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def scenario_metric(record: dict[str, Any]) -> tuple[str, float | None]:
    phase = record["phase"]
    if phase == "prefill":
        return "prefill_tps", record.get("prefill_tps")
    if phase == "decode":
        return "decode_tps", record.get("decode_tps")
    raise ValueError(f"CPU records must be expanded by phase, got {phase}")


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def successful_keys(records: list[dict[str, Any]]) -> set[tuple[str, str, int]]:
    result = set()
    for record in records:
        if record.get("returncode") != 0:
            continue
        if record["scenario"] == "cpu":
            ok = record.get("prefill_tps") is not None and record.get("decode_tps") is not None
        elif record["phase"] == "prefill":
            ok = record.get("prefill_tps") is not None
        else:
            ok = record.get("decode_tps") is not None
        if ok:
            result.add((record["model_stem"], record["scenario"], int(record["round"])))
    return result


def expanded_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    for record in records:
        if record["scenario"] != "cpu":
            expanded.append(record)
            continue
        for phase in ("prefill", "decode"):
            clone = dict(record)
            clone["phase"] = phase
            clone["scenario"] = f"cpu_{phase}"
            expanded.append(clone)
    return expanded


def write_reports(output_dir: Path, records: list[dict[str, Any]]) -> None:
    expanded = expanded_records(records)
    summary_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in expanded:
        key = (record["model_stem"], record["method"], record["phase"])
        groups.setdefault(key, []).append(record)
    for (model_stem, method, phase), rows in sorted(groups.items()):
        metric_name = f"{phase}_tps"
        values = [float(row[metric_name]) for row in rows if row.get(metric_name) is not None and row.get("returncode") == 0]
        desc = describe(values)
        summary_rows.append({
            "model_label": rows[0]["model_label"],
            "model_stem": model_stem,
            "method": method,
            "phase": phase,
            "metric": metric_name,
            **desc,
        })

    comparisons: list[dict[str, Any]] = []
    comparison_specs = [
        ("knapsack", "cpu"),
        ("knapsack", "fcfs"),
        ("ilp", "cpu"),
        ("ilp", "fcfs"),
        ("ilp", "knapsack"),
    ]
    by_round: dict[tuple[str, str, str, int], float] = {}
    label_by_stem: dict[str, str] = {}
    for record in expanded:
        metric = f"{record['phase']}_tps"
        value = record.get(metric)
        if value is None or record.get("returncode") != 0:
            continue
        label_by_stem[record["model_stem"]] = record["model_label"]
        by_round[(record["model_stem"], record["phase"], record["method"], int(record["round"]))] = float(value)
    stems = sorted({key[0] for key in by_round})
    for stem in stems:
        for phase in ("prefill", "decode"):
            for method, baseline in comparison_specs:
                pairs = []
                percentages = []
                for round_idx in sorted({key[3] for key in by_round if key[0] == stem and key[1] == phase}):
                    left = by_round.get((stem, phase, method, round_idx))
                    right = by_round.get((stem, phase, baseline, round_idx))
                    if left is None or right is None:
                        continue
                    pairs.append(left - right)
                    if right != 0:
                        percentages.append((left / right - 1.0) * 100.0)
                if not pairs:
                    continue
                diff_desc = describe(pairs)
                pct_desc = describe(percentages)
                comparisons.append({
                    "model_label": label_by_stem.get(stem, stem),
                    "model_stem": stem,
                    "phase": phase,
                    "method": method,
                    "baseline": baseline,
                    "paired_n": diff_desc["n"],
                    "delta_tps_mean": diff_desc["mean"],
                    "delta_tps_stdev": diff_desc["stdev"],
                    "delta_tps_ci95_low": diff_desc["ci95_low"],
                    "delta_tps_ci95_high": diff_desc["ci95_high"],
                    "speedup_percent_mean": pct_desc["mean"],
                    "speedup_percent_stdev": pct_desc["stdev"],
                    "speedup_percent_ci95_low": pct_desc["ci95_low"],
                    "speedup_percent_ci95_high": pct_desc["ci95_high"],
                })

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output_dir / "runs.csv", records)
    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "comparisons.csv", comparisons)
    atomic_write_json(
        output_dir / "report.json",
        {"summary": summary_rows, "paired_comparisons": comparisons},
    )
    with open(output_dir / "summary.md", "w", encoding="utf-8") as handle:
        handle.write("# DATE 2027 P0 Controlled Throughput Results\n\n")
        handle.write("| Model | Method | Phase | n | Mean TPS | Std | 95% CI |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|\n")
        for row in summary_rows:
            if row["mean"] is None:
                continue
            handle.write(
                f"| {row['model_label']} | {row['method']} | {row['phase']} | "
                f"{row['n']} | {row['mean']:.4f} | {row['stdev']:.4f} | "
                f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] |\n"
            )
        handle.write("\n## Paired Comparisons\n\n")
        handle.write("| Model | Phase | Method vs baseline | n | Mean delta TPS | Mean speedup | 95% CI speedup |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|\n")
        for row in comparisons:
            handle.write(
                f"| {row['model_label']} | {row['phase']} | {row['method']} vs {row['baseline']} | "
                f"{row['paired_n']} | {row['delta_tps_mean']:.4f} | "
                f"{row['speedup_percent_mean']:.2f}% | "
                f"[{row['speedup_percent_ci95_low']:.2f}%, {row['speedup_percent_ci95_high']:.2f}%] |\n"
            )


def validate_remote_inputs(
    specs: list[ModelSpec],
    scenarios: list[Scenario],
    prompt_tokens: int,
) -> list[dict[str, Any]]:
    rows = []
    for spec in specs:
        model = find_model(spec)
        prompt = find_prompt(spec, prompt_tokens)
        for scenario in scenarios:
            config_path = None
            config_ok = True
            if scenario.method in ("knapsack", "ilp"):
                config_path = optimized_config_path(spec, scenario, prompt_tokens)
                config_ok = config_path.exists()
            rows.append({
                "model": spec.label,
                "stem": spec.stem,
                "scenario": scenario.name,
                "model_ok": model is not None,
                "prompt_ok": prompt is not None,
                "config_ok": config_ok,
                "model_path": str(model) if model else None,
                "prompt_path": str(prompt) if prompt else None,
                "config_path": str(config_path) if config_path else None,
            })
    return rows


def validate_remote_plans(
    plans: list[tuple[ModelSpec, Scenario]], prompt_tokens: int
) -> list[dict[str, Any]]:
    rows = []
    for spec, scenario in plans:
        model = find_model(spec)
        prompt = find_prompt(spec, prompt_tokens)
        config_path = None
        config_ok = True
        if scenario.method in ("knapsack", "ilp"):
            config_path = optimized_config_path(spec, scenario, prompt_tokens)
            config_ok = config_path.exists()
        rows.append({
            "model": spec.label,
            "stem": spec.stem,
            "scenario": scenario.name,
            "model_ok": model is not None,
            "prompt_ok": prompt is not None,
            "config_ok": config_ok,
            "model_path": str(model) if model else None,
            "prompt_path": str(prompt) if prompt else None,
            "config_path": str(config_path) if config_path else None,
        })
    return rows


def run_trial(
    spec: ModelSpec,
    scenario: Scenario,
    round_idx: int,
    order_idx: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    model = find_model(spec)
    prompt = find_prompt(spec, args.prompt_tokens)
    if model is None or prompt is None:
        raise FileNotFoundError(f"missing model or prompt for {spec.stem}")
    config, config_source = make_scenario_config(spec, scenario, args.prompt_tokens, args.fcfs_budget_mib)
    atomic_install_config(REMOTE_ACTIVE_CONFIG, config)

    config_dir = output_dir / "configs" / spec.stem
    config_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = config_dir / f"{scenario.name}.json"
    atomic_write_json(config_snapshot, config)

    if args.cooldown_seconds > 0:
        time.sleep(args.cooldown_seconds)
    thermal_before = wait_for_temperature(
        args.max_temperature_c,
        args.temperature_timeout_seconds,
        args.temperature_poll_seconds,
    )

    cache_status = "disabled"
    if args.drop_caches_command:
        cache_proc = run_command(
            shlex.split(args.drop_caches_command),
            cwd=REMOTE_REPO,
            timeout=180,
        )
        cache_status = (
            "ok" if cache_proc.returncode == 0 else
            f"failed:{(cache_proc.stdout + cache_proc.stderr).decode('utf-8', errors='replace').strip()}"
        )

    env = os.environ.copy()
    if scenario.method == "cpu":
        env["NPU_PREFILL"] = "0"
        env["NPU_DECODE"] = "0"
    else:
        env["NPU_PREFILL"] = "1" if scenario.phase == "prefill" else "0"
        env["NPU_DECODE"] = "1" if scenario.phase == "decode" else "0"
    command = [
        "taskset", "-c", args.cpu_cores,
        str(REMOTE_BINARY),
        "-m", str(model),
        "-f", str(prompt),
        "-n", str(args.decode_tokens),
        "-t", str(args.threads),
        # The upgraded llama.cpp defaults n_ctx to the model's training length (131072 for
        # Llama-3.2) instead of 4096; the KV cache then dwarfs RAM and prefill throughput
        # drops 3-4x. Pin it to the value the published campaign ran with.
        "-c", "4096",
        "-no-cnv",
        "--ignore-eos",
        "--no-repack",
        "--seed", str(args.seed),
    ]
    started_utc = utc_now()
    started = time.monotonic()
    try:
        proc = run_command(
            command,
            cwd=REMOTE_REPO,
            env=env,
            timeout=args.timeout_seconds,
        )
        returncode = proc.returncode
        output_bytes = proc.stdout + proc.stderr
        timeout_note = None
    except subprocess.TimeoutExpired as exc:
        returncode = None
        stdout = exc.stdout or b""
        stderr = exc.stderr or b""
        output_bytes = stdout + stderr
        timeout_note = f"timeout after {args.timeout_seconds}s"
    wall_seconds = time.monotonic() - started
    output = output_bytes.decode("utf-8", errors="replace")
    if timeout_note:
        output += f"\n[{timeout_note}]\n"
    perf = parse_perf(output)
    thermal_after = thermal_snapshot()

    log_dir = output_dir / "logs" / spec.stem
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"round{round_idx:02d}__order{order_idx:02d}__{scenario.name}.log"
    log_path.write_text(output, encoding="utf-8", errors="replace")
    return {
        "run_id": args.run_id,
        "timestamp_utc": started_utc,
        "model_label": spec.label,
        "model_stem": spec.stem,
        "model_path": str(model),
        "model_size_bytes": model.stat().st_size,
        "prompt_path": str(prompt),
        "prompt_sha256": sha256_file(prompt),
        "prompt_requested_tokens": args.prompt_tokens,
        "decode_requested_tokens": args.decode_tokens,
        "scenario": scenario.name,
        "method": scenario.method,
        "phase": scenario.phase,
        "round": round_idx,
        "order_in_round": order_idx,
        "returncode": returncode,
        "timeout_note": timeout_note,
        "wall_seconds": wall_seconds,
        "prefill_ms": perf["prefill_ms"],
        "prefill_tokens": perf["prefill_tokens"],
        "prefill_tps": perf["prefill_tps"],
        "decode_ms": perf["decode_ms"],
        "decode_runs": perf["decode_runs"],
        "decode_tps": perf["decode_tps"],
        "temperature_before_c": thermal_before,
        "temperature_after_c": thermal_after,
        "max_temperature_before_c": max_temperature(thermal_before),
        "max_temperature_after_c": max_temperature(thermal_after),
        "governors": governor_snapshot(),
        "rlimit_nofile": nofile_snapshot(),
        "cache_status": cache_status,
        "config_source": config_source,
        "config_sha256": sha256_file(config_snapshot),
        "config_snapshot": str(config_snapshot),
        "binary_sha256": sha256_file(REMOTE_BINARY),
        "command": shlex.join(command),
        "environment": {
            "NPU_PREFILL": env["NPU_PREFILL"],
            "NPU_DECODE": env["NPU_DECODE"],
        },
        "log_path": str(log_path),
    }


def filter_models(filters: list[str]) -> list[ModelSpec]:
    if not filters:
        return MODELS
    lowered = [value.lower() for value in filters]
    return [
        spec for spec in MODELS
        if any(value in spec.label.lower() or value in spec.stem.lower() for value in lowered)
    ]


def worker_main(args: argparse.Namespace) -> int:
    global REMOTE_KNAPSACK_CONFIGS, REMOTE_ILP_CONFIGS
    REMOTE_KNAPSACK_CONFIGS = Path(args.remote_knapsack_configs)
    REMOTE_ILP_CONFIGS = Path(args.remote_ilp_configs)
    if Path.cwd().resolve() != REMOTE_REPO.resolve():
        os.chdir(REMOTE_REPO)
    specs = filter_models(args.models)
    plans = selected_plans(specs, args.methods, args.phases, args.scenario_specs)
    if not specs:
        raise SystemExit("No non-Phi model matched --models.")
    if not plans:
        raise SystemExit("No scenarios selected.")

    nofile = nofile_snapshot()
    if nofile != {"soft": NOFILE_LIMIT, "hard": NOFILE_LIMIT}:
        raise SystemExit(
            f"RLIMIT_NOFILE must be {NOFILE_LIMIT}/{NOFILE_LIMIT}, got "
            f"{nofile['soft']}/{nofile['hard']}. Start the worker with "
            f"'ulimit -HSn {NOFILE_LIMIT}'."
        )

    checks = validate_remote_plans(plans, args.prompt_tokens)
    bad = [row for row in checks if not row["model_ok"] or not row["prompt_ok"] or not row["config_ok"]]
    print(f"Execution host : {text_command(['hostname'])}")
    print(f"Remote repo    : {REMOTE_REPO}")
    print(f"Models         : {len(specs)}")
    print(f"Configurations : {len(plans)}")
    print(f"Rounds         : {args.runs}")
    print(f"Trials planned : {len(plans) * args.runs}")
    print(f"Temperature    : <= {args.max_temperature_c:.1f} C before every trial")
    print(f"RLIMIT_NOFILE  : {nofile['soft']}/{nofile['hard']}")
    print(f"Governors      : {governor_snapshot()}")
    for row in bad:
        print(
            f"MISSING {row['model']} {row['scenario']}: "
            f"model={row['model_ok']} prompt={row['prompt_ok']} config={row['config_ok']} "
            f"config_path={row['config_path']}"
        )
    if bad:
        return 2

    if args.dry_run:
        for spec in specs:
            model = find_model(spec)
            prompt = find_prompt(spec, args.prompt_tokens)
            print(f"OK {spec.label:12s} model={model.name if model else '?'} prompt={prompt}")
        return 0

    governors = governor_snapshot()
    if args.require_governor != "any":
        wrong = {policy: value for policy, value in governors.items() if value != args.require_governor}
        if wrong:
            raise SystemExit(
                f"Governor requirement failed: expected {args.require_governor}, got {wrong}. "
                "Set the governor before running or pass --require-governor any."
            )

    output_dir = REMOTE_RESULTS_ROOT / args.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(metadata_dir / "environment_board.json", collect_environment())
    atomic_write_json(metadata_dir / "input_check.json", checks)
    atomic_write_json(metadata_dir / "arguments.json", vars(args))

    records_path = output_dir / "runs.jsonl"
    records = load_records(records_path)
    completed = successful_keys(records)
    backup_path = REMOTE_ACTIVE_CONFIG.with_suffix(
        REMOTE_ACTIVE_CONFIG.suffix + f".date27_backup_{os.getpid()}"
    )
    lock_path = REMOTE_REPO / "scripts/.date27_p0.lock"
    lock_handle = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another DATE27 experiment holds {lock_path}")

    if REMOTE_ACTIVE_CONFIG.exists():
        shutil.copy2(REMOTE_ACTIVE_CONFIG, backup_path)
        shutil.copy2(REMOTE_ACTIVE_CONFIG, metadata_dir / "active_config_before.json")
    try:
        with open(records_path, "a", encoding="utf-8") as records_handle:
            trial_number = 0
            scenarios_by_stem: dict[str, list[Scenario]] = {}
            for planned_spec, scenario in plans:
                scenarios_by_stem.setdefault(planned_spec.stem, []).append(scenario)
            total = len(plans) * args.runs
            for spec in specs:
                spec_scenarios = scenarios_by_stem.get(spec.stem, [])
                if not spec_scenarios:
                    continue
                stable = int(hashlib.sha256(spec.stem.encode()).hexdigest()[:8], 16)
                for round_idx in range(1, args.runs + 1):
                    order = list(spec_scenarios)
                    random.Random(args.order_seed + stable + round_idx).shuffle(order)
                    for order_idx, scenario in enumerate(order, 1):
                        trial_number += 1
                        key = (spec.stem, scenario.name, round_idx)
                        if key in completed and not args.force:
                            print(f"[{trial_number}/{total}] resume-skip {spec.label} r{round_idx} {scenario.name}")
                            continue
                        print(f"[{trial_number}/{total}] {spec.label} r{round_idx} {scenario.name}", flush=True)
                        record = run_trial(
                            spec, scenario, round_idx, order_idx, args, output_dir
                        )
                        records_handle.write(json.dumps(record, sort_keys=True) + "\n")
                        records_handle.flush()
                        os.fsync(records_handle.fileno())
                        records.append(record)
                        metric = (
                            record.get("prefill_tps") if scenario.phase == "prefill"
                            else record.get("decode_tps") if scenario.phase == "decode"
                            else (record.get("prefill_tps"), record.get("decode_tps"))
                        )
                        print(
                            f"    ret={record['returncode']} metric={metric} "
                            f"temp={record['max_temperature_before_c']}->{record['max_temperature_after_c']} C",
                            flush=True,
                        )
                        write_reports(output_dir, records)
    finally:
        if backup_path.exists():
            shutil.copy2(backup_path, REMOTE_ACTIVE_CONFIG)
            backup_path.unlink()
            print(f"Restored {REMOTE_ACTIVE_CONFIG}")
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()

    write_reports(output_dir, records)
    print(f"Remote results: {output_dir}")
    return 0


def ssh_text(host: str, remote_command: str) -> str:
    proc = run_command(["ssh", host, remote_command], timeout=60)
    output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ssh {host} failed ({proc.returncode}): {output.strip()}")
    return output.strip()


def reference_snapshot(host: str) -> dict[str, Any]:
    command = (
        f"cd {REMOTE_REPO} && "
        "printf 'hostname=' && hostname && "
        "printf 'commit=' && git rev-parse HEAD && "
        "printf 'uname=' && uname -a && "
        "printf 'binary=' && stat -c '%n %y %s' build/bin/llama-completion"
    )
    return {
        "role": "reference-only; no benchmark commands were executed",
        "host_alias": host,
        "captured_utc": utc_now(),
        "raw": ssh_text(host, command),
    }


def collect_remote_results(host: str, remote_dir: Path, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    remote = subprocess.Popen(
        ["ssh", host, "tar", "-C", str(remote_dir), "-czf", "-", "."],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert remote.stdout is not None
    local = subprocess.run(
        ["tar", "-xzf", "-", "-C", str(local_dir)],
        stdin=remote.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    remote.stdout.close()
    remote_stderr = remote.stderr.read().decode("utf-8", errors="replace") if remote.stderr else ""
    remote_code = remote.wait()
    if remote_code != 0 or local.returncode != 0:
        local_stderr = local.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"result collection failed: ssh={remote_code} tar={local.returncode}; "
            f"remote={remote_stderr.strip()} local={local_stderr.strip()}"
        )


def controller_main(args: argparse.Namespace) -> int:
    if args.host != EXECUTION_HOST:
        raise SystemExit(f"Experiments are restricted to SSH host '{EXECUTION_HOST}'.")
    if args.reference_host != REFERENCE_HOST:
        raise SystemExit(f"Reference snapshots are restricted to SSH host '{REFERENCE_HOST}'.")

    local_script = Path(__file__).resolve()
    script_bytes = local_script.read_bytes()
    print(f"Execution host : {args.host}")
    print(f"Reference host : {args.reference_host} (read-only metadata)")
    print(f"Controller SHA : {hashlib.sha256(script_bytes).hexdigest()}")
    print(f"{EXECUTION_HOST}:")
    print(ssh_text(args.host, f"cd {REMOTE_REPO} && hostname && (git rev-parse --short HEAD 2>/dev/null || echo no-git) && uname -a"))
    try:
        ref = reference_snapshot(args.reference_host)
        print(f"{REFERENCE_HOST} reference:")
        print(ref["raw"])
    except Exception as exc:                      # 参考机不可达不应阻塞实验
        ref = {"raw": f"unavailable: {exc}", "host": args.reference_host}
        print(f"{REFERENCE_HOST} reference: unavailable ({exc})")

    local_output = Path(args.local_output_root) / args.run_id
    remote_output = REMOTE_RESULTS_ROOT / args.run_id
    if args.collect_only:
        collect_remote_results(args.host, remote_output, local_output)
        atomic_write_json(local_output / "metadata/reference_board_alt.json", ref)
        print(f"Collected: {local_output}")
        return 0

    worker_args = [
        "--remote-worker",
        "--run-id", args.run_id,
        "--runs", str(args.runs),
        "--prompt-tokens", str(args.prompt_tokens),
        "--decode-tokens", str(args.decode_tokens),
        "--threads", str(args.threads),
        "--cpu-cores", args.cpu_cores,
        "--timeout-seconds", str(args.timeout_seconds),
        "--max-temperature-c", str(args.max_temperature_c),
        "--temperature-timeout-seconds", str(args.temperature_timeout_seconds),
        "--temperature-poll-seconds", str(args.temperature_poll_seconds),
        "--cooldown-seconds", str(args.cooldown_seconds),
        "--seed", str(args.seed),
        "--order-seed", str(args.order_seed),
        "--require-governor", args.require_governor,
        "--remote-knapsack-configs", args.remote_knapsack_configs,
        "--remote-ilp-configs", args.remote_ilp_configs,
        "--methods", *args.methods,
        "--phases", *args.phases,
    ]
    if args.models:
        worker_args.extend(["--models", *args.models])
    if args.scenario_specs:
        worker_args.extend(["--scenario-specs", *args.scenario_specs])
    if args.drop_caches_command:
        worker_args.extend(["--drop-caches-command", args.drop_caches_command])
    if args.dry_run:
        worker_args.append("--dry-run")
    if args.force:
        worker_args.append("--force")
    if args.fcfs_budget_mib:
        worker_args.extend(["--fcfs-budget-mib", str(args.fcfs_budget_mib)])

    worker_command = ["python3", "-", *worker_args]
    remote_command = (
        f"cd {shlex.quote(str(REMOTE_REPO))} && "
        f"ulimit -HSn {NOFILE_LIMIT} && ulimit -c unlimited && "
        + shlex.join(worker_command)
    )
    command = ["ssh", args.host, remote_command]
    print("Starting remote worker...", flush=True)
    proc = subprocess.run(command, input=script_bytes, check=False)
    if proc.returncode != 0:
        return proc.returncode
    if args.dry_run:
        return 0

    collect_remote_results(args.host, remote_output, local_output)
    atomic_write_json(local_output / "metadata/reference_board_alt.json", ref)
    atomic_write_json(
        local_output / "metadata/controller.json",
        {
            "captured_utc": utc_now(),
            "controller_path": str(local_script),
            "controller_sha256": hashlib.sha256(script_bytes).hexdigest(),
            "execution_host": args.host,
            "reference_host": args.reference_host,
        },
    )
    print(f"Collected: {local_output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--host", default=EXECUTION_HOST, choices=[EXECUTION_HOST])
    parser.add_argument("--reference-host", default=REFERENCE_HOST, choices=[REFERENCE_HOST])
    parser.add_argument("--run-id", type=safe_run_id, default="date27-p0-main")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument(
        "--scenario-specs",
        nargs="*",
        default=[],
        metavar="MODEL:METHOD:PHASE",
        help="Run only the listed model/method/phase configurations.",
    )
    parser.add_argument(
        "--methods", nargs="+", choices=["cpu", "fcfs", "knapsack", "ilp"],
        default=["cpu", "fcfs", "knapsack", "ilp"],
    )
    parser.add_argument(
        "--phases", nargs="+", choices=["prefill", "decode"],
        default=["prefill", "decode"],
    )
    parser.add_argument("--prompt-tokens", type=int, default=100)
    parser.add_argument("--decode-tokens", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-cores", default="4-7")
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--max-temperature-c", type=float, default=55.0)
    parser.add_argument("--temperature-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--temperature-poll-seconds", type=float, default=10.0)
    parser.add_argument("--cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1, help="llama.cpp RNG seed")
    parser.add_argument("--order-seed", type=int, default=1332)
    parser.add_argument(
        "--require-governor", choices=["any", "performance", "ondemand", "schedutil"],
        default="performance",
    )
    parser.add_argument(
        "--drop-caches-command", default="",
        help="Optional non-interactive command run before each trial; disabled by default",
    )
    parser.add_argument("--local-output-root", default="DATE27/results/p0")
    parser.add_argument(
        "--remote-knapsack-configs",
        default=str(REMOTE_KNAPSACK_CONFIGS),
    )
    parser.add_argument(
        "--remote-ilp-configs",
        default=str(REMOTE_ILP_CONFIGS),
    )
    parser.add_argument(
        "--fcfs-budget-mib", type=int, default=0,
        help="If >0, FCFS configs carry max_npu_memory_mib so the backend admits MMs only up to this budget",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="rerun completed trial keys")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")
    if args.prompt_tokens < 1 or args.decode_tokens < 1:
        raise SystemExit("token counts must be >= 1")
    return worker_main(args) if args.remote_worker else controller_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
