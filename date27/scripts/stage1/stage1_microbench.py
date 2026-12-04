#!/usr/bin/env python3
"""Run DATE 2027 Stage 1 as warmed-up CPU/RKNPU MM microbenchmarks.

Each globally unique (weight type, M, K, N) shape is measured once on the CPU
and under every supported RKNPU core-count/layout setting. Graph construction,
tensor allocation, weight conversion, and warm-up runs are outside the timed
region. The worker is temperature-gated, resumable, and writes one durable JSON
record after each benchmark process.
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
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO = Path(os.environ.get("RKNN_REPO", "/path/to/llama.cpp-rknn"))
BINARY = REPO / "build/bin/date27-mm-bench"
CHECKPOINTS = REPO / "date27/data/checkpoints"
RESULTS_ROOT = REPO / "results/stage1"
NOFILE_LIMIT = 100_000
RESULT_PREFIX = "DATE27_MM_BENCH_JSON "


@dataclass(frozen=True)
class ModelSpec:
    label: str
    stem: str


MODELS = (
    ModelSpec("G-1B-F16", "gemma-3-1b-pt__f16"),
    ModelSpec("G-1B-Q8", "gemma-3-1b-pt__q8_0"),
    ModelSpec("G-4B-F16", "gemma-3-4b-pt__f16"),
    ModelSpec("G-4B-Q8", "gemma-3-4b-pt__q8_0"),
    ModelSpec("L-1B-F16", "Llama-3.2-1B-Instruct__f16"),
    ModelSpec("L-1B-Q8", "Llama-3.2-1B-Instruct__q8_0"),
    ModelSpec("L-3B-F16", "Llama-3.2-3B-Instruct__f16"),
    ModelSpec("L-3B-Q8", "Llama-3.2-3B-Instruct__q8_0"),
    ModelSpec("Q-0.5B-F16", "Qwen2.5-0.5B__f16"),
    ModelSpec("Q-0.5B-Q8", "Qwen2.5-0.5B__q8_0"),
    ModelSpec("Q-1.5B-F16", "Qwen2.5-1.5B__f16"),
    ModelSpec("Q-1.5B-Q8", "Qwen2.5-1.5B__q8_0"),
    ModelSpec("Q-3B-F16", "Qwen2.5-3B__f16"),
    ModelSpec("Q-3B-Q8", "Qwen2.5-3B__q8_0"),
    ModelSpec("Q3-0.6B-F16", "Qwen3-0.6B__f16"),
    ModelSpec("Q3-0.6B-Q8", "Qwen3-0.6B__q8_0"),
    ModelSpec("Q3-1.7B-F16", "Qwen3-1.7B__f16"),
    ModelSpec("Q3-1.7B-Q8", "Qwen3-1.7B__q8_0"),
)


@dataclass(frozen=True, order=True)
class Shape:
    weight_type: str
    m: int
    k: int
    n: int

    @property
    def geometry(self) -> str:
        return f"{self.m},{self.k},{self.n}"


@dataclass(frozen=True)
class GeometryUse:
    model: str
    model_stem: str
    phase: str
    name: str
    shape: Shape
    nodes: tuple[str, ...]
    checkpoint_layout: str


@dataclass(frozen=True)
class Task:
    shape: Shape
    backend: str
    core_mask: int | None = None
    layout: str | None = None

    @property
    def key(self) -> str:
        suffix = "cpu" if self.backend == "cpu" else f"npu-c{self.core_mask}-{self.layout}"
        return f"{self.shape.weight_type}-{self.shape.m}x{self.shape.k}x{self.shape.n}-{suffix}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def checkpoint_path(stem: str, phase: str, prompt_tokens: int) -> Path:
    prefix = f"checkpoint_prefill-{prompt_tokens}-" if phase == "prefill" else "checkpoint_"
    return CHECKPOINTS / f"{prefix}{stem}.gguf.json"


def load_uses(prompt_tokens: int, max_k: int) -> tuple[list[GeometryUse], list[dict[str, Any]]]:
    uses: list[GeometryUse] = []
    rejected: list[dict[str, Any]] = []
    for model in MODELS:
        weight_type = "q8_0" if model.stem.endswith("__q8_0") else "f16"
        for phase in ("decode", "prefill"):
            path = checkpoint_path(model.stem, phase, prompt_tokens)
            checkpoint = read_json(path)
            for category in checkpoint.get("categories", []):
                geometry = str(category.get("geometry", ""))
                try:
                    m, k, n = map(int, geometry.split(","))
                except ValueError:
                    rejected.append({"model_stem": model.stem, "phase": phase, "geometry": geometry, "reason": "invalid_geometry"})
                    continue
                reason = None
                if category.get("status") != "done":
                    reason = f"checkpoint_status_{category.get('status', 'missing')}"
                elif k > max_k:
                    reason = f"backend_limit_K_gt_{max_k}"
                elif not category.get("nodes"):
                    reason = "no_nodes"
                if reason:
                    rejected.append({"model_stem": model.stem, "phase": phase, "geometry": geometry, "reason": reason})
                    continue
                uses.append(GeometryUse(
                    model=model.label,
                    model_stem=model.stem,
                    phase=phase,
                    name=str(category.get("name") or geometry),
                    shape=Shape(weight_type, m, k, n),
                    nodes=tuple(map(str, category["nodes"])),
                    checkpoint_layout="perf" if category.get("ac_layout_perf") else "normal",
                ))
    return uses, rejected


def build_tasks(uses: list[GeometryUse], seed: int) -> list[Task]:
    shapes = sorted({use.shape for use in uses})
    tasks: list[Task] = []
    for shape in shapes:
        tasks.append(Task(shape, "cpu"))
        for core_mask in (1, 3, 7):
            for layout in ("normal", "perf"):
                tasks.append(Task(shape, "npu", core_mask, layout))
    random.Random(seed).shuffle(tasks)
    return tasks


def thermal_snapshot() -> dict[str, float]:
    result: dict[str, float] = {}
    for type_path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/type")):
        try:
            result[type_path.read_text().strip()] = float((type_path.parent / "temp").read_text()) / 1000.0
        except (OSError, ValueError):
            pass
    return result


def max_temp(snapshot: dict[str, float]) -> float | None:
    return max(snapshot.values()) if snapshot else None


def wait_for_temperature(limit: float, timeout: float, poll: float) -> dict[str, float]:
    deadline = time.monotonic() + timeout
    while True:
        snapshot = thermal_snapshot()
        current = max_temp(snapshot)
        if current is None or current <= limit:
            return snapshot
        if time.monotonic() >= deadline:
            raise TimeoutError(f"temperature remained above {limit} C: {current} C")
        print(f"cooling: {current:.1f} C > {limit:.1f} C", flush=True)
        time.sleep(poll)


def governor_snapshot() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor")):
        try:
            result[path.parent.name] = path.read_text().strip()
        except OSError:
            pass
    return result


def command_for(task: Task, args: argparse.Namespace) -> list[str]:
    return [
        "taskset", "-c", args.cpu_cores,
        str(BINARY),
        "--backend", task.backend,
        "--type", task.shape.weight_type,
        "--m", str(task.shape.m),
        "--k", str(task.shape.k),
        "--n", str(task.shape.n),
        "--threads", str(args.threads),
        "--warmups", str(args.warmups),
        "--runs", str(args.runs),
    ]


def run_task(task: Task, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    before = wait_for_temperature(args.max_temperature_c, args.temperature_timeout_seconds, args.temperature_poll_seconds)
    env = os.environ.copy()
    env["NPU_PREFILL"] = "1"
    env["NPU_DECODE"] = "1"
    if task.backend == "npu":
        benchmark_nodes = json.dumps(["^date27_mm_bench$"])
        env["OFFLOAD_NODES"] = benchmark_nodes
        env["PREFILL_OFFLOAD_NODES"] = benchmark_nodes
        env["LOADED_NODES"] = benchmark_nodes
        env["OP_NPU_CORES"] = "[]"
        env["npu_core_mask"] = str(task.core_mask)
        patterns = json.dumps([f"^{re.escape('date27_mm_bench')}$"] if task.layout == "perf" else [])
        env["AC_LAYOUT_PERF_NODES"] = patterns
        env["AC_LAYOUT_PERF_NODES_PREFILL"] = patterns
    command = command_for(task, args)
    started = time.monotonic()
    try:
        process = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.timeout_seconds,
            check=False,
        )
        returncode: int | None = process.returncode
        output = process.stdout
    except subprocess.TimeoutExpired as error:
        returncode = None
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        output += f"\n[TIMEOUT after {args.timeout_seconds}s]\n"
    wall_seconds = time.monotonic() - started

    parsed = None
    for line in output.splitlines():
        if line.startswith(RESULT_PREFIX):
            try:
                parsed = json.loads(line[len(RESULT_PREFIX):])
            except json.JSONDecodeError:
                parsed = None
    valid = (
        returncode == 0
        and isinstance(parsed, dict)
        and parsed.get("finite") is True
        and len(parsed.get("times_us", [])) == args.runs
        and all(math.isfinite(float(value)) and float(value) > 0 for value in parsed.get("times_us", []))
    )
    log_path = out_dir / "logs" / f"{task.key}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8", errors="replace")
    return {
        "timestamp_utc": utc_now(),
        "task_key": task.key,
        "shape": task.shape.geometry,
        "weight_type": task.shape.weight_type,
        "m": task.shape.m,
        "k": task.shape.k,
        "n": task.shape.n,
        "backend": task.backend,
        "npu_core_mask": task.core_mask,
        "npu_core_count": task.core_mask.bit_count() if task.core_mask is not None else None,
        "layout": task.layout,
        "returncode": returncode,
        "valid": valid,
        "wall_seconds": wall_seconds,
        "temperature_before_c": before,
        "max_temperature_before_c": max_temp(before),
        "temperature_after_c": thermal_snapshot(),
        "command": shlex.join(command),
        "log_path": str(log_path),
        "result": parsed,
    }


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in record.items() if key not in {"result", "temperature_before_c", "temperature_after_c"}}
    measured = record.get("result") or {}
    for key in ("mean_us", "variance_us2", "min_us", "max_us", "checksum", "l1_norm", "l2_norm"):
        result[key] = measured.get(key)
    result["times_us"] = json.dumps(measured.get("times_us", []))
    return result


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "variance": None, "stdev": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "variance": statistics.variance(values) if len(values) > 1 else 0.0,
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize(
    uses: list[GeometryUse],
    rejected: list[dict[str, Any]],
    records: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    valid = {record["task_key"]: record for record in records if record.get("valid")}
    shapes = sorted({use.shape for use in uses})
    best_by_shape: dict[Shape, tuple[dict[str, Any], dict[str, Any]]] = {}
    shape_rows: list[dict[str, Any]] = []
    for shape in shapes:
        cpu_task = Task(shape, "cpu")
        cpu = valid.get(cpu_task.key)
        npu_records = [
            valid.get(Task(shape, "npu", core_mask, layout).key)
            for core_mask in (1, 3, 7)
            for layout in ("normal", "perf")
        ]
        npu_records = [record for record in npu_records if record is not None]
        if cpu is None or not npu_records:
            shape_rows.append({
                "weight_type": shape.weight_type, "shape": shape.geometry,
                "valid_cpu": cpu is not None, "valid_npu_config_count": len(npu_records),
            })
            continue
        best = min(npu_records, key=lambda record: float(record["result"]["mean_us"]))
        best_by_shape[shape] = (cpu, best)
        cpu_times = list(map(float, cpu["result"]["times_us"]))
        npu_times = list(map(float, best["result"]["times_us"]))
        saving = [left - right for left, right in zip(cpu_times, npu_times)]
        shape_rows.append({
            "weight_type": shape.weight_type,
            "shape": shape.geometry,
            "m": shape.m, "k": shape.k, "n": shape.n,
            "valid_cpu": True,
            "valid_npu_config_count": len(npu_records),
            "cpu_mean_ms": statistics.mean(cpu_times) / 1000.0,
            "cpu_variance_ms2": statistics.variance(cpu_times) / 1_000_000.0,
            "npu_mean_ms": statistics.mean(npu_times) / 1000.0,
            "npu_variance_ms2": statistics.variance(npu_times) / 1_000_000.0,
            "saving_mean_ms": statistics.mean(saving) / 1000.0,
            "saving_variance_ms2": statistics.variance(saving) / 1_000_000.0,
            "speedup_x": statistics.mean(cpu_times) / statistics.mean(npu_times),
            "best_npu_core_mask": best["npu_core_mask"],
            "best_npu_core_count": best["npu_core_count"],
            "best_layout": best["layout"],
            "cpu_times_us": json.dumps(cpu_times),
            "npu_times_us": json.dumps(npu_times),
        })

    summary_rows: list[dict[str, Any]] = []
    for use in uses:
        pair = best_by_shape.get(use.shape)
        if pair is None:
            continue
        cpu, npu = pair
        cpu_times = list(map(float, cpu["result"]["times_us"]))
        npu_times = list(map(float, npu["result"]["times_us"]))
        saving = [left - right for left, right in zip(cpu_times, npu_times)]
        speedups = [left / right for left, right in zip(cpu_times, npu_times)]
        cpu_stats = describe([value / 1000.0 for value in cpu_times])
        npu_stats = describe([value / 1000.0 for value in npu_times])
        saving_stats = describe([value / 1000.0 for value in saving])
        speedup_stats = describe(speedups)
        row: dict[str, Any] = {
            "model": use.model,
            "model_stem": use.model_stem,
            "phase": use.phase,
            "case": f"microbench__{use.shape.weight_type}__{use.shape.m}x{use.shape.k}x{use.shape.n}",
            "geometry_name": use.name,
            "shape": use.shape.geometry,
            "representative_node": use.nodes[0],
            "geometry_node_count": len(use.nodes),
            "checkpoint_layout": npu["layout"],
            "previous_checkpoint_layout": use.checkpoint_layout,
            "npu_core_mask": npu["npu_core_mask"],
            "npu_core_count": npu["npu_core_count"],
            "measurement_method": "warmed_graph_compute_microbenchmark",
            "warmups": npu["result"]["warmups"],
            "timed_runs": npu["result"]["runs"],
        }
        for prefix, stats in (
            ("cpu_operator_ms", cpu_stats),
            ("npu_operator_ms", npu_stats),
            ("operator_saving_ms", saving_stats),
            ("operator_speedup_x", speedup_stats),
        ):
            row.update({f"{prefix}_{key}": value for key, value in stats.items()})
        summary_rows.append(row)

    write_csv(out_dir / "benchmarks.csv", [flatten_record(record) for record in records])
    write_csv(out_dir / "shape_summary.csv", shape_rows)
    write_csv(out_dir / "summary.csv", summary_rows)
    write_csv(out_dir / "rejected_geometries.csv", rejected)
    write_csv(out_dir / "failures.csv", [flatten_record(record) for record in records if not record.get("valid")])
    atomic_json(out_dir / "analysis.json", {
        "shape_count": len(shapes),
        "complete_shape_count": len(best_by_shape),
        "model_phase_geometry_count": len(uses),
        "summary_row_count": len(summary_rows),
        "rejected_geometry_count": len(rejected),
        "benchmark_record_count": len(records),
        "valid_benchmark_record_count": len(valid),
    })


def metadata(args: argparse.Namespace, uses: list[GeometryUse], tasks: list[Task]) -> dict[str, Any]:
    def output(command: list[str]) -> str:
        process = subprocess.run(command, cwd=REPO, text=True, capture_output=True, check=False)
        return (process.stdout + process.stderr).strip()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {
        "captured_utc": utc_now(),
        "arguments": vars(args),
        "hostname": output(["hostname"]),
        "uname": output(["uname", "-a"]),
        "git_commit": output(["git", "rev-parse", "HEAD"]),
        "git_status": output(["git", "status", "--short"]),
        "governors": governor_snapshot(),
        "rlimit_nofile": {"soft": soft, "hard": hard},
        "binary_sha256": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "unique_shape_count": len({use.shape for use in uses}),
        "model_phase_geometry_count": len(uses),
        "planned_task_count": len(tasks),
        "models": [asdict(model) for model in MODELS],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="stage1-r20")
    parser.add_argument("--models", nargs="+", default=None, metavar="LABEL",
                        help="restrict to these model labels (default: all 18 pairs of the paper)")
    parser.add_argument("--prompt-tokens", type=int, default=100)
    parser.add_argument("--max-k", type=int, default=8192)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-cores", default="4-7")
    parser.add_argument("--order-seed", type=int, default=20270818)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--max-temperature-c", type=float, default=55.0)
    parser.add_argument("--temperature-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--temperature-poll-seconds", type=float, default=10.0)
    parser.add_argument("--require-governor", choices=("performance", "any"), default="performance")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.models:
        global MODELS
        known = {model.label for model in MODELS}
        unknown = sorted(set(args.models) - known)
        if unknown:
            raise SystemExit(f"unknown model labels: {unknown}; known: {sorted(known)}")
        MODELS = tuple(model for model in MODELS if model.label in set(args.models))
    if args.runs != 20:
        raise SystemExit("DATE27 Stage 1 protocol requires exactly 20 timed runs")
    if not BINARY.is_file():
        raise SystemExit(f"missing benchmark binary: {BINARY}")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if (soft, hard) != (NOFILE_LIMIT, NOFILE_LIMIT):
        raise SystemExit(f"expected ulimit {NOFILE_LIMIT}/{NOFILE_LIMIT}, got {soft}/{hard}")
    governors = governor_snapshot()
    if args.require_governor != "any" and any(value != args.require_governor for value in governors.values()):
        raise SystemExit(f"governor mismatch: {governors}")

    uses, rejected = load_uses(args.prompt_tokens, args.max_k)
    tasks = build_tasks(uses, args.order_seed)
    print(
        f"unique_shapes={len({use.shape for use in uses})} geometry_uses={len(uses)} "
        f"tasks={len(tasks)} runs/task={args.runs} warmups={args.warmups}",
        flush=True,
    )
    if args.dry_run:
        return 0

    out_dir = RESULTS_ROOT / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "metadata.json", metadata(args, uses, tasks))
    records_path = out_dir / "records.jsonl"
    records = load_records(records_path)
    completed = {record["task_key"] for record in records if record.get("valid")}

    lock_path = REPO / "scripts/.date27_stage1_microbench.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another experiment holds {lock_path}")
        with records_path.open("a", encoding="utf-8") as handle:
            for index, task in enumerate(tasks, 1):
                if task.key in completed and not args.force:
                    print(f"[{index}/{len(tasks)}] resume-skip {task.key}", flush=True)
                    continue
                print(f"[{index}/{len(tasks)}] {task.key}", flush=True)
                record = run_task(task, args, out_dir)
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                records.append(record)
                measured = record.get("result") or {}
                print(
                    f"  valid={record['valid']} rc={record['returncode']} "
                    f"mean_us={measured.get('mean_us')} var_us2={measured.get('variance_us2')} "
                    f"temp={record['max_temperature_before_c']}",
                    flush=True,
                )
                summarize(uses, rejected, records, out_dir)
        fcntl.flock(lock, fcntl.LOCK_UN)

    summarize(uses, rejected, records, out_dir)
    print(f"results={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
