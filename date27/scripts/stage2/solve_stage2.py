#!/usr/bin/env python3
"""Recompute Stage 2 with per-MM service-time savings.

The script compares the former TPS-benefit objective with the current paper
objective, x_G * s_p(G), while keeping the candidate feasibility checks,
memory budget, and each optimizer's memory approximation fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

DEFAULT_BUDGET_MIB = 3000.0
DEFAULT_MEMORY_UNIT_KIB = 64.0
DEFAULT_MAX_K = 8192


def parse_args() -> argparse.Namespace:
    # In the artifact layout this file lives at <artifact>/scripts/stage2/, so the artifact root
    # is two levels up. Every default below points at data shipped with the artifact.
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage1-summary",
        type=Path,
        default=repo_root / "data/stage1/stage1-r20-summary.csv",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=repo_root / "data/checkpoints",
    )
    parser.add_argument(
        "--saved-configs",
        type=Path,
        default=None,   # optional: an existing config set to diff the new solution against
    )
    parser.add_argument(
        "--baseline-label",
        default="saved_20260817",
        help="label used for the supplied comparison configuration directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("stage2-out"),
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=repo_root / "data/rknn-config-base.json",
    )
    parser.add_argument("--budget-mib", type=float, default=DEFAULT_BUDGET_MIB)
    parser.add_argument(
        "--memory-unit-kib", type=float, default=DEFAULT_MEMORY_UNIT_KIB
    )
    parser.add_argument("--max-k", type=int, default=DEFAULT_MAX_K)
    return parser.parse_args()


def read_stage1(path: Path) -> tuple[list[str], dict[tuple[str, str, int, int], dict]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    models = sorted({row["model_stem"] for row in rows})
    by_geometry: dict[tuple[str, str, int, int], dict] = {}
    for row in rows:
        m, k, _ = map(int, row["shape"].split(","))
        key = (row["model_stem"], row["phase"], m, k)
        if key in by_geometry:
            raise ValueError(f"duplicate Stage 1 geometry: {key}")
        by_geometry[key] = row
    return models, by_geometry


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def checkpoint_path(checkpoints_dir: Path, model: str, phase: str) -> Path:
    if phase == "decode":
        name = f"checkpoint_{model}.gguf.json"
    else:
        name = f"checkpoint_prefill-100-{model}.gguf.json"
    path = checkpoints_dir / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def weight_bytes(model: str) -> int:
    return 1 if model.endswith("__q8_0") else 2


def memory_bytes(geometry: str, dtype_bytes: int) -> tuple[int, int]:
    """Return (shared activation bytes, per-MM weight bytes)."""
    m, k, n = map(int, geometry.split(","))
    activation = 3 * n * k * dtype_bytes + n * m * 4
    weight = m * k * dtype_bytes
    return activation, weight


def build_candidates(
    model: str,
    phase: str,
    checkpoint: dict,
    stage1: dict[tuple[str, str, int, int], dict],
    max_k: int,
) -> list[dict]:
    candidates = []
    for category in checkpoint["categories"]:
        m, k, _ = map(int, category["geometry"].split(","))
        if category.get("status") != "done" or k > max_k:
            continue
        row = stage1.get((model, phase, m, k))
        if row is None:
            continue
        activation, weight = memory_bytes(category["geometry"], weight_bytes(model))
        candidates.append(
            {
                "name": category["name"],
                "geometry": category["geometry"],
                "nodes": list(category["nodes"]),
                "activation_bytes": activation,
                "weight_bytes": weight,
                "old_value": float(category.get("benefit_tps") or 0.0)
                / len(category["nodes"]),
                "new_value": float(row["operator_saving_ms_mean"]),
                "saving_stdev_ms": float(row["operator_saving_ms_stdev"]),
                "layout_perf": row["checkpoint_layout"] == "perf",
                "core_mask": int(row.get("npu_core_mask") or 7),
            }
        )
    return candidates


def solve_ilp(candidates: list[dict], value_key: str, budget_bytes: int) -> dict:
    eligible = [candidate for candidate in candidates if candidate[value_key] > 0]
    if not eligible:
        return solution_record([], value_key, "ilp", 0.0, 0, budget_bytes)

    # Each state is (memory, value, selected counts). After adding one geometry,
    # remove dominated states: a state is unnecessary when another uses no more
    # memory and provides at least as much value. This is exact for this ILP.
    states = [(0, 0.0, ())]
    for candidate in eligible:
        expanded = []
        for prior_memory, prior_value, prior_counts in states:
            for count in range(len(candidate["nodes"]) + 1):
                memory = prior_memory
                if count:
                    memory += candidate["activation_bytes"]
                    memory += count * candidate["weight_bytes"]
                if memory > budget_bytes:
                    break
                expanded.append(
                    (
                        memory,
                        prior_value + count * candidate[value_key],
                        prior_counts + (count,),
                    )
                )

        expanded.sort(key=lambda state: (state[0], -state[1], state[2]))
        states = []
        best_value = float("-inf")
        for state in expanded:
            if state[1] > best_value + 1e-12:
                states.append(state)
                best_value = state[1]

    used, objective, counts = max(states, key=lambda state: (state[1], -state[0]))
    selections = [
        (candidate, count)
        for candidate, count in zip(eligible, counts)
        if count > 0
    ]
    return solution_record(selections, value_key, "ilp", objective, used, budget_bytes)


def binary_split(count: int) -> list[int]:
    result = []
    power = 1
    remaining = count
    while power <= remaining:
        result.append(power)
        remaining -= power
        power *= 2
    if remaining:
        result.append(remaining)
    return result


def solve_knapsack(
    candidates: list[dict], value_key: str, budget_bytes: int, unit_bytes: int
) -> dict:
    eligible = [candidate for candidate in candidates if candidate[value_key] > 0]
    reserved_activation = sum(candidate["activation_bytes"] for candidate in eligible)
    remaining = max(0, budget_bytes - reserved_activation)
    capacity = remaining // unit_bytes

    items = []
    for candidate_index, candidate in enumerate(eligible):
        node_offset = 0
        unit_weight = max(1, math.ceil(candidate["weight_bytes"] / unit_bytes))
        for count in binary_split(len(candidate["nodes"])):
            items.append(
                {
                    "candidate_index": candidate_index,
                    "count": count,
                    "node_offset": node_offset,
                    "weight": unit_weight * count,
                    "value": candidate[value_key] * count,
                }
            )
            node_offset += count

    neg_inf = float("-inf")
    dp = [neg_inf] * (capacity + 1)
    dp[0] = 0.0
    take = [bytearray(capacity + 1) for _ in items]
    for item_index, item in enumerate(items):
        item_weight = item["weight"]
        for current in range(capacity, item_weight - 1, -1):
            previous = dp[current - item_weight]
            if previous == neg_inf:
                continue
            candidate_value = previous + item["value"]
            if candidate_value > dp[current]:
                dp[current] = candidate_value
                take[item_index][current] = 1

    best_capacity = max(range(capacity + 1), key=dp.__getitem__)
    selected_counts = defaultdict(int)
    current = best_capacity
    for item_index in range(len(items) - 1, -1, -1):
        if take[item_index][current]:
            item = items[item_index]
            selected_counts[item["candidate_index"]] += item["count"]
            current -= item["weight"]

    selections = [
        (eligible[index], count)
        for index, count in sorted(selected_counts.items())
        if count > 0
    ]
    objective = sum(candidate[value_key] * count for candidate, count in selections)
    selected_weight = sum(candidate["weight_bytes"] * count for candidate, count in selections)
    used = reserved_activation + selected_weight
    record = solution_record(
        selections, value_key, "knapsack", objective, used, budget_bytes
    )
    record["reserved_activation_bytes"] = reserved_activation
    record["eligible_geometry_count"] = len(eligible)
    return record


def solution_record(
    selections: list[tuple[dict, int]],
    value_key: str,
    optimizer: str,
    objective: float,
    used_bytes: int,
    budget_bytes: int,
) -> dict:
    selected_nodes = []
    selected_geometries = []
    for candidate, count in selections:
        selected_nodes.extend(candidate["nodes"][:count])
        selected_geometries.append(
            {
                "name": candidate["name"],
                "geometry": candidate["geometry"],
                "count": count,
                "available": len(candidate["nodes"]),
                "value_per_mm": candidate[value_key],
            }
        )
    return {
        "optimizer": optimizer,
        "value_key": value_key,
        "objective_value": objective,
        "memory_used_bytes": used_bytes,
        "memory_budget_bytes": budget_bytes,
        "selected_node_count": len(selected_nodes),
        "selected_nodes": selected_nodes,
        "selected_geometries": selected_geometries,
    }


def saved_config(saved_root: Path, optimizer: str, model: str, phase: str) -> dict:
    mode = "decode_primary" if phase == "decode" else "prefill_primary"
    legacy_path = (
        saved_root
        / f"filtered_{optimizer}"
        / f"{model}__prefill100__{mode}.json"
    )
    current_path = (
        saved_root
        / "configs"
        / optimizer
        / f"{model}__prefill100__{phase}_primary.json"
    )
    path = legacy_path if legacy_path.exists() else current_path
    return load_json(path)


def config_signature(config: dict, phase: str) -> dict[str, tuple[bool, int]]:
    key = "loaded_nodes" if phase == "decode" else "prefill_offload_nodes"
    layout_key = "ac_layout_perf_nodes" if phase == "decode" else "ac_layout_perf_nodes_prefill"
    layout_patterns = [re.compile(pattern) for pattern in config.get(layout_key, [])]
    core_patterns = [
        (re.compile(item["pattern"]), int(item.get("core_mask") or ((1 << int(item["num_cores"])) - 1)))
        for item in config.get("op_npu_cores", [])
    ]
    default_mask = int(config.get("npu_core_mask", 7))
    result = {}
    for node in config.get(key, []):
        layout_perf = any(pattern.fullmatch(node) for pattern in layout_patterns)
        core_mask = default_mask
        for pattern, candidate_mask in core_patterns:
            if pattern.search(node):
                core_mask = candidate_mask
                break
        result[node] = (layout_perf, core_mask)
    return result


def solution_signature(solution: dict, candidates: list[dict]) -> dict[str, tuple[bool, int]]:
    selected = set(solution["selected_nodes"])
    return {
        node: (bool(candidate["layout_perf"]), int(candidate["core_mask"]))
        for candidate in candidates
        for node in candidate["nodes"]
        if node in selected
    }


def comparison_row(
    optimizer: str,
    model: str,
    phase: str,
    baseline: str,
    old_nodes: list[str],
    new_nodes: list[str],
    old_signature: dict[str, tuple[bool, int]] | None = None,
    new_signature: dict[str, tuple[bool, int]] | None = None,
) -> dict:
    old_set = set(old_nodes)
    new_set = set(new_nodes)
    return {
        "optimizer": optimizer,
        "model": model,
        "phase": phase,
        "baseline": baseline,
        "changed": old_set != new_set or (
            old_signature is not None
            and new_signature is not None
            and old_signature != new_signature
        ),
        "old_node_count": len(old_set),
        "new_node_count": len(new_set),
        "added_count": len(new_set - old_set),
        "removed_count": len(old_set - new_set),
        "added_nodes": ";".join(sorted(new_set - old_set)),
        "removed_nodes": ";".join(sorted(old_set - new_set)),
        "setting_changed_count": (
            sum(
                old_signature.get(node) != new_signature.get(node)
                for node in old_set & new_set
            )
            if old_signature is not None and new_signature is not None
            else 0
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_phase_config(
    path: Path,
    base_config: dict,
    phase: str,
    solution: dict,
    candidates: list[dict],
) -> None:
    config = dict(base_config)
    selected_nodes = list(solution["selected_nodes"])
    selected_set = set(selected_nodes)
    perf_nodes = [
        node
        for candidate in candidates
        if candidate["layout_perf"]
        for node in candidate["nodes"]
        if node in selected_set
    ]
    op_npu_cores = [
        {"pattern": f"^{re.escape(node)}$", "core_mask": candidate["core_mask"]}
        for candidate in candidates
        for node in candidate["nodes"]
        if node in selected_set
    ]
    config.update(
        {
            "npu_prefill": True,
            "npu_decode": True,
            "regex": True,
            "loaded_nodes": selected_nodes if phase == "decode" else [],
            "offload_nodes": [],
            "prefill_offload_nodes": selected_nodes if phase == "prefill" else [],
            "ac_layout_perf_nodes": perf_nodes,
            "ac_layout_perf_nodes_prefill": perf_nodes if phase == "prefill" else [],
            "npu_core_mask": 7,
            "op_npu_cores": op_npu_cores,
            "omp_threads": 4,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for baseline in sorted({row["baseline"] for row in rows}):
        baseline_rows = [row for row in rows if row["baseline"] == baseline]
        summary[baseline] = {}
        for optimizer in ("ilp", "knapsack"):
            optimizer_rows = [
                row for row in baseline_rows if row["optimizer"] == optimizer
            ]
            summary[baseline][optimizer] = {
                "total": len(optimizer_rows),
                "changed": sum(bool(row["changed"]) for row in optimizer_rows),
                "changed_model_quant_pairs": len(
                    {row["model"] for row in optimizer_rows if row["changed"]}
                ),
                "decode_changed": sum(
                    bool(row["changed"])
                    for row in optimizer_rows
                    if row["phase"] == "decode"
                ),
                "prefill_changed": sum(
                    bool(row["changed"])
                    for row in optimizer_rows
                    if row["phase"] == "prefill"
                ),
            }
    return summary


def main() -> int:
    args = parse_args()
    models, stage1 = read_stage1(args.stage1_summary)
    base_config = load_json(args.base_config)
    budget_bytes = round(args.budget_mib * 1024**2)
    unit_bytes = round(args.memory_unit_kib * 1024)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    comparisons = []
    solution_index = {}
    for model_name in models:
        for phase in ("decode", "prefill"):
            checkpoint = load_json(checkpoint_path(args.checkpoints_dir, model_name, phase))
            candidates = build_candidates(
                model_name, phase, checkpoint, stage1, args.max_k
            )
            for optimizer in ("ilp", "knapsack"):
                solver = solve_ilp if optimizer == "ilp" else solve_knapsack
                if optimizer == "ilp":
                    old_solution = solver(candidates, "old_value", budget_bytes)
                    new_solution = solver(candidates, "new_value", budget_bytes)
                else:
                    old_solution = solver(
                        candidates, "old_value", budget_bytes, unit_bytes
                    )
                    new_solution = solver(
                        candidates, "new_value", budget_bytes, unit_bytes
                    )

                key = f"{optimizer}/{model_name}/{phase}"
                solution_index[key] = {
                    "candidates": candidates,
                    "old_tps_objective": old_solution,
                    "new_service_time_objective": new_solution,
                }
                write_phase_config(
                    args.output_dir
                    / "configs"
                    / optimizer
                    / f"{model_name}__prefill100__{phase}_primary.json",
                    base_config,
                    phase,
                    new_solution,
                    candidates,
                )
                comparisons.append(
                    comparison_row(
                        optimizer,
                        model_name,
                        phase,
                        "formula_only",
                        old_solution["selected_nodes"],
                        new_solution["selected_nodes"],
                    )
                )
                # --saved-configs 只用于把新解和一套既有配置做对比, 与解算无关; 没给就跳过
                if args.saved_configs is None:
                    continue
                baseline_config = saved_config(
                    args.saved_configs, optimizer, model_name, phase
                )
                baseline_signature = config_signature(baseline_config, phase)
                new_signature = solution_signature(new_solution, candidates)
                comparisons.append(
                    comparison_row(
                        optimizer,
                        model_name,
                        phase,
                        args.baseline_label,
                        list(baseline_signature),
                        new_solution["selected_nodes"],
                        baseline_signature,
                        new_signature,
                    )
                )

    write_csv(args.output_dir / "comparison.csv", comparisons)
    rerun_specs = [
        f"{row['model']}:{row['optimizer']}:{row['phase']}"
        for row in comparisons
        if row["baseline"] == args.baseline_label and row["changed"]
    ]
    (args.output_dir / "rerun_scenarios.txt").write_text(
        "\n".join(rerun_specs) + "\n"
    )
    summary = {
        "budget_mib": args.budget_mib,
        "memory_unit_kib": args.memory_unit_kib,
        "max_k": args.max_k,
        "positive_mean_saving_only": True,
        "model_count": len(models),
        "phase_specific_config_count_per_optimizer": len(models) * 2,
        "comparisons": summarize(comparisons),
    }
    new_optimizer_differences = []
    for model_name in models:
        for phase in ("decode", "prefill"):
            ilp_nodes = set(
                solution_index[f"ilp/{model_name}/{phase}"][
                    "new_service_time_objective"
                ]["selected_nodes"]
            )
            knapsack_nodes = set(
                solution_index[f"knapsack/{model_name}/{phase}"][
                    "new_service_time_objective"
                ]["selected_nodes"]
            )
            if ilp_nodes != knapsack_nodes:
                new_optimizer_differences.append(
                    {"model": model_name, "phase": phase}
                )
    summary["new_ilp_vs_knapsack"] = {
        "total": len(models) * 2,
        "different": len(new_optimizer_differences),
        "different_configs": new_optimizer_differences,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (args.output_dir / "solutions.json").write_text(
        json.dumps(solution_index, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
