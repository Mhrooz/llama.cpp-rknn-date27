#!/usr/bin/env bash
# Host-only self-check (no board needed): re-solve Stage 2 from the shipped
# Stage-1 measurements and compare against the shipped offload plans.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

echo "== 1/3 Stage 2 for the 14 Gemma-3 / Llama-3.2 / Qwen2.5 pairs"
"$PY" scripts/stage2/solve_stage2.py --stage1-summary data/stage1/stage1-r20-summary.csv \
    --output-dir "$OUT/a" --budget-mib 3950 >/dev/null

echo "== 2/3 Stage 2 for the 4 Qwen3 pairs"
"$PY" scripts/stage2/solve_stage2.py --stage1-summary data/stage1/stage1-r20-qwen3-summary.csv \
    --output-dir "$OUT/q" --budget-mib 3950 >/dev/null

echo "== 3/3 map node names of the 14 older pairs to this tree"
STEMS=$(ls data/configs/budget3950-solver-output/knapsack | sed 's/__prefill100.*//' | sort -u)
"$PY" scripts/harness/rename_nodes.py --seen-dir data/node-names --ckpt-dir data/checkpoints \
    --config-in "$OUT/a/configs" --config-out "$OUT/renamed" --stems $STEMS >/dev/null

"$PY" - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]
strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
bad = total = 0
def check(new_dir, ref_glob):
    global bad, total
    for ref in sorted(glob.glob(ref_glob)):
        opt = os.path.basename(os.path.dirname(ref))
        new = os.path.join(new_dir, opt, os.path.basename(ref))
        total += 1
        if not os.path.exists(new) or strip(json.load(open(new))) != strip(json.load(open(ref))):
            bad += 1
            print("  MISMATCH", opt, os.path.basename(ref))
check(out + "/a/configs", "data/configs/budget3950-solver-output/*/*.json")
check(out + "/q/configs", "data/configs/budget3950/*/Qwen3-*.json")
check(out + "/renamed", "data/configs/budget3950/*/[!Q]*.json")
check(out + "/renamed", "data/configs/budget3950/*/Qwen2.5-*.json")
print(f"{total - bad}/{total} plans reproduced")
sys.exit(1 if bad else 0)
PY
