#!/usr/bin/env bash
# Download the Rockchip RKNN runtime files this backend builds against.
#
# The headers and librknnrt.so are Rockchip's and are not redistributed here.
# This script fetches them from Rockchip's public rknn-toolkit2 repository at
# the release used for the paper (v2.3.0) and verifies their checksums.
#
# Usage (from the repository root):  date27/fetch_rknn_sdk.sh
set -euo pipefail

TAG="${RKNN_TOOLKIT2_TAG:-v2.3.0}"
BASE="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/${TAG}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# destination|path in rknn-toolkit2|sha256 (for v2.3.0)
FILES=(
"ggml/include/rknn_api.h|rknpu2/runtime/Linux/librknn_api/include/rknn_api.h|340f16c14bc86d41bc5a64251bd1e747dd50899a4438d08707b48d8de384165a"
"ggml/include/rknn_matmul_api.h|rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h|597524096b298e4220608cf684ed3209b6a7ff515b1b469679e5d813f2f1a6da"
"ggml/include/rknn_custom_op.h|rknpu2/runtime/Linux/librknn_api/include/rknn_custom_op.h|af5983da0ca244ca31dc3162aa683322b0285531196c7a770f29cd2e3b8ccaa6"
"ggml/include/fp16/Float16.h|rknpu2/examples/3rdparty/fp16/Float16.h|b394d3177c419c0be391478551e60b002b758804e6548ae697915f565bfa5dd5"
"lib/librknnrt.so|rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so|73993ed4b440460825f21611731564503cc1d5a0c123746477da6cd574f34885"
)

for entry in "${FILES[@]}"; do
    IFS='|' read -r dest src sum <<<"$entry"
    mkdir -p "$(dirname "$ROOT/$dest")"
    echo "fetching $dest"
    curl -fsSL --retry 3 -o "$ROOT/$dest" "$BASE/$src"
    if [ "$TAG" = "v2.3.0" ]; then
        echo "$sum  $ROOT/$dest" | sha256sum -c --quiet -
    fi
done
echo "RKNN runtime ${TAG} is in place."
