#!/bin/bash
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
organized="$root"
source_root="$root/src/mahjong_steering"
main="$root/evaluation/locked"
split="${1:-validation}"
manifest="$main/protocol/${split}_locked.csv"
families=$(python3 -B "$root/evaluation/program/cohort.py" "$split" "$manifest")
out="$root/.work/program-$split"
mkdir -p "$out/development_receipt"
cp "$root/evaluation/program/development_gate.json" "$out/development_receipt/gate.json"
fixture_mounts=()
while IFS= read -r family; do
    fixture_mounts+=(--mount "type=bind,src=$organized/evaluation/fixtures/$split/$family,dst=/fixtures/$family,readonly")
done <<< "$families"
docker run -d --name "cs6758-pure-vlm-${split}-high" --platform linux/amd64 \
  --network none --cap-drop ALL --security-opt no-new-privileges --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,size=1g --memory 6400m --cpus 5 --pids-limit 240 \
  --mount "type=bind,src=$source_root,dst=/organized/runtime,readonly" \
  --mount "type=bind,src=$source_root/joint/markerless_f,dst=/simconfig/markerless_f,readonly" \
  --mount "type=bind,src=$main/real_assets,dst=/simconfig/markerless_f/assets,readonly" \
  --mount "type=bind,src=$main/endpoints.py,dst=/main/endpoints.py,readonly" \
  --mount "type=bind,src=$main/work_orders.py,dst=/main/work_orders.py,readonly" \
  --mount "type=bind,src=$main/real_faces.py,dst=/main/real_faces.py,readonly" \
  --mount "type=bind,src=$manifest,dst=/main/${split}_locked.csv,readonly" \
  "${fixture_mounts[@]}" \
  --mount "type=bind,src=$root/evaluation/program/isolated,dst=/isolated,readonly" \
  --mount "type=bind,src=$root/evaluation/program,dst=/driver,readonly" \
  --mount "type=bind,src=$out,dst=/out" \
  -w /driver -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 -e MAHJONG_EVAL_SPLIT="$split" \
  -e J=/simconfig -e F=/organized/runtime/two_slot -e TWO_SLOT_V2_CACHE=/tmp/tasks \
  -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e LP_NUM_THREADS=1 -e GALLIUM_DRIVER=llvmpipe \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e NUMBA_NUM_THREADS=1 -e NUMBA_CACHE_DIR=/tmp/numba \
  -e LIBERO_CONFIG_PATH=/opt/libero_config \
  -e PYTHONPATH=/driver:/main:/isolated:/organized/runtime/joint/method:/organized/runtime/two_slot/runtime:/organized/runtime/two_slot/scene:/organized/runtime/two_slot:/opt/LIBERO:/opt/openpi/packages/openpi-client/src \
  "${SIM_IMAGE:-mahjong-abcd:sim}" sleep 21600
