#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export ORGANIZED_ROOT="$(cd ../.. && pwd)"
source_root="$ORGANIZED_ROOT/src/mahjong_steering"
export F="$source_root/two_slot"
export J="$PWD/runs/simulator" ASTRA_PUBLIC="$PWD/runs/observer_queue" TWO_SLOT_V2_CACHE="$PWD/runs/scenes"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONPATH="$PWD:$ORGANIZED_ROOT/tools:$source_root/joint/method:$source_root/contact_transfer:$source_root/residual_motion_correction:$F/vision:$F/runtime:$F/scene:$F:$source_root/native:${PYTHONPATH:-}"
mkdir -p "$J/markerless_f" "$ASTRA_PUBLIC" "$TWO_SLOT_V2_CACHE"
for file in physical_protocol.json physical_snapshot.json sweep_calibration.json work_order_widths.json; do
  ln -sfn "$source_root/joint/markerless_f/$file" "$J/markerless_f/$file"
done
ln -sfn "$PWD/real_assets" "$J/markerless_f/assets"
exec "${SIM_PYTHON:-python}" "$@"
