#!/usr/bin/env bash
# Source this from Bash; each set of runs writes to its own directory.
export ORGANIZED_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STEERING_SRC="$ORGANIZED_ROOT/src/mahjong_steering"
export RUN_ROOT="${RUN_ROOT:-$ORGANIZED_ROOT/.work}"
export O="${O:-$HOME/openpi}" SIM="${SIM:-python}"
export V="${V:-$O/.venv/bin/python}" W="$ORGANIZED_ROOT"
export J="$RUN_ROOT/outputs/multistage_joint_critic_v1" R="${R:-$RUN_ROOT/run}"
export PP="$RUN_ROOT/outputs/pretrained_action_critics_v1" CORE="$STEERING_SRC/native"
export F="$STEERING_SRC/two_slot" MACOUT="$RUN_ROOT/mac/Project/outputs/libero_mahjong_v1"
export A="$RUN_ROOT/outputs/critic_diverse_A_v1" B="$RUN_ROOT/outputs/critic_formal_vlm_B_v1"
export C="$RUN_ROOT/outputs/paired_control_C_v1" D="$RUN_ROOT/outputs/natural_contact_D_v1" E="$RUN_ROOT/outputs/open_compact_E_v1"
export ASTRA_PUBLIC="$RUN_ROOT/observer" TWO_SLOT_V2_CACHE="$RUN_ROOT/scenes"
export PYTHONPATH="$ORGANIZED_ROOT/tools:$STEERING_SRC/contact_transfer:$STEERING_SRC/joint/method:$STEERING_SRC/pretrained/method:$F:$F/scene:$F/vision:$F/runtime:$CORE:$STEERING_SRC/residual_motion_correction:$ORGANIZED_ROOT/training/critic:$ORGANIZED_ROOT/evaluation/locked:$ORGANIZED_ROOT/data_generation/windows/critic_formal_vlm_B_v1:$O/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$HOME/.libero}" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
mkdir -p "$J/markerless_f" "$PP" "$D" "$R/logs" "$R/source_scratch" "$ASTRA_PUBLIC" "$TWO_SLOT_V2_CACHE"
for f in assets physical_protocol.json physical_snapshot.json sweep_calibration.json work_order_widths.json; do
    if [[ ! -e "$J/markerless_f/$f" ]]; then ln -s "$STEERING_SRC/joint/markerless_f/$f" "$J/markerless_f/$f"; fi
done
export F_RANK_SOCKET="${F_RANK_SOCKET:-$RUN_ROOT/rank.sock}"
