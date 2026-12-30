#!/usr/bin/env bash
# matrix.sh <bin dir> <tag> <out dir> [sizes] [modes]: every demo, size and camera under the layer.
set -u
BIN=$1 TAG=$2 OUT=$3 SIZES=${4:-"1280x720 1920x1080 2560x1440 3840x2160"} MODES=${5:-"still move"} FRAMES=${FRAMES:-300}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
export VK_LAYER_PATH=$HERE/layer VK_INSTANCE_LAYERS=VK_LAYER_VELA_audit VL_PASSES=1 WGPU_DEBUG=1
unset DISPLAY WAYLAND_DISPLAY
for size in $SIZES; do for mode in $MODES; do for demo in ${DEMOS:-garden showcase terrain vol-off vol-taa vol-dyn large_world afterlight}; do
  bin=$demo args="--headless --frames $FRAMES"
  case $demo in
    vol-off) bin=volumetrics args+=" --preset 6 --post off" ;;
    vol-taa) bin=volumetrics args+=" --preset 6 --post taa" ;;
    vol-dyn) bin=volumdyn args+=" --preset 6 --post dynamic" ;;
    large_world) args="--headless --frames $((FRAMES + 200))"; [ $mode = still ] && args+=" --paused" ;;
  esac
  name=$demo-$size-$mode
  smi=$(nvidia-smi --query-gpu=clocks.gr,pstate,utilization.gpu --format=csv,noheader)
  VELA_AUDIT=$mode VELA_AUDIT_SIZE=$size VL_OUT=$OUT/$name.jsonl VL_DUMP=$((FRAMES - 20)) timeout 200 "$BIN/$bin-$TAG" $args >"$OUT/$name.txt" 2>&1
  echo "$name exit $? | $smi | load $(cut -d' ' -f1 /proc/loadavg)" | tee -a "$OUT/runs.log"
done; done; done
