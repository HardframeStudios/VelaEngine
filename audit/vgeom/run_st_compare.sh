#!/bin/sh
# Single-core build throughput: Vela f_build_perf vs meshoptimizer clusterlod, back to back, 2 rounds.
# Usage: run_st_compare.sh <test-binary> <scratch-dir-with-clod_bench> <core>
B=$1; S=$2; C=${3:-5}
for round in 1 2; do
  echo "round $round $(uptime)"
  AUDIT_DUMP_DIR=$S/dump taskset -c $C timeout 3000 $B --nocapture --test-threads=1 --exact f_build_perf 2>&1 | grep terrain
  taskset -c $C timeout 3000 $S/clod_bench $S/dump/terrain256.bin $S/dump/terrain512.bin $S/dump/terrain1024.bin $S/dump/terrain1500.bin
done
