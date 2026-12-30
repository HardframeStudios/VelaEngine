#!/bin/sh
# Builds the meshoptimizer clusterlod reference bench into the scratch dir given as $1.
set -e
M=/mnt/data1/reference/vela-refs/meshoptimizer
g++ -O3 -march=native -DNDEBUG -std=c++17 -I$M/src -I$M/demo "$(dirname "$0")/clod_bench.cpp" $M/src/*.cpp -o "$1/clod_bench"
