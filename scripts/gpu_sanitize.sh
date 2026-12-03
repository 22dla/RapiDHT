#!/usr/bin/env bash
# The GPU tests under compute-sanitizer (B-708): every *_GPU* test of
# test_factored, test_correctness and test_convolution, one test per run, under
# memcheck, racecheck, initcheck and synccheck.
#
#   bash scripts/gpu_sanitize.sh [build-dir] [tool ...]    # default: build-cuda, all four tools
#
# One line per run goes to <build-dir>/sanitizer/summary.txt, the full output of
# each to <build-dir>/sanitizer/<tool>_<test>.log.
#
# Each run has a time limit (racecheck 5 min, the others 10): racecheck on
# 512^3 and 1024^3 takes from minutes to hours, the slowest tests are cut off
# and their line says rc=124 (stopped, summary of what was checked) or rc=137
# (killed, no summary). Under initcheck and synccheck the 1024^3 cases of
# Factored.IntegerRoundTripIsExact_GPU run out of device memory -- the
# sanitizer's shadow memory does not fit beside the 4 GiB spectrum on 8 GiB.
#
# memcheck reports 48 "CUDA API Error: Kernel ($__cuda_sm20_div_u64 /
# _rem_u64) cannot be found in library" in each test that runs the matrix GPU
# transform in double (8 of them): cuBLASLt looks these up while choosing a
# GEMM algorithm for cublasDgemmStridedBatched. They come from inside
# cuBLASLt, not from this library, and no memory access error goes with them.
set -uo pipefail
cd "$(dirname "$0")/.."

build=${1:-build-cuda}
shift || true
tools=("$@")
[[ ${#tools[@]} -eq 0 ]] && tools=(memcheck racecheck initcheck synccheck)
sanitizer=$(command -v compute-sanitizer || echo /usr/local/cuda/bin/compute-sanitizer)
out=$build/sanitizer
mkdir -p "$out"
summary=$out/summary.txt

for tool in "${tools[@]}"; do
    limit=600
    [[ $tool == racecheck ]] && limit=300
    for binary in test_factored test_correctness test_convolution; do
        exe=$build/tests/$binary
        for name in $("$exe" --gtest_list_tests --gtest_filter='*_GPU*' | awk '/^[^ ]/ { s = $1 } /^  / { print s $1 }'); do
            log=$out/${tool}_${name}.log
            start=$(date +%s)
            timeout -s INT -k 120 "$limit" "$sanitizer" --tool "$tool" --print-limit 20 \
                "$exe" --gtest_filter="$name" --gtest_brief=1 > "$log" 2>&1
            rc=$?
            # A killed sanitizer leaves its launcher and the test running.
            pkill -9 -f "TreeLauncherSubreaper.*--gtest_filter=$name" 2> /dev/null
            pkill -9 -f "$binary --gtest_filter=$name" 2> /dev/null
            verdict=$(grep -h 'ERROR SUMMARY\|RACECHECK SUMMARY' "$log" | sed 's/^========= //' | tr '\n' ' ')
            failed=$(grep -c '^\[  FAILED  \] [A-Za-z]' "$log")
            echo "$tool $name rc=$rc $(($(date +%s) - start))s ${verdict}failed=$failed" | tee -a "$summary"
        done
    done
done
